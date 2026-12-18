from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.research.discovery import candidates, scan, search


GRID = dict(family=["pullback", "momentum"], lookback=[2, 3, 2], trend=[10, 20],
            threshold=[0.1, 0.2], horizon=[3, 5])
METHODS = ["grid", "random", "genetic", "bayesian"]
STOPS = [0, 0.01, 0.03]
CONFIRMS = [None, "none", "momentum"]


def test_product_order_and_seeded_sampling():
    first = dict(family="pullback", lookback=2, trend=10, threshold=0.1, horizon=3)
    assert candidates(GRID, "grid", 2, 7) == [first, dict(first, horizon=5)]
    assert candidates(GRID, "random", 5, 1) != candidates(GRID, "random", 5, 2)
    assert candidates(dict(GRID, trend=[]), "grid", 5, 1) == []
    with pytest.raises(ValueError):
        candidates(GRID, "genetic", 1, 1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("extras", [{}, {"stop_loss": STOPS}, {"confirm": CONFIRMS},
                                    {"stop_loss": STOPS, "confirm": CONFIRMS}])
def test_search_order_budget_and_repeatability(method, extras):
    grid = dict(GRID, **extras)
    stored = dict(sorted(grid.items()))
    calls = []

    def evaluate(rule):
        calls.append(rule.copy())
        return rule["lookback"] * rule["trend"]

    result = search(grid, method, 9, 123, evaluate)
    assert [rule for rule, _ in result] == calls
    assert len(set(tuple(rule.items()) for rule in calls)) == len(calls) == 9
    assert all(isinstance(score, float) and score == rule["lookback"] * rule["trend"] for rule, score in result)
    assert result == search(stored, method, 9, 123, evaluate)
    assert all(tuple(rule) == tuple(grid) for rule in calls)
    if method in ("grid", "random"):
        assert calls[:9] == candidates(stored, method, 9, 123)


@pytest.mark.parametrize("method", METHODS)
def test_optional_axes_distinguish_otherwise_identical_rules(method):
    grid = {key: values[:1] for key, values in GRID.items()}
    grid.update(confirm=CONFIRMS + [None], stop_loss=STOPS)

    def objective(rule):
        return (rule["confirm"] == "momentum") - rule["stop_loss"]

    results = search(grid, method, 20, 10, objective)
    pairs = [(rule["stop_loss"], rule["confirm"]) for rule, _ in results]
    expected = [(stop, confirm) for stop in STOPS for confirm in CONFIRMS]
    assert len(pairs) == len(expected)
    assert set(pairs) == set(expected)
    if method == "grid":
        assert pairs == expected


@pytest.mark.parametrize("method", METHODS)
def test_search_exhaustion_and_invalid_scores(method):
    small = dict(GRID, family=["a"], trend=[10], threshold=[0.2])
    result = search(small, method, 99, 5, lambda rule: 0)
    assert len(result) == 4
    assert len({(rule["lookback"], rule["horizon"]) for rule, _ in result}) == 4
    assert search(GRID, method, 0, 5, pytest.fail) == []
    with pytest.raises(ValueError, match="trials"):
        search(GRID, method, -1, 5, pytest.fail)
    with pytest.raises(ValueError, match="finite"):
        search(GRID, method, 1, 5, lambda rule: float("nan"))


@pytest.mark.parametrize("method", ["genetic", "bayesian"])
def test_sequential_choices_respond_to_scores(method):
    def proposals(sign):
        return [r for r, _ in search(GRID, method, 10, 42, lambda r: sign * r["trend"])]

    high, low = proposals(1), proposals(-1)
    assert high[:4] == low[:4]
    assert high[4:] != low[4:]


@pytest.mark.parametrize("method", METHODS)
def test_large_product_small_budget(method):
    grid = dict(GRID, trend=list(range(10000)), lookback=list(range(10000)))
    assert len(search(grid, method, 6, 2, lambda r: r["trend"])) == 6


def test_scan_latest_only_with_ties_and_no_ideas():
    dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(4)]
    panel = {asset: pl.DataFrame({"date": dates, "close": [30, 10, 20, end]})
             for asset, end in zip("DCBA", [50, 9, 15, 9])}
    flags = {asset: np.array([False, False, True, asset != "D"]) for asset in panel}
    rule = candidates(GRID, "grid", 1, 0)[0]
    ideas = scan(panel, flags, rule)
    assert [row["asset"] for row in ideas] == ["B", "A", "C"]
    assert [row["score"] for row in ideas] == pytest.approx([0.5, -0.1, -0.1])
    assert all(row["date"] == dates[-1].isoformat() for row in ideas)
    assert scan(panel, flags, dict(rule, lookback=4)) == []
    for mask in flags.values():
        mask[-1] = False
    assert scan(panel, flags, rule) == []
    with pytest.raises(ValueError, match="align"):
        scan(panel, dict(flags, A=np.ones(3, dtype=bool)), rule)
