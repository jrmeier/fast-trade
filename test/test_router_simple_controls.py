"""Synthetic physical-ledger tests; no historical control outcomes are scored."""

from datetime import datetime, timedelta
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/run_router_simple_controls.py"
spec = importlib.util.spec_from_file_location("simple_controls", SOURCE)
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)


@pytest.fixture(params=["native", "python"], autouse=True)
def execution(request, monkeypatch):
    if request.param == "python":
        for name in ("_rebalance", "_ledger"):
            monkeypatch.setattr(controls, name, getattr(controls, name).py_func)


def candles(n=360, close=None, opening=None, start=datetime(2020, 1, 1)):
    t = np.arange(n)
    close = 100 * np.exp(.001 * t + .08 * np.sin(t / 6)) if close is None else np.asarray(close, float)
    opening = close * (1 + .01 * np.sin(t / 3)) if opening is None else np.asarray(opening, float)
    return pl.DataFrame({"date": [start + timedelta(days=i) for i in range(n)], "open": opening,
                         "high": np.maximum(opening, close) * 1.01, "low": np.minimum(opening, close) * .99,
                         "close": close, "volume": np.ones(n) * 1000})


def reference(frame, kind, parameter, start, stop, fee, slip):
    """Physical cash/inventory; solves target weights by bisection, not adapter formula."""
    cash, quantity, buys, sells, fees, slippage, turnover, exposure, points = 1., 0., 0, 0, 0., 0., 0., 0., []
    rows, close = frame.to_dicts(), frame["close"].to_numpy()
    for i in range(start, stop):
        opening, closing = rows[i]["open"], close[i]
        before = cash + quantity * opening
        if kind == "initial":
            due, weight = i == start, parameter
        elif kind == "sma":
            due = True
            weight = float(i >= parameter and close[i - 1] > close[i - parameter:i].mean())
        else:
            due = i == start or (rows[i]["date"].weekday() == 0 if kind == "weekly" else rows[i]["date"].day == 1)
            weight = parameter
        difference = weight * before - quantity * opening
        if due and (kind == "initial" and parameter > 0 or kind != "initial" and abs(difference) > 1e-12 * before):
            buy = kind == "initial" or difference > 0
            fill = opening * (1 + slip if buy else 1 - slip)
            if kind == "initial":
                delta = parameter / (1 + fee) / fill
            elif weight == 0:
                delta = quantity
            else:
                left, right = 0., cash / (fill * (1 + fee)) if buy else quantity
                for _ in range(90):
                    delta = (left + right) / 2
                    trial_cash = cash - delta * fill * (1 + fee) if buy else cash + delta * fill * (1 - fee)
                    trial_quantity = quantity + delta if buy else quantity - delta
                    trial_weight = trial_quantity * opening / (trial_cash + trial_quantity * opening)
                    if (buy and trial_weight < weight) or (not buy and trial_weight > weight):
                        left = delta
                    else:
                        right = delta
                delta = (left + right) / 2
            quote, charge = delta * fill, delta * fill * fee
            fees += charge
            slippage += delta * opening * slip
            turnover += delta * opening
            if buy:
                cash -= quote + charge
                quantity += delta
                buys += 1
            else:
                cash += quote - charge
                quantity -= delta
                sells += 1
            assert cash >= -1e-12 and quantity >= -1e-12
            cash, quantity = max(cash, 0.), max(quantity, 0.)
        after, close_before = cash + quantity * opening, cash + quantity * closing
        exposure += quantity * closing / close_before
        if i == stop - 1 and quantity > 0:
            gross = quantity * closing * (1 - slip)
            fees += gross * fee
            slippage += quantity * closing * slip
            turnover += quantity * closing
            cash += gross - gross * fee
            quantity = 0.
            sells += 1
        points.append([before, after, close_before, cash + quantity * closing])
    points = np.array(points)
    path = np.r_[1., points.reshape(-1)]
    dd = np.max(1 - path / np.maximum.accumulate(path))
    return np.array([cash, dd, buys, sells, fees, slippage, turnover, exposure / (stop - start)]), points


@pytest.mark.parametrize("name,kind,parameter", controls.CONTROLS)
def test_all_fixed_controls_match_independent_physical_ledger(name, kind, parameter):
    frame = candles()
    expected, points = reference(frame, kind, parameter, 211, 280, .006, .0002)
    actual, actual_points = controls.replay(frame, kind, parameter, 211, 280, .006, .0002)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(actual_points, points, rtol=1e-10, atol=1e-11)
    assert (actual_points > 0).all()


def test_rebalance_actual_post_cost_weights_cash_and_fee_conservation():
    for cash, quantity, weight in [(1., 0., .25), (.6, .004, .25), (1., 0., 1.), (.2, .008, 0.)]:
        result = controls._rebalance(cash, quantity, 100., weight, .006, .0002)
        after_cash, after_q, fee, adverse, raw, side = result
        after = after_cash + after_q * 100
        assert after_cash >= 0 and after_q >= 0
        assert after_q * 100 / after == pytest.approx(weight)
        assert after == pytest.approx(cash + quantity * 100 - fee - adverse)
        assert raw == pytest.approx(abs(after_q - quantity) * 100)
        assert side in (-1, 1)


@pytest.mark.parametrize("kind", ["weekly", "monthly"])
def test_flat_prices_do_not_create_rebalance_trades_or_double_fees(kind):
    frame = candles(100, [100.] * 100, [100.] * 100)
    result, points = controls.replay(frame, kind, .5, 1, 100, .006, .0002)
    assert result[2] == result[3] == 1  # one genuine entry and terminal liquidation
    np.testing.assert_allclose(points[1:-1], np.full_like(points[1:-1], points[0, 1]))
    assert result[4] > 0 and result[5] > 0


def test_sma_previous_close_executes_next_open_and_ignores_current_future_close():
    frame = candles(6, [100, 100, 110, 80, 120, 110], [100, 100, 100, 200, 50, 150])
    result, points = controls.replay(frame, "sma", 3, 3, 5, 0, 0)
    assert result[0] == pytest.approx(.25)  # enter day3 open200, exit day4 open50
    assert result[2] == result[3] == 1
    np.testing.assert_allclose(points[:, -1], [.4, .25])
    changed = frame.with_columns([pl.when(pl.int_range(pl.len()) >= 4).then(pl.col(c) * 10)
                                  .otherwise(pl.col(c)).alias(c) for c in ("close", "high")])
    same, _ = controls.replay(changed, "sma", 3, 3, 5, 0, 0)
    np.testing.assert_allclose(result[:2], same[:2])


def test_calendar_masks_initial_open_and_no_period_end_lookahead():
    frame = candles(40, start=datetime(2020, 1, 30))
    _, weekly, _ = controls.control_inputs(frame, "weekly", .25)
    _, monthly, _ = controls.control_inputs(frame, "monthly", .25)
    assert [frame["date"][int(i)].weekday() for i in np.flatnonzero(weekly)] == [0] * weekly.sum()
    assert [frame["date"][int(i)].day for i in np.flatnonzero(monthly)] == [1] * monthly.sum()
    stats, points = controls.replay(frame, "monthly", .25, 1, 2, .006, .0002)
    assert not monthly[1] and stats[2] == 1  # Jan31 start still makes its initial allocation
    assert points[0, 1] < 1 and points[0, 3] < points[0, 2]


def test_terminal_close_costs_and_no_duplicate_sale_after_sma_exit():
    frame = candles(5, [100, 100, 90, 80, 70], [100] * 5)
    cash_stats, _ = controls.replay(frame, "sma", 2, 2, 5, .006, .0002)
    assert cash_stats[0] == 1 and cash_stats[2] == cash_stats[3] == 0
    hold, points = controls.replay(frame, "initial", 1., 2, 5, .006, .0002)
    assert hold[2] == hold[3] == 1
    assert points[-1, 3] < points[-1, 2]
    path = np.r_[1., points.ravel()]
    assert hold[1] == pytest.approx(np.max(1 - path / np.maximum.accumulate(path)))


def test_pareto_ties_and_utility_units():
    assert not controls.paired(1., .2, 1., .2)["control_pareto_dominates_router"]
    same_return = controls.paired(1.2, .2, 1.2, .1)
    assert same_return["control_pareto_dominates_router"] and not same_return["control_strictly_better_both"]
    both = controls.paired(1., .2, 1.1, .1)
    assert both["control_strictly_better_both"]
    assert both["router_minus_control_utility"] == pytest.approx(-np.log(1.1) - .05)
    with pytest.raises(ValueError, match="Invalid comparison"):
        controls.paired(0., .2, 1., .1)


def test_invalid_inputs_fail_and_timezone_normalizes():
    frame = candles(8)
    for bad in [frame.head(0), frame.reverse(), frame.filter(pl.int_range(pl.len()) != 3),
                frame.with_columns(pl.lit(0.).alias("volume")), frame.with_columns(pl.lit(np.inf).alias("close")),
                frame.with_columns(pl.lit(1.).alias("high")), frame.with_columns(pl.col("date") + pl.duration(hours=1))]:
        with pytest.raises(ValueError):
            controls.validated_frame(bad)
    aware = frame.with_columns(pl.col("date").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York"))
    assert controls.validated_frame(aware).equals(frame)
    for start, stop, fee, slip in [(0, 5, 0, 0), (1, 9, 0, 0), (1, 5, -1, 0), (1, 5, 0, np.nan)]:
        with pytest.raises(ValueError):
            controls.replay(frame, "initial", .5, start, stop, fee, slip)
    for kind, parameter in [("bad", 10), ("sma", 1), ("monthly", 1.5)]:
        with pytest.raises(ValueError):
            controls.control_inputs(frame, kind, parameter)
