import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.research.signals import signals, study


def candles(prices, widths=None):
    close = np.asarray(prices, dtype=float)
    width = 0.1 if widths is None else np.asarray(widths)
    return pl.DataFrame({
        "date": [datetime(2020, 1, 1) + timedelta(days=i) for i in range(len(close))],
        "open": close,
        "high": close + width,
        "low": close - width,
        "close": close,
        "volume": np.ones(len(close)),
    })


def rule(family):
    return dict(family=family, lookback=2, trend=5, threshold=30, horizon=3)


@pytest.mark.parametrize("family", [
    "pullback", "breakout", "reversion", "momentum", "compression", "rotation", "cross_asset",
])
def test_prefix_invariance(family):
    rng = np.random.default_rng(42)
    panel = {name: candles(100 + rng.normal(size=80).cumsum()) for name in ("A", "B")}
    full = signals(panel, rule(family))
    assert set(full) == set(panel)
    assert any(mask.any() for mask in full.values())
    for length in (1, 2, 5, 17, 51, 79):
        partial = signals({name: df.head(length) for name, df in panel.items()}, rule(family))
        for name, mask in full.items():
            assert mask.dtype == np.bool_ and mask.shape == (80,)
            assert not mask[:2].any()
            np.testing.assert_array_equal(partial[name], mask[:length])


def test_oversold_with_and_without_trend():
    panel = {"A": candles([5, 6, 12, 11, 10, 9, 9, 9])}
    assert signals(panel, rule("pullback"))["A"].tolist() == [False] * 4 + [True, False, False, False]
    assert signals(panel, rule("reversion"))["A"].tolist() == [False] * 4 + [True] * 3 + [False]


def test_squeeze_precedes_breakout():
    panel = {"A": candles([10] * 5 + [12, 13, 17], [2, 2, 2, .1, .1, 4, .1, .1])}
    assert signals(panel, rule("breakout"))["A"].tolist() == [False] * 5 + [True, False, True]
    assert signals(panel, rule("compression"))["A"].tolist() == [False] * 5 + [True, False, False]


def test_leader_ties_and_reference_filter():
    panel = {"B": candles([10, 10, 12, 15, 20, 21]), "A": candles([10, 10, 12, 12, 9, 13])}
    leaders = signals(panel, rule("rotation"))
    assert leaders["A"].tolist() == [False, False, True, False, False, False]
    assert leaders["B"].tolist() == [False] * 3 + [True] * 3
    assert signals(panel, rule("cross_asset"))["B"].tolist() == [False] * 5 + [True]
    assert signals(panel, rule("momentum"))["B"].tolist() == [False] * 2 + [True] * 4


def test_study_costs_timing_and_universe():
    panel = {"A": candles([90, 10, 20, 30, 10]), "B": candles([20] * 5)}
    flags = {"A": np.array([True, True, False, True, True]), "B": np.zeros(5, bool)}
    row, empty = study(panel, flags, [2, 10], .01, .02, 0)
    factor = .99 * .98 / (1.01 * 1.02)
    expected = factor * np.array([3., .5]) - 1
    baseline = factor * np.mean([3., .5, 1., 1.]) - 1
    assert row["conditional"] == pytest.approx(dict(n=2, mean=expected.mean(),
                                                    win_rate=.5, p05=np.quantile(expected, .05)))
    assert row["unconditional"]["n"] == 4
    assert row["unconditional"]["mean"] == pytest.approx(baseline)
    assert row["excess_mean"] == pytest.approx(expected.mean() - baseline)
    assert row["regimes"]["unknown"]["conditional"] == row["conditional"]
    assert row["excess_ci95"] is None and row["warnings"]
    assert empty["conditional"]["n"] == 0 and empty["excess_mean"] is None
    json.dumps([row, empty], allow_nan=False)


def test_bootstrap_reproducible_and_paired_across_assets():
    panel = {"A": candles(np.arange(1, 151)), "B": candles(np.arange(151, 1, -1))}
    flags = {"A": np.arange(150) % 3 == 0, "B": np.zeros(150, bool)}
    rows = study(panel, flags, [3, 5, 7, 14], 0, 0, 42)
    assert rows == study(panel, flags, [3, 5, 7, 14], 0, 0, 42)
    json.dumps(rows, allow_nan=False)
    for row in rows:
        assert row["block_length"] >= row["horizon"]
        low, high = row["excess_ci95"]
        assert low < high
        assert row["regimes"]["up"]["conditional"]["n"] > 0
        assert row["regimes"]["flat_or_down"]["conditional"]["n"] == 0
    both = {name: np.ones(150, bool) for name in panel}
    assert study(panel, both, [5], 0, 0, 42)[0]["excess_ci95"] == pytest.approx([0, 0])
    neither = {name: ~mask for name, mask in both.items()}
    row = study(panel, neither, [5], 0, 0, 42)[0]
    assert row["excess_ci95"] is None and row["warnings"]
    assert row["unconditional"]["n"] == 288


def test_reject_invalid_inputs():
    panel = {"A": candles([1, 2, 3])}
    with pytest.raises(ValueError, match="unknown"):
        signals(panel, rule("bad"))
    with pytest.raises(ValueError, match="boolean"):
        study(panel, {"A": np.ones(2, bool)}, [1], 0, 0, 0)
    with pytest.raises(ValueError, match="positive"):
        study(panel, {"A": np.ones(3, bool)}, [0], 0, 0, 0)
