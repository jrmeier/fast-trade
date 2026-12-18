from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.research import forecast


CFG = dict(fee=.001, slippage=.0002, training_days=90, seed=71)
RULE = dict(horizon=5, threshold=0.25)


def bars(n, phase=0):
    t = np.arange(n)
    price = 100 + .05 * t + 4 * np.sin(t / 8 + phase)
    return pl.DataFrame({
        "date": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)],
        "open": price, "high": price + 1, "low": price - 1,
        "close": price, "volume": np.ones(n),
    })


def test_ranked_signals_prefix_invariance():
    panel = {"ETH": bars(180, 2), "BTC": bars(180)}
    full = forecast.ranked_signals(panel, RULE, CFG)
    assert all(flags.any() for flags in full.values())
    assert not (full["BTC"] & full["ETH"]).any()
    for n in (1, 60, 61, 89, 91, 124, 159):
        prefix = {name: frame.head(n) for name, frame in panel.items()}
        partial = forecast.ranked_signals(prefix, RULE, CFG)
        for name, flags in full.items():
            np.testing.assert_array_equal(partial[name], flags[:n])


def test_insufficient_matured_history():
    # February's fit has fewer than 30 usable pooled rows after warmup and purge.
    panel = {"A": bars(60), "B": bars(60, 1)}
    result = forecast.ranked_signals(panel, dict(RULE, threshold=-100), CFG)
    assert set(result) == set(panel)
    for flags in result.values():
        assert flags.dtype == np.bool_ and flags.shape == (60,)
        assert not flags.any()


def test_percentage_point_cutoff_ties_and_missing_predictions(monkeypatch):
    panel = {"B": bars(5), "A": bars(5)}

    def predict(frames, config, start, stop):
        assert frames is panel
        assert config == dict(model="ridge", pooled=True, horizon_days=5, training_days=90,
                              fee_rate=.001, slippage_rate=.0002, random_seed=71)
        assert (start, stop) == ("2024-01-01", "2024-01-06")
        return pl.DataFrame({"predicted_net_return": [
            None, None, .0025, .002, .003, .003, .004, .005, .003, None,
        ]}), []

    monkeypatch.setattr(forecast, "forecast_expected_returns", predict)
    flags = forecast.ranked_signals(panel, RULE, CFG)
    assert flags["A"].tolist() == [False, False, True, False, True]
    assert flags["B"].tolist() == [False, False, False, True, False]


def test_misaligned_panel_rejected():
    with pytest.raises(ValueError, match="aligned"):
        forecast.ranked_signals({"A": bars(40), "B": bars(41).tail(40)}, RULE, CFG)
