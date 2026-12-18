import json
from datetime import date, timedelta
from math import sqrt

import numpy as np
import polars as pl
import pytest

from fast_trade.research.portfolio import simulate


def run(opens, signals, horizon=2, start=0, stop=None, fee=0, slippage=0, seed=7, closes=None, **options):
    n = len(next(iter(opens.values())))
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    panel = {a: pl.DataFrame({"date": dates, "open": values}) for a, values in opens.items()}
    if closes is not None:
        for asset, values in closes.items():
            panel[asset] = panel[asset].with_columns(pl.Series("close", values))
    flags = {a: np.isin(np.arange(n), signals.get(a, [])) for a in panel}
    result = simulate(panel, flags, {"horizon": horizon, **options}, start, stop or n, fee, slippage, 1000, seed)
    json.dumps(result, allow_nan=False)
    return result


def test_prior_close_ties_busy_signals_and_rollover():
    prices = {"B": [1, 1, 1, 10, 8, 30], "A": [1, 10, 8, 12, 20, 50]}
    metrics, trades, equity = run(prices, {"B": [0, 1, 2, 3], "A": [0]}, stop=5)
    assert [(t["asset"], t["entry_date"], t["exit_date"]) for t in trades] == [
        ("A", "2025-01-02", "2025-01-04"),
        ("B", "2025-01-04", "2025-01-05"),
    ]
    assert [row["equity"] for row in equity] == [1000, 1000, 800, 1200, 960]
    assert metrics["trades"] == 2
    assert metrics["exposure_pct"] == 75
    assert metrics["expectancy_pct"] == pytest.approx(0)
    assert metrics["drawdown_pct"] == pytest.approx(20)
    assert metrics["return_pct"] == pytest.approx(-4)


def test_fold_start_and_final_liquidation_costs():
    prices = {"A": [999, 10, 15, 20, 1], "B": [1, 50, 45, 25, 999]}
    metrics, trades, equity = run(prices, {"A": [0]}, horizon=7, start=1, stop=4, fee=.01, slippage=.02)
    trade, = trades
    assert trade["entry_price"] == pytest.approx(10.2)
    assert trade["exit_price"] == pytest.approx(19.6)
    units = 1000 / (10.2 * 1.01)
    final = units * 19.6 * .99
    assert trade["quantity"] == pytest.approx(units)
    assert trade["pnl"] == pytest.approx(final - 1000)
    assert [r["equity"] for r in equity] == pytest.approx([units * 10, units * 15, final])
    assert metrics["random_pct"] == pytest.approx(metrics["return_pct"])
    assert metrics["exposure_pct"] == 100
    hold = ((2 + .5) / 2 * .98 * .99 / (1.02 * 1.01) - 1) * 100
    assert metrics["buy_hold_pct"] == pytest.approx(hold)
    assert metrics["excess_pct"] == pytest.approx(metrics["return_pct"] - hold)
    daily = np.array([1.2 / (1.02 * 1.01) - 1, 1.25 / 1.2 * .98 * .99 - 1])
    assert metrics["buy_hold_sharpe"] == pytest.approx(sqrt(365) * daily.mean() / daily.std(ddof=1))


def test_stop_at_entry_day_close_fills_at_gapped_next_open():
    prices = {"A": [99, 100, 70, 125, 150]}
    closes = {"A": [50, 90, 100, 100, 100]}
    metrics, trades, _ = run(prices, {"A": [0]}, start=1, horizon=3, closes=closes, stop_loss=.1)
    trade, = trades
    assert trade["exit_date"] == "2025-01-03"
    assert trade["exit_price"] == 70
    assert metrics["return_pct"] == pytest.approx(-30)
    assert metrics["exposure_pct"] == pytest.approx(100 / 3)
    disabled = run(prices, {"A": [0]}, start=1, horizon=3, closes=closes, stop_loss=0)
    assert disabled == run(prices, {"A": [0]}, start=1, horizon=3, closes=closes)
    assert disabled[0]["return_pct"] == pytest.approx(50)


def test_stop_uses_slipped_entry_without_fee_and_ignores_open_breach():
    prices = {"A": [99, 100, 80, 85, 120]}
    closes = {"A": [50, 92, 91, 100, 100]}
    _, trades, _ = run(prices, {"A": [0]}, horizon=3, closes=closes, stop_loss=.1, fee=.01, slippage=.02)
    trade, = trades
    assert trade["exit_date"] == "2025-01-04"
    assert trade["exit_price"] == pytest.approx(85 * .98)


@pytest.mark.parametrize("fraction", [-.1, 1, float("nan"), True, "0.1"])
def test_invalid_stop(fraction):
    with pytest.raises(ValueError, match="stop_loss"):
        run({"A": [1, 2]}, {}, stop_loss=fraction)


def test_idle_days_and_seeded_random_timing():
    prices = {"A": [1, 10, 11, 22, 11, 33]}
    result = run(prices, {"A": [0]}, horizon=1)
    assert result == run(prices, {"A": [0]}, horizon=1)
    metrics, _, equity = result
    assert len(equity) == 6
    daily = np.array([0, .1, 0, 0, 0])
    assert metrics["sharpe"] == pytest.approx(sqrt(365) * daily.mean() / daily.std(ddof=1))
    assert metrics["exposure_pct"] == 20
    controls = {round(run(prices, {"A": [0]}, horizon=1, seed=i)[0]["random_pct"]) for i in range(32)}
    assert controls == {10, 100, -50, 200}


@pytest.mark.parametrize("stop", [1, 2, 5])
def test_no_entry_on_or_after_final_open(stop):
    metrics, trades, equity = run({"A": [5] * 5}, {"A": [stop - 2, stop - 1]}, stop=stop)
    assert trades == []
    assert len(equity) == stop
    assert all(v == 0 for v in metrics.values())


@pytest.mark.parametrize("options", [{"horizon": 0}, {"start": -1}, {"stop": 3}, {"fee": 1}, {"slippage": -.1}])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        run({"A": [1, 2]}, {}, **options)
