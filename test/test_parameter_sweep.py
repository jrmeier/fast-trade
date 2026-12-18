"""Independent arithmetic/ledger checks for the batch research screener."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.parameter_sweep import FAMILIES, PARAMETERS, PERIODS, build_market, evaluate, generate_configs
from fast_trade.ml import parameter_sweep


EPOCH = datetime(2026, 8, 11)


@pytest.fixture(params=["native", "python"], autouse=True)
def accounting_execution(request, monkeypatch):
    # Apply the independent ledger expectations to native execution and the
    # instrumentable Python form; coverage cannot inspect Numba's machine code.
    if request.param == "python":
        monkeypatch.setattr(parameter_sweep, "_kernel", parameter_sweep._kernel.py_func)


def candles(closes, opens=None, volumes=None, start=EPOCH):
    close = np.asarray(closes, dtype=float)
    opening = close.copy() if opens is None else np.asarray(opens, dtype=float)
    return pl.DataFrame({
        "date": [start + timedelta(minutes=i) for i in range(len(close))],
        "open": opening, "high": np.maximum(opening, close), "low": np.minimum(opening, close),
        "close": close, "volume": np.ones(len(close)) if volumes is None else volumes,
    })


def config(family="momentum", **changes):
    values = dict(lookback=3, slow=6 if family == "ema_cross" else 0, entry_threshold=.05,
                  exit_threshold=0., direction=1, stop_loss=0., take_profit=0., max_holding=256, cooldown=256)
    values.update(changes)
    return generate_configs(family, 1).with_columns([pl.lit(v).alias(k) for k, v in values.items()])


def result(frame, cfg=None, family="momentum", funding=None, **kwargs):
    return evaluate(build_market(frame, 1, funding), family, config(family) if cfg is None else cfg,
                    **kwargs).row(0, named=True)


def test_invalid_sources_and_execution_requests_rejected():
    frame = candles([100.] * 6)
    for kwargs in [{"family": "unknown"}, {"count": -1}, {"count": 1.5}]:
        with pytest.raises(ValueError):
            generate_configs(**({"family": "momentum"} | kwargs))
    with pytest.raises(ValueError, match="UTC datetime"):
        build_market(frame.with_columns(pl.col("date").cast(pl.String)), 1)
    with pytest.raises(ValueError, match="whole seconds"):
        build_market(frame.with_columns(pl.col("date") + pl.duration(milliseconds=1)), 1)
    with pytest.raises(ValueError, match="divisor"):
        build_market(frame, 7)
    with pytest.raises(ValueError, match="OHLC range"):
        build_market(frame.with_columns(pl.lit(1.).alias("high")), 1)
    with pytest.raises(ValueError, match="complete target bars"):
        build_market(frame.head(2), 5)
    with pytest.raises(ValueError, match="oracle_price"):
        build_market(frame, 1, pl.DataFrame({"date": [EPOCH], "rate": [0.], "oracle_price": [0.]}))
    market = build_market(frame, 1)
    assert evaluate(market, "momentum", config(), start=EPOCH.isoformat())["return_pct"][0] == 0
    for kwargs in [{"start": 123}, {"start": EPOCH, "stop": EPOCH},
                   {"fee_rate": np.nan}, {"slippage_rate": -0.1}]:
        with pytest.raises(ValueError):
            evaluate(market, "momentum", config(), **kwargs)
    for bad in [pl.concat([config(), config()]), config(lookback=3.5), config(direction=2)]:
        with pytest.raises(ValueError):
            evaluate(market, "momentum", bad)
    with pytest.raises(ValueError, match="EMA slow"):
        evaluate(market, "ema_cross", config("ema_cross", slow=3))


def test_short_open_gap_stops_insolvent_account_before_another_fill():
    frame = candles([100, 100, 100, 90, 90, 250], [100, 100, 100, 100, 100, 250])
    got = result(frame, config(direction=-1), fee_rate=0, slippage_rate=0)
    assert got["bankrupt"] and got["final_equity"] == pytest.approx(-.5)
    assert got["completed_trades"] == 0


def test_entry_costs_cannot_leave_an_insolvent_position_running():
    frame = candles([100, 100, 100, 110, 110, 110], [100] * 6)
    got = result(frame, fee_rate=.9, slippage_rate=.9)
    expected = 1 - .9 + (100 - 190) / 190
    assert got["bankrupt"] and got["final_equity"] == pytest.approx(expected)
    assert got["completed_trades"] == 0


def test_terminal_funding_can_exhaust_remaining_short_margin():
    frame = candles([100, 100, 100, 90, 90, 199], [100] * 6,
                    start=EPOCH + timedelta(minutes=54))
    funding = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [-.04], "oracle_price": [200.]})
    got = result(frame, config(direction=-1), funding=funding, fee_rate=0, slippage_rate=0)
    assert got["funding_pnl"] == pytest.approx(-.08)
    assert got["bankrupt"] and got["final_equity"] == pytest.approx(-.07)
    assert got["completed_trades"] == 0


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("slip", [0., .01])
def test_next_open_fee_and_adverse_slippage_arithmetic(side, slip):
    close = [100, 100, 100, 100 + side * 10, 100, 100 + side * 10, 100 + side * 10]
    entry_open, exit_open = (120, 80) if side == 1 else (80, 120)
    frame = candles(close, [100, 100, 100, 100, entry_open, exit_open, 100])
    fee = .003
    got = result(frame, config(direction=side), fee_rate=fee, slippage_rate=slip)
    entry, exit_price = entry_open * (1 + side * slip), exit_open * (1 - side * slip)
    size = 1 / entry
    expected = 1 - fee + side * size * (exit_price - entry) - size * exit_price * fee
    assert got["final_equity"] == pytest.approx(expected)
    assert got["return_pct"] == pytest.approx((expected - 1) * 100)
    assert got["completed_trades"] == 1
    assert got["exposure_pct"] == pytest.approx(100 / 7)
    assert got["max_drawdown_pct"] == pytest.approx((1 - expected) * 100)


@pytest.mark.parametrize("risk,close,exit_open,expected", [
    ({"stop_loss": .05}, 90, 70, .7),
    ({"take_profit": .05}, 110, 120, 1.2),
    ({"max_holding": 1}, 110, 120, 1.2),
])
def test_risk_signals_execute_next_open_not_threshold(risk, close, exit_open, expected):
    frame = candles([100, 100, 100, 110, close, 115], [100, 100, 100, 100, 100, exit_open])
    got = result(frame, config(**risk), fee_rate=0, slippage_rate=0)
    assert got["final_equity"] == pytest.approx(expected)
    assert got["completed_trades"] == 1


def test_intrabar_extrema_never_trigger_risk_fills():
    frame = candles([100, 100, 100, 110, 110, 110], [100] * 6)
    extreme = frame.with_columns(pl.when(pl.int_range(pl.len()) == 4).then(1).otherwise(pl.col("low")).alias("low"))
    extreme = extreme.with_columns(pl.when(pl.int_range(pl.len()) == 4).then(1000).otherwise(pl.col("high")).alias("high"))
    cfg = config(stop_loss=.05, take_profit=.5)
    assert result(extreme, cfg, fee_rate=0, slippage_rate=0) == result(frame, cfg, fee_rate=0, slippage_rate=0)
    assert result(extreme, cfg, fee_rate=0, slippage_rate=0)["final_equity"] == pytest.approx(1.1)


def test_pending_risk_exit_waits_through_zero_volume_and_recovery():
    frame = candles([100, 100, 100, 110, 90, 100, 105, 100],
                    [100, 100, 100, 100, 100, 70, 60, 90], [1., 1., 1., 1., 1., 0., 0., 1.])
    got = result(frame, config(stop_loss=.05), fee_rate=0, slippage_rate=0)
    assert got["final_equity"] == pytest.approx(.9)
    assert got["completed_trades"] == 1
    assert got["exposure_pct"] == pytest.approx(3 / 8 * 100)


def test_pending_entry_waits_for_observed_bar():
    frame = candles([100, 100, 100, 110, 110, 110, 120],
                    [100, 100, 100, 100, 40, 50, 120], [1., 1., 1., 1., 0., 0., 1.])
    got = result(frame, fee_rate=0, slippage_rate=0)
    assert got["final_equity"] == 1
    assert got["completed_trades"] == 1
    assert got["exposure_pct"] == pytest.approx(100 / 7)


def test_terminal_zero_volume_rejected_but_adjusted_stop_works():
    frame = candles([100, 100, 100, 110, 110, 110], volumes=[1., 1., 1., 1., 1., 0.])
    with pytest.raises(ValueError, match="Unfillable terminal"):
        result(frame)
    assert result(frame, stop=EPOCH + timedelta(minutes=5))["completed_trades"] == 1


def test_mixed_bar_pending_entry_requires_observed_opening_minute():
    frame = candles([100.] * 15 + [110.] * 9 + [200.] * 6,
                    volumes=[1.] * 20 + [0.] * 4 + [1.] * 6)
    market = build_market(frame, 5)
    assert market.frame["volume"][4] > 0
    assert not market.frame["open_fillable"][4]
    assert market.frame["close_fillable"][4]
    got = evaluate(market, "momentum", config(), fee_rate=0, slippage_rate=0).row(0, named=True)
    assert got["final_equity"] == 1  # enter at observed 00:25 open=200, not padded 00:20 open=110
    assert got["completed_trades"] == 1
    assert got["exposure_pct"] == pytest.approx(100 / 6)


def test_mixed_bar_pending_risk_exit_requires_observed_opening_minute():
    close = [100.] * 15 + [110.] * 9 + [90.] * 5 + [200.] * 6
    volume = [1.] * 25 + [0.] * 4 + [1.] * 6
    market = build_market(candles(close, volumes=volume), 5)
    assert not market.frame["open_fillable"][5] and market.frame["volume"][5] > 0
    got = evaluate(market, "momentum", config(stop_loss=.05), fee_rate=0, slippage_rate=0).row(0, named=True)
    assert got["final_equity"] == pytest.approx(200 / 110)  # held through padded 00:25 open=90
    assert got["completed_trades"] == 1
    assert got["exposure_pct"] == pytest.approx(2 / 7 * 100)


def test_mixed_bar_terminal_liquidation_requires_observed_closing_minute():
    market = build_market(candles([100.] * 15 + [110.] * 15, volumes=[1.] * 29 + [0.]), 5)
    assert market.frame["volume"][-1] > 0 and market.frame["open_fillable"][-1]
    assert not market.frame["close_fillable"][-1]
    with pytest.raises(ValueError, match="Unfillable terminal"):
        evaluate(market, "momentum", config())
    trimmed = evaluate(market, "momentum", config(), stop=EPOCH + timedelta(minutes=25),
                       fee_rate=0, slippage_rate=0)
    assert trimmed["completed_trades"][0] == 1


def test_donchian_excludes_current_bar_and_all_indicators_are_causal():
    frame = candles([100, 100, 100, 110, 110, 110], [100, 100, 100, 100, 105, 110])
    market = build_market(frame, 1)
    p = list(PERIODS).index(3)
    assert market.indicators[4, p, 3] == 100
    assert market.indicators[4, p, 4] == 110
    got = evaluate(market, "donchian_breakout", config("donchian_breakout", entry_threshold=0,
                                                    exit_threshold=.5), fee_rate=0, slippage_rate=0)
    assert got["final_equity"][0] == pytest.approx(110 / 105)
    future_changed = candles([100, 100, 100, 110, 110, 1000], [100, 100, 100, 100, 105, 1000])
    np.testing.assert_allclose(market.indicators[:, :, :5], build_market(future_changed, 1).indicators[:, :, :5],
                               equal_nan=True)


@pytest.mark.parametrize("side", [1, -1])
def test_funding_sign_and_exit_boundary_order(side):
    frame = candles([100, 100, 100, 100 + 10 * side, 100 + 10 * side, 100, 100, 100],
                    [100] * 8, start=EPOCH + timedelta(minutes=54))
    funding = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [.01], "oracle_price": [200.]})
    got = result(frame, config(direction=side), funding=funding, fee_rate=0, slippage_rate=0)
    assert got["funding_pnl"] == pytest.approx(-side * .02)
    assert got["final_equity"] == pytest.approx(1 - side * .02)
    assert got["completed_trades"] == 1


def test_funding_precedes_entry_and_applies_on_zero_volume_boundary():
    fund = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [.01], "oracle_price": [200.]})
    entry_at_hour = candles([100, 100, 100, 110, 110, 110], [100] * 6,
                           start=EPOCH + timedelta(minutes=56))
    assert result(entry_at_hour, funding=fund, fee_rate=0, slippage_rate=0)["funding_pnl"] == 0
    pending_exit = candles([100, 100, 100, 110, 110, 100, 100, 100], [100] * 8,
                           [1., 1., 1., 1., 1., 1., 0., 1.], start=EPOCH + timedelta(minutes=54))
    got = result(pending_exit, funding=fund, fee_rate=0, slippage_rate=0)
    assert got["funding_pnl"] == pytest.approx(-.02)
    assert got["exposure_pct"] == pytest.approx(3 / 8 * 100)


@pytest.mark.parametrize("side", [1, -1])
def test_terminal_funding_then_final_close_slippage_and_fee(side):
    close = [100, 100, 100, 100 + 10 * side, 100 + 10 * side, 100 + 10 * side]
    frame = candles(close, [100] * 6, start=EPOCH + timedelta(minutes=54))
    fund = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [.01], "oracle_price": [200.]})
    got = result(frame, config(direction=side), funding=fund, fee_rate=.001, slippage_rate=.002)
    entry, exit_price = 100 * (1 + side * .002), close[-1] * (1 - side * .002)
    quantity = side / entry
    payment = -quantity * 200 * .01
    expected = 1 - .001 + payment + quantity * (exit_price - entry) - abs(quantity) * exit_price * .001
    assert got["funding_pnl"] == pytest.approx(payment)
    assert got["final_equity"] == pytest.approx(expected)
    assert got["completed_trades"] == 1


def test_proxy_funding_and_unavailable_status_and_nominal_jitter_metadata():
    frame = candles([100, 100, 100, 110, 110, 110], [100] * 6, start=EPOCH + timedelta(minutes=54))
    assert build_market(frame, 1).funding_status == "unavailable"
    fund = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [.01],
                         "actual_date": [EPOCH + timedelta(hours=1, milliseconds=700)]})
    market = build_market(frame, 1, fund)
    assert market.funding_status == "open_proxy"
    assert "last close" in market.funding_caveat and "nominal hours" in market.funding_caveat
    assert market.funding[-1] == pytest.approx(1.1)
    assert evaluate(market, "momentum", config(), fee_rate=0, slippage_rate=0)["funding_pnl"][0] == pytest.approx(-.011)


@pytest.mark.parametrize("side", [1, -1])
def test_subwindow_terminal_proxy_funding_ignores_future_open(side):
    funding = pl.DataFrame({"date": [EPOCH + timedelta(hours=1)], "rate": [.01]})
    outputs = []
    last_close = 100 + side * 10
    for future_open in [100., 500.]:
        frame = candles([100.] * 3 + [last_close] * 3 + [future_open], [100.] * 6 + [future_open],
                        start=EPOCH + timedelta(minutes=54))
        got = result(frame, config(direction=side), funding=funding, stop=EPOCH + timedelta(hours=1),
                     fee_rate=0, slippage_rate=0)
        assert got["funding_pnl"] == pytest.approx(-side / 100 * last_close * .01)
        assert got["final_equity"] == pytest.approx(1.1 - side / 100 * last_close * .01)
        outputs.append(got)
    assert outputs[0] == outputs[1]


def test_missing_or_duplicate_funding_hours_rejected():
    frame = candles([100.] * 120)
    incomplete = pl.DataFrame({"date": [EPOCH, EPOCH + timedelta(hours=1)], "rate": [0., 0.]})
    with pytest.raises(ValueError, match="Missing hourly funding"):
        build_market(frame, 1, incomplete)
    duplicate = pl.concat([incomplete, incomplete.tail(1)])
    with pytest.raises(ValueError, match="ordered unique"):
        build_market(frame, 1, duplicate)


def test_ohlcv_aggregation_complete_edges_and_timezone():
    frame = candles(np.arange(1, 13) + 100, np.arange(1, 13) + 99,
                    np.arange(1, 13, dtype=float), start=EPOCH + timedelta(minutes=1))
    market = build_market(frame.with_columns(pl.col("date").dt.replace_time_zone("UTC")), 5)
    assert len(market.frame) == 1
    assert market.frame.row(0, named=True) == {"date": EPOCH + timedelta(minutes=5), "open": 104.,
                                             "high": 109., "low": 104., "close": 109., "volume": 35.,
                                             "open_fillable": True, "close_fillable": True}


@pytest.mark.parametrize("bounds", [
    {"start": EPOCH - timedelta(days=1)},
    {"stop": EPOCH + timedelta(days=1)},
    {"start": EPOCH - timedelta(days=1), "stop": EPOCH + timedelta(days=1)},
])
def test_explicit_bounds_outside_market_extent_rejected(bounds):
    with pytest.raises(ValueError, match="outside retained complete market extent"):
        result(candles([100.] * 6), **bounds)


@pytest.mark.parametrize("start_minute,stop_minute", [(0, 10), (5, 15)])
def test_explicit_bounds_cannot_include_dropped_edge_bins(start_minute, stop_minute):
    market = build_market(candles([100.] * 12, start=EPOCH + timedelta(minutes=1)), 5)
    assert market.frame["date"].to_list() == [EPOCH + timedelta(minutes=5)]
    with pytest.raises(ValueError, match="outside retained complete market extent"):
        evaluate(market, "momentum", config(), start=EPOCH + timedelta(minutes=start_minute),
                 stop=EPOCH + timedelta(minutes=stop_minute))
    assert evaluate(market, "momentum", config(), start=EPOCH + timedelta(minutes=5),
                    stop=EPOCH + timedelta(minutes=10))["final_equity"][0] == 1


@pytest.mark.parametrize("name,value,dtype", [
    ("cooldown", 1e20, pl.Float64), ("max_holding", 1e20, pl.Float64),
    ("cooldown", 2**63 - 1, pl.Int64), ("cooldown", 2**64 - 1, pl.UInt64),
    ("cooldown", 2**53 + 1, pl.Int64), ("cooldown", "1", pl.String),
])
def test_integer_parameters_reject_overflow_and_lossy_coercion(name, value, dtype):
    close = 100 * 1.1 ** np.arange(12)
    market = build_market(candles(close, np.r_[close[0], close[:-1]]), 1)
    cfg = config(max_holding=1)
    baseline = evaluate(market, "momentum", cfg, fee_rate=0, slippage_rate=0)
    assert baseline["completed_trades"][0] == 1 and baseline["final_equity"][0] == pytest.approx(1.1)
    cfg = cfg.with_columns(pl.Series(name, [value], dtype=dtype))
    with pytest.raises(ValueError, match="integer"):
        evaluate(market, "momentum", cfg, fee_rate=0, slippage_rate=0)


@pytest.mark.parametrize("mutation", ["gap", "duplicate", "unsorted", "subminute", "null", "negative_volume"])
def test_invalid_minute_input_rejected(mutation):
    frame = candles([100.] * 10)
    if mutation == "gap":
        frame = frame.filter(pl.int_range(pl.len()) != 5)
    elif mutation == "duplicate":
        frame = pl.concat([frame.head(5), frame.slice(4)])
    elif mutation == "unsorted":
        frame = frame.reverse()
    elif mutation == "subminute":
        frame = frame.with_columns(pl.col("date") + timedelta(seconds=1))
    elif mutation == "null":
        frame = frame.with_columns(pl.lit(None).cast(pl.Float64).alias("close"))
    else:
        frame = frame.with_columns(pl.lit(-1.).alias("volume"))
    with pytest.raises(ValueError):
        build_market(frame)


@pytest.mark.parametrize("family", FAMILIES)
def test_configs_are_deterministic_unique_bounded_and_varied(family):
    cfg = generate_configs(family)
    assert len(cfg) == 5000
    assert cfg.equals(generate_configs(family))
    assert not cfg.equals(generate_configs(family, seed=7))
    assert cfg.select(PARAMETERS).unique().height == 5000
    assert cfg["config_id"].n_unique() == 5000
    assert cfg["lookback"].min() >= 3 and cfg["lookback"].max() <= 256
    for name in ("direction", "stop_loss", "take_profit", "max_holding", "cooldown"):
        assert cfg[name].n_unique() >= 3
    if family == "ema_cross":
        assert (cfg["slow"] > cfg["lookback"]).all()
    market = build_market(candles([100.] * 300), 1)
    stats = evaluate(market, family, cfg.head(20))
    assert stats["completed_trades"].sum() == 0
    assert stats["exposure_pct"].sum() == 0
    assert stats["return_pct"].sum() == 0
    assert (stats["final_equity"] == 1).all()
    assert evaluate(market, family, generate_configs(family, 0)).height == 0


def test_windows_start_fresh_but_retain_indicator_history():
    frame = candles([100, 100, 100, 110, 110, 110, 110, 110], [100] * 8)
    start, stop = EPOCH + timedelta(minutes=4), EPOCH + timedelta(minutes=6)
    got = result(frame, start=start.replace(tzinfo=timezone.utc), stop=stop, fee_rate=0, slippage_rate=0)
    assert got["final_equity"] == pytest.approx(1.1)
    assert got["exposure_pct"] == 50  # no entry on the first window open
    assert got["completed_trades"] == 1
    with pytest.raises(ValueError, match="align"):
        result(frame, start=start + timedelta(seconds=1))


def test_bankruptcy_stops_all_later_fills_and_preserves_negative_equity():
    frame = candles([100, 100, 100, 90, 100, 400, 100, 90, 100, 100], [100] * 10)
    # The short closes normally at bar 5 open before the jump, so delay its
    # pending exit through that unfillable open to test a held-short bankruptcy.
    frame = frame.with_columns(pl.when(pl.int_range(pl.len()) == 5).then(0.).otherwise(pl.col("volume")).alias("volume"))
    got = result(frame, config(direction=-1, cooldown=0), fee_rate=0, slippage_rate=0)
    assert got["bankrupt"]
    assert got["final_equity"] == pytest.approx(-2.)
    assert got["return_pct"] == pytest.approx(-300.)
    assert got["max_drawdown_pct"] == pytest.approx(300.)
    assert got["completed_trades"] == 0


def _reference_signals(frame, family, cfg):
    """Scalar TA calculations from raw bars, independent of cached indicators."""
    close, high, low = (frame[c].to_list() for c in ("close", "high", "low"))
    p, q = cfg["lookback"], cfg["slow"]
    ema, slow, gain, loss = close[0], close[0], 0., 0.
    signals = []
    for i, price in enumerate(close):
        if i:
            ema += 2 / (p + 1) * (price - ema)
            slow += 2 / (q + 1) * (price - slow)
            up, down = max(price - close[i - 1], 0), max(close[i - 1] - price, 0)
            gain = up if i == 1 else gain + (up - gain) / p
            loss = down if i == 1 else loss + (down - loss) / p
        a, b = cfg["entry_threshold"], cfg["exit_threshold"]
        if family == "ema_cross":
            v = ema / slow - 1 if i + 1 >= q else float("nan")
            flags = v > a, v < -a, v <= b, v >= -b
        elif family == "rsi_reversion":
            v = (50 if gain == loss == 0 else 100 if loss == 0 else 100 - 100 / (1 + gain / loss))
            v = v if i >= p else float("nan")
            flags = v < a, v > 100 - a, v >= b, v <= 100 - b
        elif family == "bollinger_reversion":
            sample = close[i + 1 - p:i + 1] if i + 1 >= p else []
            mean = sum(sample) / p
            std = (sum((x - mean) ** 2 for x in sample) / p) ** .5
            v = (price - mean) / std if sample and std > 0 else float("nan")
            flags = v < -a, v > a, v >= -b, v <= b
        elif family == "donchian_breakout":
            upper = max(high[i - p:i]) if i >= p else float("nan")
            lower = min(low[i - p:i]) if i >= p else float("nan")
            flags = price > upper * (1 + a), price < lower * (1 - a), \
                price <= lower + (upper - lower) * b, price >= upper - (upper - lower) * b
        else:
            v = price / close[i - p] - 1 if i >= p else float("nan")
            flags = v > a, v < -a, v <= b, v >= -b
        signals.append(flags)
    return signals


def reference_ledger(frame, family, cfg, funding, begin, end, fee, slip):
    """Plain Python signed-position ledger; never invokes the batch kernel."""
    rows, signals = frame.to_dicts(), _reference_signals(frame, family, cfg)
    funding_by_date = {row["date"]: row["rate"] * row["oracle_price"] for row in funding.to_dicts()}
    collateral, units, entry_price = 1., 0., 0.
    action, entry_bar, eligible = None, None, begin
    completed, exposure, net_funding, peak, dd = 0, 0, 0., 1., 0.
    for i in range(begin, end):
        row = rows[i]
        payment = -units * funding_by_date.get(row["date"], 0.)
        collateral += payment
        net_funding += payment
        assert collateral + units * (row["open"] - entry_price) > 0
        if action is not None and row["volume"] > 0:
            if action == "exit":
                fill = row["open"] * (1 - np.sign(units) * slip)
                collateral += units * (fill - entry_price) - abs(units) * fill * fee
                units, eligible = 0., i + cfg["cooldown"]
                completed += 1
            else:
                entry_price = row["open"] * (1 + action * slip)
                units, entry_bar = action * collateral / entry_price, i
                collateral -= abs(units) * entry_price * fee
            action = None
        exposure += units != 0
        equity = collateral + units * (row["close"] - entry_price)
        assert equity > 0
        peak = max(peak, equity)
        dd = max(dd, (peak - equity) / peak)
        if action is not None:
            continue
        buy, sell, exit_long, exit_short = signals[i]
        if units:
            pnl = (row["close"] - entry_price) / entry_price * np.sign(units)
            risk = (cfg["stop_loss"] > 0 and pnl <= -cfg["stop_loss"]) or \
                (cfg["take_profit"] > 0 and pnl >= cfg["take_profit"])
            if risk or i - entry_bar + 1 >= cfg["max_holding"] or (exit_long if units > 0 else exit_short):
                action = "exit"
        elif i >= eligible:
            if buy and cfg["direction"] != -1:
                action = 1
            elif sell and cfg["direction"] != 1:
                action = -1
    if units:
        end_time = rows[end - 1]["date"] + timedelta(minutes=1)
        payment = -units * funding_by_date.get(end_time, 0.)
        collateral += payment
        net_funding += payment
        fill = rows[end - 1]["close"] * (1 - np.sign(units) * slip)
        collateral += units * (fill - entry_price) - abs(units) * fill * fee
        completed += 1
        dd = max(dd, (peak - collateral) / peak)
    return {"final_equity": collateral, "return_pct": (collateral - 1) * 100,
            "completed_trades": completed, "exposure_pct": exposure / (end - begin) * 100,
            "max_drawdown_pct": dd * 100, "funding_pnl": net_funding, "bankrupt": False}


@pytest.mark.parametrize("family", FAMILIES)
def test_compiled_kernel_matches_independent_scalar_ta_and_ledger(family):
    rng = np.random.default_rng(903)
    close = 100 * np.exp(.1 * np.sin(np.arange(360) / 13) + rng.normal(0, .01, 360))
    opens = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, .003, 360))
    volume = np.ones(360)
    volume[[43, 44, 90, 121]] = 0
    frame = candles(close, opens, volume)
    fund = pl.DataFrame({"date": [EPOCH + timedelta(hours=h) for h in range(7)],
                         "rate": [(-1) ** h * .001 for h in range(7)], "oracle_price": [110.] * 7})
    cfgs = generate_configs(family, 40, seed=19)
    # Ensure both directions and active short lookbacks are exercised in every family.
    cfgs = cfgs.with_columns(pl.lit(3).alias("lookback"), pl.lit(6 if family == "ema_cross" else 0).alias("slow"))
    market = build_market(frame, 1, fund)
    got = evaluate(market, family, cfgs, start=EPOCH + timedelta(minutes=30),
                   stop=EPOCH + timedelta(minutes=331), fee_rate=.00045, slippage_rate=.0001)
    assert got["completed_trades"].sum() > 0
    for cfg, actual in zip(cfgs.to_dicts(), got.to_dicts()):
        expected = reference_ledger(frame, family, cfg, fund, 30, 331, .00045, .0001)
        for metric, value in expected.items():
            assert actual[metric] == pytest.approx(value, abs=1e-10), (family, cfg["config_id"], metric)
