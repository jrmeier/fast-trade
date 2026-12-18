"""Synthetic formula checks and independent physical-spot account fixtures."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml import regime_experts as re


ORIGIN = datetime(2015, 1, 1)


@pytest.fixture(params=["native", "python"], autouse=True)
def execution(request, monkeypatch):
    if request.param == "python":
        for name in ("_state_targets", "_mark", "_episode", "_batch_kernel", "_all_points_kernel"):
            monkeypatch.setattr(re, name, getattr(re, name).py_func)


def candles(n=400, close=None, opening=None, volume=None):
    t = np.arange(n)
    close = 100 * np.exp(.001 * t + .1 * np.sin(t / 9)) if close is None else np.asarray(close, float)
    opening = close * (1 + .005 * np.sin(t / 7)) if opening is None else np.asarray(opening, float)
    return pl.DataFrame({"date": [ORIGIN + timedelta(days=i) for i in range(n)], "open": opening,
                         "high": np.maximum(opening, close) * 1.01, "low": np.minimum(opening, close) * .99,
                         "close": close, "volume": 100 + 20 * np.sin(t) if volume is None else volume})


def bank_with_targets(targets, opening=None, close=None):
    n = len(targets)
    bank = re.build_experts(candles(n, [100.] * n if close is None else close,
                                   [100.] * n if opening is None else opening))
    bank.targets[2] = targets
    return bank


def drawdown(points):
    path = np.r_[1., points]
    return np.max(1 - path / np.maximum.accumulate(path))


def physical_reference(frame, target, start, horizon, fee, slip):
    """Python inventory ledger: cash + shares, entry fee reserved from cash."""
    cash, shares, trades, exposure, events, nav = 1., 0., 0, 0, [], []
    rows = frame.to_dicts()
    for i in range(start, start + horizon):
        raw_open, close = rows[i]["open"], rows[i]["close"]
        events.append(cash + shares * raw_open)
        if target[i - 1] and shares == 0:
            notional = cash / (1 + fee)
            shares = notional / (raw_open * (1 + slip))
            remainder = cash - notional - notional * fee
            assert remainder >= -1e-14  # never borrows for the fee
            cash = 0. if abs(remainder) < 1e-14 else remainder
        elif not target[i - 1] and shares > 0:
            gross = shares * raw_open * (1 - slip)
            cash += gross - gross * fee
            shares = 0.
            trades += 1
        events.append(cash + shares * raw_open)
        events.append(cash + shares * close)
        exposure += shares > 0
        if i == start + horizon - 1 and shares > 0:
            gross = shares * close * (1 - slip)
            cash += gross - gross * fee
            shares = 0.
            trades += 1
        events.append(cash + shares * close)
        nav.append(events[-1])
    return np.array([np.log(cash), drawdown(events), trades, exposure / horizon]), np.array(nav), np.array(events)


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_native_and_python_batch_match_independent_account_for_all_experts(horizon):
    rng = np.random.default_rng(801)
    n = 20
    close = np.exp(rng.normal(4.6, .1, n))
    opening = np.exp(rng.normal(4.6, .1, n))
    bank = re.build_experts(candles(n, close, opening))
    bank.targets[2:] = rng.integers(0, 2, (48, n), dtype=np.uint8)
    starts = np.array([1, 3, 5])
    stats = re.episode_metrics(bank, starts, horizon)
    for j, start in enumerate(starts):
        for expert in range(50):
            expected, _, points = physical_reference(bank.frame, bank.targets[expert], start, horizon, .006, .0002)
            np.testing.assert_allclose(stats[j, expert], expected, atol=1e-12)
            assert stats[j, expert, 1] == pytest.approx(drawdown(points))
    assert stats.shape == (3, 50, 4) and stats.dtype == np.float64
    assert (stats[:, 0] == 0).all()  # cash


def test_initial_previous_close_target_next_open_delay_and_no_rebalancing():
    bank = bank_with_targets([1, 1, 0, 1, 1, 1], [100, 120, 200, 90, 110, 130], [100, 150, 180, 90, 110, 130])
    stats = re.episode_metrics(bank, np.array([1]), 3, fee=0, slip=0)[0, 2]
    # Buy immediately on episode start using target[0], retain the same quantity
    # through day 2, sell on day 3 OPEN using target[2], ignore current target[3].
    assert stats[0] == pytest.approx(np.log(90 / 120))
    assert stats[2] == 1 and stats[3] == pytest.approx(2 / 3)
    np.testing.assert_allclose(re.episode_nav(bank, 1, 3, 2, 0, 0), [150 / 120, 180 / 120, 90 / 120])
    np.testing.assert_allclose(re.episode_metrics(bank, np.array([1, 1]), 3, 0, 0)[0],
                               re.episode_metrics(bank, np.array([1, 1]), 3, 0, 0)[1])


def test_adverse_slippage_fees_terminal_close_and_event_drawdown():
    bank = bank_with_targets([1, 1, 1], [100, 100, 100], [100, 200, 100])
    fee, slip = .006, .0002
    points = re.episode_equity_points(bank, 1, 1, 2, fee, slip)
    quantity = 1 / (100 * (1 + slip) * (1 + fee))
    expected = [1., quantity * 100, quantity * 200, quantity * 200 * (1 - slip) * (1 - fee)]
    np.testing.assert_allclose(points, expected)
    stats = re.episode_metrics(bank, np.array([1]), 1, fee, slip)[0, 2]
    assert stats[0] == pytest.approx(np.log(expected[-1]))
    assert stats[1] == pytest.approx(drawdown(expected))
    assert stats[2] == stats[3] == 1
    assert re.episode_nav(bank, 1, 1, 2, fee, slip)[0] == pytest.approx(expected[-1])


def test_all_equity_points_validates_once_and_matches_selected_paths(monkeypatch):
    bank = bank_with_targets([1, 0, 1, 1, 0, 0], [100, 120, 90, 110, 80, 100])
    original, calls = re._request, []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(re, "_request", counted)
    all_points = re.episode_all_equity_points(bank, 1, 5)
    assert len(calls) == 1 and all_points.shape == (50, 20)
    stats = re.episode_metrics(bank, np.array([1]), 5)[0]
    for expert in range(50):
        np.testing.assert_allclose(all_points[expert], re.episode_equity_points(bank, 1, 5, expert))
        np.testing.assert_allclose(all_points[expert, 3::4], re.episode_nav(bank, 1, 5, expert))
        assert drawdown(all_points[expert]) == pytest.approx(stats[expert, 1])
    # Pool synchronized independent equal-capital paths, never standalone DDs.
    rising_then_falling = bank_with_targets([1, 1, 1], [100, 100, 200], [100, 200, 100])
    pooled = re.episode_all_equity_points(rising_then_falling, 1, 2, 0, 0)[[0, 1]]
    assert drawdown(pooled.mean(axis=0)) == pytest.approx(1 / 3)
    assert np.mean([drawdown(p) for p in pooled]) == pytest.approx(.25)


def reference_target(frame, family, p):
    rows = frame.to_dicts()
    c, high, low, volume = [np.array([row[k] for row in rows]) for k in ("close", "high", "low", "volume")]
    tr = np.maximum.reduce([high - low, np.abs(high - np.r_[c[0], c[:-1]]), np.abs(low - np.r_[c[0], c[:-1]])])
    fast, slow, gain, loss, state, out = c[0], c[0], 0., 0., 0, []
    for i in range(len(rows)):
        if i:
            fast += 2 / (p + 1) * (c[i] - fast)
            slow += 2 / (2 * p + 1) * (c[i] - slow)
            up, down = max(c[i] - c[i - 1], 0), max(c[i - 1] - c[i], 0)
            gain = up if i == 1 else gain + (up - gain) / p
            loss = down if i == 1 else loss + (down - loss) / p
        f, s = fast if i + 1 >= p else np.nan, slow if i + 1 >= 2 * p else np.nan
        m = np.log(c[i]) - np.log(c[i - p]) if i >= p else np.nan
        sm = np.log(c[i]) - np.log(c[i - 2 * p]) if i >= 2 * p else np.nan
        if family == "ema_trend":
            enter, leave = c[i] > f, c[i] <= f
        elif family == "dual_momentum":
            enter, leave = m > 0 and sm > 0, m <= 0 or sm <= 0
        elif family == "donchian_breakout":
            upper = max(high[i - p:i]) if i >= p else np.nan
            half = max(2, p // 2)
            lower = min(low[i - half:i]) if i >= half else np.nan
            enter, leave = c[i] > upper, c[i] < lower
        elif family == "rsi_reversion":
            rsi = (50 if gain == loss == 0 else 100 if loss == 0 else 100 - 100 / (1 + gain / loss))
            enter, leave = i >= p and rsi < 30, i >= p and rsi > 55
        elif family == "bollinger_reversion":
            sample = c[i + 1 - p:i + 1] if i + 1 >= p else np.array([np.nan])
            enter, leave = c[i] < sample.mean() - 1.5 * sample.std(), c[i] >= sample.mean()
        elif family == "trend_pullback":
            enter, leave = c[i] > s and c[i] < f, c[i] >= f or c[i] <= s
        elif family == "volatility_breakout":
            atr = tr[i + 1 - p:i + 1].mean() if i + 1 >= p else np.nan
            enter, leave = i > 0 and c[i] > high[i - 1] + atr and c[i] > f, c[i] < f
        else:
            vm = volume[i - p:i].mean() if i >= p else np.nan
            enter, leave = m > 0 and volume[i] > vm, m <= 0 or volume[i] < .8 * vm
        if leave:
            state = 0
        elif enter:
            state = 1
        out.append(state)
    return out


def test_fixed_catalog_and_all_fifty_target_formulas():
    frame = candles()
    bank = re.build_experts(frame)
    assert bank.targets.shape == (50, 400) and bank.targets.dtype == np.uint8
    assert bank.names == re.NAMES and len(set(bank.names)) == 50
    assert bank.families == re.FAMILIES and bank.dates.dtype == np.dtype("datetime64[us]")
    assert (bank.targets[0] == 0).all() and (bank.targets[1] == 1).all()
    for family in re.STRATEGIES:
        for p in re.LOOKBACKS:
            np.testing.assert_array_equal(bank.targets[bank.names.index(f"{family}_{p}")], reference_target(frame, family, p))


def test_previous_bar_donchian_and_exit_precedence():
    frame = candles(8, [100, 100, 100, 100, 100, 110, 105, 80], [100] * 8)
    bank = re.build_experts(frame)
    np.testing.assert_array_equal(bank.targets[bank.names.index("donchian_breakout_5")], [0, 0, 0, 0, 0, 1, 1, 0])
    entries = np.array([[False, True, False, True, True]])
    exits = np.array([[False, False, False, True, False]])
    np.testing.assert_array_equal(re._state_targets(entries, exits), [[0, 1, 1, 0, 1]])


def test_targets_and_context_are_prefix_and_future_invariant():
    frame = candles()
    bank, prefix = re.build_experts(frame), re.build_experts(frame.head(350))
    future = frame.with_columns([pl.when(pl.int_range(pl.len()) >= 350).then(pl.col(c) * 3)
                                 .otherwise(pl.col(c)).alias(c) for c in re.OHLCV])
    altered = re.build_experts(future)
    np.testing.assert_array_equal(bank.targets[:, :350], prefix.targets)
    np.testing.assert_array_equal(bank.targets[:, :350], altered.targets[:, :350])
    np.testing.assert_allclose(bank.context.drop("date").head(350).to_numpy(), prefix.context.drop("date").to_numpy(),
                               equal_nan=True, atol=1e-11)
    np.testing.assert_allclose(bank.context.drop("date").head(350).to_numpy(), altered.context.drop("date").head(350).to_numpy(),
                               equal_nan=True, atol=1e-11)


def test_context_arithmetic_and_unavailable_history():
    frame = candles()
    context = re.build_experts(frame).context
    c, o, h, low, v = [frame[k].to_numpy() for k in ("close", "open", "high", "low", "volume")]
    r = np.r_[np.nan, np.diff(np.log(c))]
    i = 200
    expected = {"log_return_1": r[i]}
    for p in (5, 20, 60, 120):
        expected[f"momentum_{p}"] = np.log(c[i]) - np.log(c[i - p])
    for p in (5, 20, 60):
        expected[f"realized_vol_{p}"] = np.std(r[i + 1 - p:i + 1], ddof=1)
    for p in (20, 60):
        expected[f"efficiency_{p}"] = abs(c[i] - c[i - p]) / np.abs(np.diff(c[i - p:i + 1])).sum()
    for p in (20, 60, 120):
        expected[f"drawdown_{p}"] = c[i] / max(c[i + 1 - p:i + 1]) - 1
    lv = np.log1p(v)
    returns = r[i - 19:i + 1]
    ema = c[0]
    for price in c[1:i + 1]:
        ema += 2 / 21 * (price - ema)
    true_range = np.maximum.reduce([h - low, abs(h - np.r_[c[0], c[:-1]]), abs(low - np.r_[c[0], c[:-1]])])
    expected.update(volume_z20=(lv[i] - lv[i - 20:i].mean()) / lv[i - 20:i].std(),
                    volume_ratio20=v[i] / v[i - 20:i].mean(), range_pct=(h[i] - low[i]) / c[i],
                    range_mean20=np.mean((h[i - 19:i + 1] - low[i - 19:i + 1]) / c[i - 19:i + 1]),
                    gap_log=np.log(o[i]) - np.log(c[i - 1]), intraday_log=np.log(c[i]) - np.log(o[i]),
                    atr_pct20=true_range[i - 19:i + 1].mean() / c[i],
                    return_skew20=np.mean((returns - returns.mean()) ** 3) / returns.std() ** 3,
                    autocorr20=np.corrcoef(returns, r[i - 20:i])[0, 1], ema_distance20=c[i] / ema - 1,
                    downside_vol20=np.sqrt(np.mean(np.minimum(returns, 0) ** 2)), positive_fraction20=np.mean(returns > 0))
    assert context.width == 26 and set(expected) == set(context.columns) - {"date"}
    for key, value in expected.items():
        assert context[key][i] == pytest.approx(value, abs=1e-10), key
    assert context["momentum_120"].head(120).null_count() == 120
    assert context["autocorr20"].head(21).null_count() == 21
    flat = re.build_experts(candles(200, [100.] * 200, [100.] * 200, np.ones(200))).context
    assert flat["volume_z20"][20] == flat["efficiency_20"][20] == 0
    assert flat["volume_z20"].head(20).null_count() == 20
    assert flat["return_skew20"][-1] is None and flat["autocorr20"][-1] is None


def test_invalid_candles_rejected_and_timezone_supported():
    frame = candles(10)
    for bad in [None, frame.drop("close"), frame.with_columns(pl.col("date").cast(pl.String)),
                frame.with_columns(pl.lit(None).cast(pl.Datetime).alias("date")),
                frame.with_columns(pl.lit(True).alias("volume")), frame.head(0), frame.reverse(),
                frame.filter(pl.int_range(pl.len()) != 5), frame.with_columns(pl.col("date") + pl.duration(hours=1)),
                frame.with_columns(pl.col("date").cast(pl.Datetime("ns")) + pl.duration(nanoseconds=1)),
                frame.with_columns(pl.lit(0.).alias("volume")), frame.with_columns(pl.lit(np.nan).alias("close")),
                frame.with_columns(pl.lit(1.).alias("high")), frame.with_columns(pl.lit(1000.).alias("low"))]:
        with pytest.raises(ValueError):
            re.build_experts(bad)
    aware = frame.with_columns(pl.col("date").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York"))
    assert re.build_experts(aware).frame.equals(re.build_experts(frame).frame)


def test_bank_shape_metadata_and_targets_validated():
    bank = bank_with_targets([0] * 8)
    bad_targets = bank.targets.copy()
    bad_targets[2, 0] = 2
    for bad in [None, replace(bank, dates=bank.dates[:-1]), replace(bank, dates=bank.dates.astype("datetime64[D]")),
                replace(bank, dates=bank.dates + np.timedelta64(1, "D")), replace(bank, names=bank.names[:-1]),
                replace(bank, names=("same",) * 50), replace(bank, families=bank.families[:-1]),
                replace(bank, targets=bank.targets[:49]), replace(bank, targets=bank.targets.astype(float)),
                replace(bank, targets=bad_targets), replace(bank, context=bank.context.head(2))]:
        with pytest.raises(ValueError):
            re.episode_metrics(bad, np.array([1]), 2)


def test_episode_input_guards_and_empty_batch():
    bank = bank_with_targets([0] * 8)
    for fee, slip in [(np.nan, 0), (0, np.inf), (-1, 0), (0, 1), ("bad", 0), (True, 0)]:
        with pytest.raises(ValueError, match="fractions"):
            re.episode_metrics(bank, np.array([1]), 2, fee, slip)
    for starts, horizon in [([1], 2), (np.array([[1]]), 2), (np.array([1.5]), 2),
                            (np.array([True]), 2), (np.array([0]), 2), (np.array([7]), 2),
                            (np.array([2**64 - 1], dtype=np.uint64), 2), (np.array([1]), 0),
                            (np.array([1]), 8), (np.array([1]), True), (np.array([1]), 2.5)]:
        with pytest.raises(ValueError, match="integer starts"):
            re.episode_metrics(bank, starts, horizon)
    for start, expert in [(1.5, 2), (True, 2), (1, -1), (1, 50), (1, 1.5), (1, False)]:
        with pytest.raises(ValueError, match="expert_id"):
            re.episode_nav(bank, start, 2, expert)
    with pytest.raises(ValueError, match="integer episode start"):
        re.episode_all_equity_points(bank, 1.5, 2)
    with pytest.raises(ValueError, match="integer starts"):
        re.episode_all_equity_points(bank, 0, 2)
    assert re.episode_metrics(bank, np.array([], dtype=int), 2).shape == (0, 50, 4)


def test_unrepresentable_physical_account_rejected():
    bank = bank_with_targets([1, 1, 1])
    enormous = bank.frame.with_columns([pl.lit(1e308).alias(c) for c in ("open", "high", "low", "close")])
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="episode NAV"):
            re.episode_nav(replace(bank, frame=enormous), 1, 2, 2, .5, .5)
