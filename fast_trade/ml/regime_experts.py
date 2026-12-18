"""Fixed, causal long/cash experts and physical spot episode accounting.

Formulas are predeclared in reports/regime_router_20261024/experts_api.txt.
No indicator fitting, global normalization, parameter search, or data repair.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit


LOOKBACKS = (5, 10, 20, 40, 80, 160)
STRATEGIES = ("ema_trend", "dual_momentum", "donchian_breakout", "rsi_reversion", "bollinger_reversion",
              "trend_pullback", "volatility_breakout", "volume_momentum")
NAMES = ("cash", "buy_hold", *(f"{f}_{p}" for f in STRATEGIES for p in LOOKBACKS))
FAMILIES = ("cash", "buy_hold", *(f for f in STRATEGIES for _ in LOOKBACKS))
METRIC_COLUMNS = ("log_return", "max_drawdown", "completed_trades", "exposure")
OHLCV = ("open", "high", "low", "close", "volume")
DAY_US = 86_400_000_000


@dataclass
class ExpertBank:
    frame: pl.DataFrame
    dates: np.ndarray
    names: tuple
    families: tuple
    targets: np.ndarray
    context: pl.DataFrame


def _frame(frame):
    if not isinstance(frame, pl.DataFrame) or not {"date", *OHLCV}.issubset(frame.columns):
        raise ValueError("Require a Polars daily OHLCV frame with date")
    dtype = frame.schema["date"]
    if not isinstance(dtype, pl.Datetime) or frame["date"].null_count() or any(
            not (frame.schema[c].is_integer() or frame.schema[c].is_float()) for c in OHLCV):
        raise ValueError("Require non-null datetimes and numeric OHLCV")
    expr = pl.col("date")
    if dtype.time_zone:
        expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    normalized = frame.select(expr.cast(pl.Datetime("us")), *[pl.col(c).cast(pl.Float64) for c in OHLCV])
    dates = normalized["date"].cast(pl.Int64).to_numpy()
    values = normalized.select(OHLCV).to_numpy()
    if (not len(frame) or (dates % DAY_US != 0).any() or (np.diff(dates) != DAY_US).any()
            or (frame["date"].dt.nanosecond().to_numpy() != 0).any()
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError("Require dense UTC midnight bars with finite positive OHLCV, including volume")
    if ((values[:, 1] < values[:, [0, 2, 3]].max(axis=1)).any()
            or (values[:, 2] > values[:, [0, 1, 3]].min(axis=1)).any()):
        raise ValueError("Invalid daily high/low range")
    return normalized


def _ema(period):
    return pl.col("close").ewm_mean(span=period, adjust=False, min_samples=period)


def _true_range():
    return pl.max_horizontal(pl.col("high") - pl.col("low"),
                             (pl.col("high") - pl.col("close").shift(1)).abs(),
                             (pl.col("low") - pl.col("close").shift(1)).abs())


@njit(cache=True)
def _state_targets(entries, exits):
    targets = np.zeros(entries.shape, dtype=np.uint8)
    for expert in range(len(entries)):
        state = 0
        for i in range(entries.shape[1]):
            if exits[expert, i]:
                state = 0
            elif entries[expert, i]:
                state = 1
            targets[expert, i] = state
    return targets


def _context(frame):
    c, v = pl.col("close"), pl.col("volume")
    r, lv = c.log().diff(), v.log1p()
    prior_volume = lv.shift(1)
    volume_scale = prior_volume.rolling_std(20, ddof=0)
    ranges = (pl.col("high") - pl.col("low")) / c
    expressions = [r.alias("log_return_1")]
    expressions += [(c.log() - c.shift(p).log()).alias(f"momentum_{p}") for p in (5, 20, 60, 120)]
    expressions += [r.rolling_std(p, ddof=1).alias(f"realized_vol_{p}") for p in (5, 20, 60)]
    for p in (20, 60):
        distance = c.diff().abs().rolling_sum(p)
        expressions.append(pl.when(distance == 0).then(0.).otherwise((c - c.shift(p)).abs() / distance)
                           .alias(f"efficiency_{p}"))
    expressions += [(c / c.rolling_max(p) - 1).alias(f"drawdown_{p}") for p in (20, 60, 120)]
    expressions += [pl.when(volume_scale == 0).then(0.).otherwise(
        (lv - prior_volume.rolling_mean(20)) / volume_scale).alias("volume_z20"),
        (v / v.shift(1).rolling_mean(20)).alias("volume_ratio20"), ranges.alias("range_pct"),
        ranges.rolling_mean(20).alias("range_mean20"),
        (pl.col("open").log() - c.shift(1).log()).alias("gap_log"),
        (c.log() - pl.col("open").log()).alias("intraday_log"),
        (_true_range().rolling_mean(20) / c).alias("atr_pct20"),
        r.rolling_skew(20, bias=True).alias("return_skew20"),
        pl.rolling_corr(r, r.shift(1), window_size=20).alias("autocorr20"),
        (c / _ema(20) - 1).alias("ema_distance20"),
        (r.clip(upper_bound=0).pow(2).rolling_mean(20).sqrt()).alias("downside_vol20"),
        (r > 0).cast(pl.Float64).rolling_mean(20).alias("positive_fraction20")]
    context = frame.select("date", *expressions)
    return context.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                                 for c in context.columns if c != "date"])


def build_experts(frame: pl.DataFrame) -> ExpertBank:
    """Build the fixed 50 close-time targets and 25 past-only context features."""
    frame = _frame(frame)
    c, v, delta = pl.col("close"), pl.col("volume"), pl.col("close").diff()
    close, volume = frame["close"].to_numpy(), frame["volume"].to_numpy()
    emas = {p: frame.select(_ema(p)).to_series().to_numpy() for p in sorted(set(LOOKBACKS + (320,)))}
    entries, exits = np.zeros((48, len(frame)), dtype=bool), np.zeros((48, len(frame)), dtype=bool)
    for j, p in enumerate(LOOKBACKS):
        gain = delta.clip(lower_bound=0).ewm_mean(alpha=1 / p, adjust=False, min_samples=p)
        loss = (-delta).clip(lower_bound=0).ewm_mean(alpha=1 / p, adjust=False, min_samples=p)
        rsi = pl.when((gain == 0) & (loss == 0)).then(50.).otherwise(100 - 100 / (1 + gain / loss))
        expressions = [c.log() - c.shift(p).log(), c.log() - c.shift(2 * p).log(),
                       pl.col("high").shift(1).rolling_max(p),
                       pl.col("low").shift(1).rolling_min(max(2, p // 2)), rsi,
                       c.rolling_mean(p), c.rolling_std(p, ddof=0), _true_range().rolling_mean(p),
                       v.shift(1).rolling_mean(p), pl.col("high").shift(1)]
        m, slow_m, upper, lower, rsi_values, mean, std, atr, mean_volume, prior_high = frame.select(
            [e.alias(str(k)) for k, e in enumerate(expressions)]).to_numpy().T
        fast, slow = emas[p], emas[2 * p]
        conditions = [
            (close > fast, close <= fast),
            ((m > 0) & (slow_m > 0), (m <= 0) | (slow_m <= 0)),
            (close > upper, close < lower),
            (rsi_values < 30, rsi_values > 55),
            (close < mean - 1.5 * std, close >= mean),
            ((close > slow) & (close < fast), (close >= fast) | (close <= slow)),
            ((close > prior_high + atr) & (close > fast), close < fast),
            ((m > 0) & (volume > mean_volume), (m <= 0) | (volume < .8 * mean_volume)),
        ]
        for family, (enter, leave) in enumerate(conditions):
            entries[family * len(LOOKBACKS) + j], exits[family * len(LOOKBACKS) + j] = enter, leave
    targets = np.zeros((50, len(frame)), dtype=np.uint8)
    targets[1], targets[2:] = 1, _state_targets(entries, exits)
    return ExpertBank(frame, frame["date"].to_numpy().astype("datetime64[us]"), NAMES, FAMILIES, targets, _context(frame))


def _request(bank, starts, horizon, fee, slip):
    if not isinstance(bank, ExpertBank):
        raise ValueError("Require an ExpertBank")
    frame = _frame(bank.frame)
    n = len(frame)
    if (not isinstance(bank.dates, np.ndarray) or bank.dates.shape != (n,)
            or bank.dates.dtype != np.dtype("datetime64[us]")
            or not np.array_equal(bank.dates, frame["date"].to_numpy())
            or not isinstance(bank.names, tuple) or len(bank.names) != 50 or len(set(bank.names)) != 50
            or not isinstance(bank.families, tuple) or len(bank.families) != 50
            or not isinstance(bank.targets, np.ndarray) or bank.targets.shape != (50, n)
            or bank.targets.dtype.kind not in "biu" or not np.isin(bank.targets, [0, 1]).all()
            or not isinstance(bank.context, pl.DataFrame) or "date" not in bank.context.columns
            or not bank.context["date"].equals(frame["date"])):
        raise ValueError("Invalid bank dates, metadata, target shape/values, or context alignment")
    if any(not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, bool)
           or not np.isfinite(x) or not 0 <= x < 1 for x in (fee, slip)):
        raise ValueError("Fee and slippage must be finite fractions in [0,1)")
    if (not isinstance(starts, np.ndarray) or starts.ndim != 1 or starts.dtype.kind not in "iu"
            or not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool)
            or not 1 <= horizon < n or (starts < 1).any() or (starts > n - horizon).any()):
        raise ValueError("Require integer starts>=1 and positive horizon entirely within the bank")
    return frame["open"].to_numpy(), frame["close"].to_numpy(), starts.astype(np.int64)


@njit(cache=True)
def _mark(equity, peak, drawdown):
    if not np.isfinite(equity) or equity <= 0:
        raise ValueError("Nonpositive or nonfinite episode NAV")
    peak = max(peak, equity)
    return peak, max(drawdown, 1 - equity / peak)


@njit(cache=True)
def _episode(opens, closes, targets, start, horizon, expert_id, fee, slip, nav, points):
    cash, quantity, peak, drawdown, trades, exposed = 1., 0., 1., 0., 0, 0
    for offset in range(horizon):
        i = start + offset
        before = cash + quantity * opens[i]
        peak, drawdown = _mark(before, peak, drawdown)
        target = targets[expert_id, i - 1]
        if target == 1 and quantity == 0:
            quantity = cash / (opens[i] * (1 + slip) * (1 + fee))
            cash = 0.
        elif target == 0 and quantity > 0:
            cash = quantity * (opens[i] * (1 - slip)) * (1 - fee)
            quantity = 0.
            trades += 1
        after = cash + quantity * opens[i]
        peak, drawdown = _mark(after, peak, drawdown)
        close_before = cash + quantity * closes[i]
        peak, drawdown = _mark(close_before, peak, drawdown)
        exposed += quantity > 0
        if offset == horizon - 1 and quantity > 0:
            cash = quantity * (closes[i] * (1 - slip)) * (1 - fee)
            quantity = 0.
            trades += 1
        close_after = cash + quantity * closes[i]
        peak, drawdown = _mark(close_after, peak, drawdown)
        if len(nav):
            nav[offset] = close_after
        if len(points):
            points[offset * 4:offset * 4 + 4] = (before, after, close_before, close_after)
    return np.log(cash), drawdown, float(trades), exposed / horizon


@njit(cache=True)
def _batch_kernel(opens, closes, targets, starts, horizon, fee, slip):
    stats = np.empty((len(starts), len(targets), 4))
    empty = np.empty(0)
    for j in range(len(starts)):
        for expert in range(len(targets)):
            stats[j, expert] = _episode(opens, closes, targets, starts[j], horizon, expert, fee, slip, empty, empty)
    return stats


@njit(cache=True)
def _all_points_kernel(opens, closes, targets, start, horizon, fee, slip):
    points, empty = np.empty((len(targets), 4 * horizon)), np.empty(0)
    for expert in range(len(targets)):
        _episode(opens, closes, targets, start, horizon, expert, fee, slip, empty, points[expert])
    return points


def episode_metrics(bank: ExpertBank, starts: np.ndarray, horizon: int, fee: float = .006,
                    slip: float = .0002) -> np.ndarray:
    """[episode,50,4]: log return, max DD fraction, round trips, exposure fraction."""
    opens, closes, starts = _request(bank, starts, horizon, fee, slip)
    return _batch_kernel(opens, closes, bank.targets, starts, int(horizon), float(fee), float(slip))


def _path(bank, start, horizon, expert_id, fee, slip, events):
    if (not isinstance(start, (int, np.integer)) or isinstance(start, bool)
            or not isinstance(expert_id, (int, np.integer)) or isinstance(expert_id, bool) or not 0 <= expert_id < 50):
        raise ValueError("Require integer start and expert_id in 0..49")
    opens, closes, starts = _request(bank, np.array([start]), horizon, fee, slip)
    nav, points = np.empty(0 if events else horizon), np.empty(4 * horizon if events else 0)
    _episode(opens, closes, bank.targets, starts[0], int(horizon), int(expert_id), float(fee), float(slip), nav, points)
    return points if events else nav


def episode_nav(bank: ExpertBank, start: int, horizon: int, expert_id: int, fee: float = .006,
                slip: float = .0002) -> np.ndarray:
    """Daily close NAV, with last-day liquidation costs included in final element."""
    return _path(bank, start, horizon, expert_id, fee, slip, False)


def episode_equity_points(bank: ExpertBank, start: int, horizon: int, expert_id: int, fee: float = .006,
                          slip: float = .0002) -> np.ndarray:
    """Uniform 4/day: open before/after fills, close before/after terminal exit."""
    return _path(bank, start, horizon, expert_id, fee, slip, True)


def episode_all_equity_points(bank: ExpertBank, start: int, horizon: int, fee: float = .006,
                              slip: float = .0002) -> np.ndarray:
    """[50,4*horizon] synchronized paths; validate the bank once before native loop."""
    if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
        raise ValueError("Require an integer episode start")
    opens, closes, starts = _request(bank, np.array([start]), horizon, fee, slip)
    return _all_points_kernel(opens, closes, bank.targets, starts[0], int(horizon), float(fee), float(slip))
