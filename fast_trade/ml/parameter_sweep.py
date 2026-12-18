"""Causal, unit-capital batch screening; separate from the production backtester.

Windows are [start, stop), aligned and contained in retained complete bars.
Signals at close fill at the next observed opening minute (volume > 0).
Risk exits use closes, never intrabar extrema.
Funding precedes boundary fills, including terminal close liquidation. A window
must end on an observed closing minute. Missing funding is explicitly unavailable.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import polars as pl
from numba import njit


FAMILIES = ("ema_cross", "rsi_reversion", "bollinger_reversion", "donchian_breakout", "momentum")
PERIODS = np.array([3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256])
PARAMETERS = ("lookback", "slow", "entry_threshold", "exit_threshold", "direction",
              "stop_loss", "take_profit", "max_holding", "cooldown")
INTEGER_PARAMETERS = ("lookback", "slow", "direction", "max_holding", "cooldown")
OHLCV = ("open", "high", "low", "close", "volume")
MINUTE = 60_000_000


@dataclass
class Market:
    frame: pl.DataFrame
    dates: np.ndarray
    indicators: np.ndarray
    funding: np.ndarray  # oracle * rate, including the terminal boundary
    terminal_funding: np.ndarray  # proxy uses prior close at EVERY potential window end
    minutes: int
    funding_status: str
    funding_caveat: str


def generate_configs(family: str, count: int = 5000, seed: int = 20261024) -> pl.DataFrame:
    """Sample unique tuples without constructing a combinatorial grid."""
    if family not in FAMILIES or not isinstance(count, int) or not 0 <= count <= 100_000:
        raise ValueError("Unknown family or count outside 0..100000")
    rng = np.random.default_rng(seed)
    rows, seen = [], set()
    while len(rows) < count:
        p = int(rng.choice(PERIODS[:-1] if family == "ema_cross" else PERIODS))
        q = int(rng.choice(PERIODS[PERIODS > p])) if family == "ema_cross" else 0
        if family == "rsi_reversion":
            a, b = float(rng.choice([10, 15, 20, 25, 30, 35, 40])), float(rng.choice([45, 50, 55, 60]))
        elif family == "bollinger_reversion":
            a, b = float(rng.choice([1, 1.5, 2, 2.5, 3])), float(rng.choice([0, .25, .5]))
        else:
            a = float(rng.choice([0, .001, .0025, .005, .01, .02, .04]))
            b = float(rng.choice([0, .25, .5])) * (1 if family == "donchian_breakout" else a)
        row = (p, q, a, b, int(rng.choice([-1, 0, 1])), float(rng.choice([0, .005, .01, .02, .04, .08, .15])),
               float(rng.choice([0, .01, .02, .04, .08, .16, .3])), int(rng.choice([3, 6, 12, 24, 48, 96, 192, 256])),
               int(rng.choice([0, 1, 2, 4, 8, 16])))
        if row not in seen:
            seen.add(row)
            rows.append((f"{family}_{seed}_{len(rows):05d}", *row))
    schema = {"config_id": pl.String, **{k: pl.Int64 if k in INTEGER_PARAMETERS else pl.Float64 for k in PARAMETERS}}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    dtype = frame.schema.get("date")
    if not isinstance(dtype, pl.Datetime) or frame["date"].null_count():
        raise ValueError("date must contain non-null UTC datetime timestamps")
    expr = pl.col("date")
    if dtype.time_zone:
        expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    # Validate before casting so sub-microsecond jitter cannot disappear.
    if (frame.select(expr.dt.nanosecond())["date"].to_numpy() % 1_000_000_000 != 0).any():
        raise ValueError("date must be aligned to whole seconds")
    return frame.with_columns(expr.cast(pl.Datetime("us")))


def build_market(frame: pl.DataFrame, minutes: int = 5, funding: pl.DataFrame | None = None) -> Market:
    """Aggregate dense minute OHLCV; cache fixed-grid indicators once per market.

    Discard incomplete edge bins. Never fill internal gaps. Zero-volume padded
    minutes supplied and documented by the caller are allowed, but cannot fill.
    frame.open_fillable / close_fillable reflect first / last minute observation.
    """
    if not isinstance(minutes, int) or minutes < 1 or 60 % minutes:
        raise ValueError("minutes must be a positive divisor of 60")
    frame = _utc(frame).select("date", *[pl.col(c).cast(pl.Float64) for c in OHLCV])
    times = frame["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
    values = frame.select(OHLCV).to_numpy()
    if (not len(times) or (times % MINUTE != 0).any() or (np.diff(times) != MINUTE).any()
            or not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any()):
        raise ValueError("Require ordered, contiguous minute candles with finite positive prices and nonnegative volume")
    if ((values[:, 1] < values[:, [0, 2, 3]].max(axis=1)).any()
            or (values[:, 2] > values[:, [0, 1, 3]].min(axis=1)).any()):
        raise ValueError("Invalid OHLC range")
    bars = frame.group_by_dynamic("date", every=f"{minutes}m").agg(
        pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
        pl.col("close").last(), pl.col("volume").sum(), pl.len().alias("_count"),
        (pl.col("volume").first() > 0).alias("open_fillable"),
        (pl.col("volume").last() > 0).alias("close_fillable"),
    ).filter(pl.col("_count") == minutes).drop("_count")
    if bars.is_empty():
        raise ValueError("No complete target bars")
    dates = bars["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
    close, delta = pl.col("close"), pl.col("close").diff()
    indicators = np.empty((7, len(PERIODS), len(bars)), dtype=np.float64)
    for j, period in enumerate(PERIODS):
        p = int(period)
        gain = delta.clip(lower_bound=0).ewm_mean(alpha=1 / p, adjust=False, min_samples=p)
        loss = (-delta).clip(lower_bound=0).ewm_mean(alpha=1 / p, adjust=False, min_samples=p)
        rsi = pl.when((gain == 0) & (loss == 0)).then(50).otherwise(100 - 100 / (1 + gain / loss))
        expressions = [close.ewm_mean(span=p, adjust=False, min_samples=p), rsi,
                       close.rolling_mean(p), close.rolling_std(p, ddof=0),
                       pl.col("high").shift(1).rolling_max(p), pl.col("low").shift(1).rolling_min(p),
                       close / close.shift(p) - 1]
        indicators[:, j, :] = bars.select([e.alias(str(i)) for i, e in enumerate(expressions)]).to_numpy().T
    amounts, status, caveat = np.zeros(len(bars) + 1), "unavailable", "Funding unavailable; not verified zero."
    terminal_amounts = np.zeros(len(bars) + 1)
    if funding is not None:
        funding = _utc(funding)
        ftimes = funding["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
        rates = funding["rate"].cast(pl.Float64).to_numpy()
        if (not np.isfinite(rates).all() or (ftimes % (60 * MINUTE) != 0).any()
                or (np.diff(ftimes) <= 0).any()):
            raise ValueError("Funding requires finite rates and ordered unique nominal hourly timestamps")
        events = np.arange(-(-dates[0] // (60 * MINUTE)) * (60 * MINUTE),
                           dates[-1] + minutes * MINUTE + 1, 60 * MINUTE)
        loc = np.searchsorted(ftimes, events)
        if (loc >= len(ftimes)).any() or not np.array_equal(ftimes[loc], events):
            raise ValueError("Missing hourly funding coverage (including terminal boundary)")
        boundaries = ((events - dates[0]) // (minutes * MINUTE)).astype(np.int64)
        status, caveat = "oracle", ""
        if "oracle_price" in funding.columns:
            oracle = funding["oracle_price"].cast(pl.Float64).to_numpy()
            if not np.isfinite(oracle).all() or (oracle <= 0).any():
                raise ValueError("Funding oracle_price must be finite and positive")
            oracle = oracle[loc]
        else:
            oracle = np.append(bars["open"].to_numpy(), bars["close"][-1])[boundaries]
            status, caveat = "open_proxy", "Funding uses boundary open; terminal boundary uses last close."
        if "actual_date" in funding.columns:
            caveat += " Funding uses nominal hours; caller validates actual_date jitter <=1 second."
        amounts[boundaries] = rates[loc] * oracle
        terminal_oracle = np.append(bars["open"][0], bars["close"].to_numpy())[boundaries]
        terminal_amounts[boundaries] = rates[loc] * terminal_oracle if status == "open_proxy" else amounts[boundaries]
    return Market(bars, dates, indicators, amounts, terminal_amounts, minutes, status, caveat)


@njit(cache=True)
def _kernel(opens, closes, open_fillable, indicators, funding, terminal_funding, family, configs, begin, end, fee, slip,
            reserve_entry_fee=False):
    stats = np.zeros((len(configs), 7))
    for k in range(len(configs)):
        p, q = int(configs[k, 0]), int(configs[k, 1])
        threshold, exit_threshold, direction, stop, take, max_hold, cooldown = configs[k, 2:]
        cash, quantity, entry, peak, drawdown, funding_pnl = 1., 0., 0., 1., 0., 0.
        pending, held, trades, exposed, eligible, bankrupt = 0, 0, 0, 0, begin, False
        for i in range(begin, end):
            payment = -quantity * funding[i]
            cash += payment
            funding_pnl += payment
            equity = cash + quantity * (opens[i] - entry)
            if equity <= 0:
                cash, quantity, bankrupt = equity, 0., True
                drawdown = max(drawdown, 1 - equity / peak)
                break
            if pending != 0 and open_fillable[i]:
                if quantity != 0:
                    price = opens[i] * (1 - np.sign(quantity) * slip)
                    cash += quantity * (price - entry) - abs(quantity) * price * fee
                    quantity, pending, trades, eligible = 0., 0, trades + 1, i + int(cooldown)
                else:
                    entry = opens[i] * (1 + pending * slip)
                    quantity = pending * cash / (entry * (1 + fee)) if reserve_entry_fee else pending * cash / entry
                    cash -= abs(quantity) * entry * fee
                    pending, held = 0, 0
            equity = cash + quantity * (opens[i] - entry)
            if equity <= 0:
                cash, quantity, bankrupt = equity, 0., True
                drawdown = max(drawdown, 1 - equity / peak)
                break
            if quantity != 0:
                held += 1
                exposed += 1
            equity = cash + quantity * (closes[i] - entry)
            peak = max(peak, equity)
            drawdown = max(drawdown, 1 - equity / peak)
            if equity <= 0:
                cash, quantity, bankrupt = equity, 0., True
                break
            if pending != 0:
                continue
            if family == 0:
                value = indicators[0, p, i] / indicators[0, q, i] - 1
                long, short = value > threshold, value < -threshold
                exit_long, exit_short = value <= exit_threshold, value >= -exit_threshold
            elif family == 1:
                value = indicators[1, p, i]
                long, short = value < threshold, value > 100 - threshold
                exit_long, exit_short = value >= exit_threshold, value <= 100 - exit_threshold
            elif family == 2:
                deviation = indicators[3, p, i]
                value = (closes[i] - indicators[2, p, i]) / deviation if deviation > 0 else np.nan
                long, short = value < -threshold, value > threshold
                exit_long, exit_short = value >= -exit_threshold, value <= exit_threshold
            elif family == 3:
                upper, lower = indicators[4, p, i], indicators[5, p, i]
                long, short = closes[i] > upper * (1 + threshold), closes[i] < lower * (1 - threshold)
                exit_long = closes[i] <= lower + (upper - lower) * exit_threshold
                exit_short = closes[i] >= upper - (upper - lower) * exit_threshold
            else:
                value = indicators[6, p, i]
                long, short = value > threshold, value < -threshold
                exit_long, exit_short = value <= exit_threshold, value >= -exit_threshold
            if quantity != 0:
                move = np.sign(quantity) * (closes[i] / entry - 1)
                if ((stop > 0 and move <= -stop) or (take > 0 and move >= take) or held >= max_hold
                        or (quantity > 0 and exit_long) or (quantity < 0 and exit_short)):
                    pending = 2
            elif i >= eligible:
                if long and direction != -1:
                    pending = 1
                elif short and direction != 1:
                    pending = -1
        if quantity != 0 and not bankrupt:
            payment = -quantity * terminal_funding
            cash += payment
            funding_pnl += payment
            equity = cash + quantity * (closes[end - 1] - entry)
            if equity <= 0:
                cash, bankrupt = equity, True
            else:
                price = closes[end - 1] * (1 - np.sign(quantity) * slip)
                cash += quantity * (price - entry) - abs(quantity) * price * fee
                trades += 1
                bankrupt = cash <= 0
            drawdown = max(drawdown, 1 - cash / peak)
        stats[k] = ((cash - 1) * 100, drawdown * 100, float(trades), exposed / (end - begin) * 100,
                    cash, funding_pnl, 1. if bankrupt else 0.)
    return stats


def _bound(value, default: int, step: int) -> int:
    if value is None:
        return default
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime):
        raise ValueError("Bounds must be UTC datetimes or ISO datetime strings")
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    result = int((value - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() * 1_000_000)
    if result % step:
        raise ValueError("Window bounds must align to target bar boundaries")
    return result


def evaluate(market, family: str, configs: pl.DataFrame, start=None, stop=None,
             fee_rate: float = 0.00045, slippage_rate: float = 0.0001) -> pl.DataFrame:
    """Return compact stats and original config columns; initial equity is 1.0.

    Entry notional equals pre-entry capital, with fees paid from collateral.
    Bankruptcy preserves nonpositive equity and stops without further fills.
    """
    if family not in FAMILIES or not np.isfinite([fee_rate, slippage_rate]).all():
        raise ValueError("Unknown family or nonfinite costs")
    if not 0 <= fee_rate < 1 or not 0 <= slippage_rate < 1:
        raise ValueError("Costs must be fractions in [0, 1)")
    step = market.minutes * MINUTE
    first, last = int(market.dates[0]), int(market.dates[-1]) + step
    bounds = [_bound(start, first, step), _bound(stop, last, step)]
    if any(bound < first or bound > last for bound in bounds):
        raise ValueError("Window bounds outside retained complete market extent")
    begin, end = np.searchsorted(market.dates, bounds)
    if end <= begin or begin == len(market.dates):
        raise ValueError("Empty evaluation window")
    if not market.frame["close_fillable"][int(end) - 1]:
        raise ValueError("Unfillable terminal bar: move stop to the last observed closing minute")
    # Inspect original columns BEFORE their mixed-type NumPy conversion can round
    # large integers. Keep integers exact in float64 and i + cooldown in int64.
    integer_limit = min(2**53 - 1, np.iinfo(np.int64).max - len(market.dates))
    for name in INTEGER_PARAMETERS:
        column = configs[name]
        if (not (column.dtype.is_integer() or column.dtype.is_float()) or column.null_count()
                or (len(column) and (column.min() < -1 or column.max() > integer_limit))):
            raise ValueError("Invalid integer parameter dtype or unsafe integer range")
    parameters = configs.select(PARAMETERS).to_numpy().astype(np.float64)
    if ("config_id" not in configs.columns or configs["config_id"].null_count()
            or configs["config_id"].n_unique() != len(configs) or not np.isfinite(parameters).all()):
        raise ValueError("Require unique non-null config_id and finite parameters")
    integer_cols = parameters[:, [0, 1, 4, 7, 8]]
    if (not np.equal(integer_cols, np.floor(integer_cols)).all()
            or not np.isin(parameters[:, 0], PERIODS).all() or not np.isin(parameters[:, 4], [-1, 0, 1]).all()
            or (parameters[:, [2, 3, 5, 6, 8]] < 0).any() or (parameters[:, 7] < 1).any()):
        raise ValueError("Invalid lookback, direction, risk, holding, cooldown, or threshold")
    if family == "ema_cross" and (not np.isin(parameters[:, 1], PERIODS).all()
                                  or (parameters[:, 1] <= parameters[:, 0]).any()):
        raise ValueError("EMA slow must be a cached period greater than lookback")
    parameters[:, 0] = np.searchsorted(PERIODS, parameters[:, 0])
    parameters[:, 1] = np.searchsorted(PERIODS, parameters[:, 1]) if family == "ema_cross" else 0
    stats = _kernel(market.frame["open"].to_numpy(), market.frame["close"].to_numpy(),
                    market.frame["open_fillable"].to_numpy(), market.indicators, market.funding,
                    market.terminal_funding[int(end)],
                    FAMILIES.index(family), parameters, int(begin), int(end), fee_rate, slippage_rate)
    names = ("return_pct", "max_drawdown_pct", "completed_trades", "exposure_pct",
             "final_equity", "funding_pnl", "bankrupt")
    dtypes = {"completed_trades": pl.Int64, "bankrupt": pl.Boolean}
    return configs.hstack([pl.Series(name, stats[:, i]).cast(dtypes.get(name, pl.Float64))
                           for i, name in enumerate(names)])
