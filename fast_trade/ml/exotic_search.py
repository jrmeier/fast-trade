"""Fixed-registry daily spot grammar research, using the reviewed batch ledger.

No full-sample feature selection or fitted thresholds: registry, periods, levels,
and sampling weights are fixed independently of validation/final observations.
Weekly observations become available at complete Sunday closes; undefined values
are preserved rather than filled from another week. Input dates must be dense.
"""

import json
from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit

from fast_trade.finta import TA
from fast_trade.ml.parameter_sweep import MINUTE, OHLCV, _bound, _kernel, _utc


DAY = 1440 * MINUTE
THRESHOLDS = np.array([-2., -1., -.5, 0., .5, 1., 2.])
CATEGORIES = ("trend", "momentum", "volatility", "volume")
REGISTRY = {
    "trend": ("SMA", "SMM", "EMA", "DEMA", "TEMA", "TRIMA", "VAMA", "ZLEMA", "WMA", "HMA", "EVWMA",
              "LINEAR_REGRESSION"),
    "momentum": ("TRIX", "MOM", "ROC", "RSI", "IFT_RSI", "MACD", "PPO", "TSI", "CMO", "PZO", "PERCENT_B",
                 "STOCH", "STOCHD", "WILLIAMS", "CCI", "DMI"),
    "volatility": ("ER", "TR", "ATR", "BBWIDTH", "ADX", "MI", "MSD"),
    "volume": ("MFI", "OBV", "WOBV", "VZO", "EFI", "EMV", "ADL", "CHAIKIN"),
}
WEEKLY = ("SMA", "EMA", "WMA", "MOM", "ROC", "RSI", "STOCH", "CCI", "ATR", "BBWIDTH", "ADX", "MFI", "VZO", "EFI")
NO_PERIOD = ("TR", "OBV", "WOBV", "ADL", "CHAIKIN")
COMPONENTS = {"MACD": "MACD", "PPO": "PPO", "TSI": "TSI", "DMI": "DI_PLUS"}
TERM_PREFIXES = tuple(f"e{i}" for i in range(4)) + ("x0", "x1")
RULE_SCHEMA = {f"{p}_{field}": pl.Int32 if field == "feature" else pl.Int8
               for p in (*TERM_PREFIXES, "gate") for field in ("feature", "op", "level")}
RULE_SCHEMA.update(entry_votes=pl.Int8, exit_votes=pl.Int8, stop_loss=pl.Float64, take_profit=pl.Float64,
                   max_holding=pl.Int32, cooldown=pl.Int32)


@dataclass
class FeatureBank:
    frame: pl.DataFrame
    dates: np.ndarray
    features: np.ndarray  # [feature_id, daily bar]; feature is known at that day's CLOSE
    metadata: pl.DataFrame


def _arguments(name, period):
    if name in NO_PERIOD:
        return {}
    if name in ("MACD", "PPO"):
        return {"period_fast": max(3, period // 2), "period_slow": period, "signal": max(3, period // 3)}
    if name == "IFT_RSI":
        return {"rsi_period": period, "wma_period": 3}
    if name == "STOCHD":
        return {"period": 3, "stoch_period": period}
    if name == "TSI":
        return {"long": period, "short": max(3, period // 2), "signal": max(3, period // 2)}
    return {"period": period}


def _normalize(values, window):
    """Past-only location/scale; full finite window, no fitted/global statistics."""
    series = pl.Series(np.where(np.isfinite(values), values, np.nan)).fill_nan(None)
    past = series.shift(1)
    mean, scale = past.rolling_mean(window), past.rolling_std(window, ddof=0)
    out = ((series - mean) / scale).to_numpy()
    out[~np.isfinite(out) | ~(scale.to_numpy() > 1e-12)] = np.nan
    return np.clip(out, -8, 8)


def build_feature_bank(frame: pl.DataFrame) -> FeatureBank:
    """Compute a fixed catalog of 43 real TA identities, 95 daily-aligned series.

    No centered fractals, Ichimoku future shifts, VORTEX interpolation, or
    truncated QSTICK are admitted. Availability metadata does not select features.
    """
    frame = _utc(frame).select("date", *[pl.col(c).cast(pl.Float64) for c in OHLCV])
    dates = frame["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
    values = frame.select(OHLCV).to_numpy()
    if (not len(frame) or (dates % DAY != 0).any() or (np.diff(dates) != DAY).any()
            or not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any()):
        raise ValueError("Require dense, ordered UTC daily OHLCV with finite positive prices and nonnegative volume")
    if ((values[:, 1] < values[:, [0, 2, 3]].max(axis=1)).any()
            or (values[:, 2] > values[:, [0, 1, 3]].min(axis=1)).any()):
        raise ValueError("Invalid daily OHLC range")
    frame = frame.with_columns((pl.col("volume") > 0).alias("open_fillable"),
                               (pl.col("volume") > 0).alias("close_fillable"))
    weeks = frame.group_by_dynamic("date", every="1w", start_by="monday").agg(
        pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
        pl.col("volume").sum(), pl.len().alias("_count"),
    ).filter(pl.col("_count") == 7).drop("_count").with_columns(pl.col("date") + pl.duration(days=6))
    week_dates = weeks["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
    previous_week = np.searchsorted(week_dates, dates, side="right") - 1
    features, metadata = [], []
    for frequency, source, window in (("1d", frame, 63), ("1w", weeks, 26)):
        for category, names in REGISTRY.items():
            for name in names:
                if frequency == "1w" and name not in WEEKLY:
                    continue
                periods = [8] if frequency == "1w" else [None] if name in NO_PERIOD else [14, 42]
                for period in periods:
                    args = _arguments(name, period)
                    component = COMPONENTS.get(name, "value")
                    normalized = np.full(len(source), np.nan)
                    if len(source):
                        raw = getattr(TA, name)(source.select("date", *OHLCV), **args)
                        raw = raw[component] if isinstance(raw, pl.DataFrame) else raw
                        if len(raw) != len(source):
                            raise ValueError(f"TA.{name} returned a truncated series")
                        raw = raw.cast(pl.Float64).to_numpy()
                        if category == "trend":
                            with np.errstate(divide="ignore", invalid="ignore"):
                                raw = source["close"].to_numpy() / raw - 1
                        normalized = _normalize(raw, window)
                    if frequency == "1w":
                        aligned = np.full(len(frame), np.nan)
                        valid = previous_week >= 0
                        aligned[valid] = normalized[previous_week[valid]]
                    else:
                        aligned = normalized
                    identity = json.dumps(args, sort_keys=True, separators=(",", ":"))
                    finite = np.flatnonzero(np.isfinite(aligned))
                    metadata.append({"feature_id": len(features), "name": f"{frequency}:{name}:{identity}:{component}",
                                     "transformer": name, "args": identity, "frequency": frequency, "category": category,
                                     "component": component,
                                     "normalization": ("close/TA-1; " if category == "trend" else "")
                                     + f"past_z(window={window},ddof=0,min_history={window},eps=1e-12); clip[-8,8]",
                                     "valid_from": frame["date"][int(finite[0])] if len(finite) else None,
                                     "valid_count": len(finite)})
                    features.append(aligned)
    meta = pl.DataFrame(metadata).with_columns(
        pl.col("feature_id").cast(pl.Int32), pl.col("valid_from").cast(pl.Datetime("us")))
    return FeatureBank(frame, dates, np.ascontiguousarray(features, dtype=np.float64), meta)


def _categories(bank):
    if (bank.features.ndim != 2 or bank.features.shape != (len(bank.metadata), len(bank.frame))
            or bank.metadata["feature_id"].to_list() != list(range(len(bank.metadata)))):
        raise ValueError("Invalid feature-bank shape or catalog indices")
    try:
        return np.array([CATEGORIES.index(c) for c in bank.metadata["category"]], dtype=np.int8)
    except ValueError as error:
        raise ValueError("Unknown feature economic category") from error


def _sample_rules(bank, size, rng, categories):
    groups = [np.flatnonzero(categories == c) for c in range(len(CATEGORIES))]
    groups = [group for group in groups if len(group)]
    if len(groups) < 2:
        raise ValueError("Rules need features from at least two categories")
    columns = {}
    for prefix, width in (("e", 4), ("x", 2)):
        count = rng.integers(2, min(4, len(groups)) + 1, size) if prefix == "e" else np.full(size, 2)
        order = rng.random((size, len(groups))).argsort(axis=1)
        features = np.full((size, width), -1, dtype=np.int32)
        for slot in range(min(width, len(groups))):
            for c, group in enumerate(groups):
                mask = (order[:, slot] == c) & (count > slot)
                features[mask, slot] = group[rng.integers(0, len(group), int(mask.sum()))]
        ops = rng.integers(0, 6, (size, width), dtype=np.int8)
        levels = rng.integers(0, len(THRESHOLDS), (size, width), dtype=np.int8)
        ops[features < 0], levels[features < 0] = 0, 0
        canonical = np.where(features < 0, len(bank.metadata), features).argsort(axis=1)
        features, ops, levels = [np.take_along_axis(a, canonical, axis=1) for a in (features, ops, levels)]
        for slot in range(width):
            for field, array in (("feature", features), ("op", ops), ("level", levels)):
                columns[f"{prefix}{slot}_{field}"] = array[:, slot]
        columns["entry_votes" if prefix == "e" else "exit_votes"] = rng.integers(1, count + 1).astype(np.int8)
    gates = np.flatnonzero(np.isin(categories, [0, 2]))
    columns["gate_feature"] = rng.choice(gates, size=size).astype(np.int32) if len(gates) else np.full(size, -1)
    columns["gate_feature"][rng.random(size) < .5] = -1
    columns["gate_op"] = rng.integers(0, 2, size, dtype=np.int8)
    columns["gate_level"] = rng.integers(0, len(THRESHOLDS), size, dtype=np.int8)
    disabled = columns["gate_feature"] < 0
    columns["gate_op"][disabled], columns["gate_level"][disabled] = 0, 0
    columns["stop_loss"] = rng.choice([0., .03, .05, .08, .12, .2, .3], size)
    columns["take_profit"] = rng.choice([0., .05, .1, .2, .4, .8, 1.6], size)
    columns["max_holding"] = rng.choice([7, 14, 28, 56, 112, 224, 365, 730], size).astype(np.int32)
    columns["cooldown"] = rng.choice([0, 1, 3, 7, 14, 30], size).astype(np.int32)
    return pl.DataFrame(columns, schema=RULE_SCHEMA)


def generate_rules(bank: FeatureBank, count: int = 1000000, seed: int = 20261024) -> pl.DataFrame:
    """Vectorized/chunked unique sampling; catalog weights never use price data."""
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    categories, rng = _categories(bank), np.random.default_rng(seed)
    if count == 0:
        return pl.DataFrame(schema={"rule_id": pl.UInt64, **RULE_SCHEMA})
    parts = [_sample_rules(bank, min(65536, count - offset), rng, categories) for offset in range(0, count, 65536)]
    rules = pl.concat(parts).unique(maintain_order=True)
    while len(rules) < count:
        extra = _sample_rules(bank, count - len(rules), rng, categories)
        rules = pl.concat([rules, extra]).unique(maintain_order=True)
    return rules.with_columns(pl.int_range(0, pl.len(), dtype=pl.UInt64).alias("rule_id")).select("rule_id", *RULE_SCHEMA)


def _parse_rules(bank, rules, categories):
    """Reject malformed grammar before bypassing the public ledger evaluator."""
    limit = min(2**53 - 1, np.iinfo(np.int64).max - len(bank.frame))
    for name, dtype in RULE_SCHEMA.items():
        column = rules[name]
        if column.null_count() or not (column.dtype.is_integer() or column.dtype.is_float()):
            raise ValueError(f"Non-numeric or missing rule parameter: {name}")
        if dtype != pl.Float64 and (
                not column.dtype.is_integer() or (len(column) and (column.min() < -1 or column.max() > limit))):
            raise ValueError(f"Invalid integer rule parameter: {name}")
    terms = rules.select([f"{p}_{f}" for p in (*TERM_PREFIXES, "gate")
                          for f in ("feature", "op", "level")]).to_numpy().astype(np.int64).reshape(-1, 7, 3)
    features, ops, levels = terms[:, :, 0], terms[:, :, 1], terms[:, :, 2]
    if ((features < -1).any() or (features >= len(bank.metadata)).any() or (ops < 0).any() or (ops > 5).any()
            or (levels < 0).any() or (levels >= len(THRESHOLDS)).any()):
        raise ValueError("Feature index, predicate, or threshold level outside catalog")
    disabled = features == -1
    if (ops[disabled] != 0).any() or (levels[disabled] != 0).any():
        raise ValueError("Unused terms must be canonical (-1,0,0)")
    for start, stop, minimum in ((0, 4, 2), (4, 6, 2)):
        ids = features[:, start:stop]
        ordered = np.where(ids < 0, len(bank.metadata), ids)
        if ((ids >= 0).sum(axis=1) < minimum).any() or (np.diff(ordered, axis=1) < 0).any():
            raise ValueError("Entry/exit terms must be active and canonically ordered")
        cats = np.where(ids < 0, -1, categories[np.maximum(ids, 0)])
        for a in range(stop - start):
            for b in range(a):
                if ((cats[:, a] >= 0) & (cats[:, a] == cats[:, b])).any():
                    raise ValueError("Entry/exit terms require distinct economic categories")
    gate = features[:, 6]
    if (ops[:, 6] > 1).any() or not np.isin(categories[np.maximum(gate, 0)][gate >= 0], [0, 2]).all():
        raise ValueError("Regime gates require trend/volatility and above/below predicates")
    votes = rules.select("entry_votes", "exit_votes").to_numpy().astype(np.int64)
    if ((votes < 1).any() or (votes[:, 0] > (features[:, :4] >= 0).sum(axis=1)).any() or (votes[:, 1] > 2).any()):
        raise ValueError("Invalid vote count")
    risk = rules.select("stop_loss", "take_profit", "max_holding", "cooldown").to_numpy().astype(np.float64)
    if not np.isfinite(risk).all() or (risk < 0).any() or (risk[:, 2] < 1).any():
        raise ValueError("Invalid risk parameters")
    return terms, votes, risk


@njit(cache=True)
def _predicate(features, feature, op, level, i):
    current, threshold = features[feature, i], THRESHOLDS[level]
    if not np.isfinite(current):
        return False, False
    if op == 0:
        return True, current > threshold
    if op == 1:
        return True, current < threshold
    if i == 0 or not np.isfinite(features[feature, i - 1]):
        return False, False
    previous = features[feature, i - 1]
    if op == 2:
        return True, previous <= threshold and current > threshold
    if op == 3:
        return True, previous >= threshold and current < threshold
    if op == 4:
        return True, current - previous > threshold
    return True, current - previous < threshold


@njit(cache=True)
def _compile_signals(features, terms, votes, begin, end):
    signals = np.zeros((len(terms), end - begin))
    for r in range(len(terms)):
        for i in range(begin, end):
            exit_count, exit_valid = 0, True
            for j in range(4, 6):
                valid, truth = _predicate(features, terms[r, j, 0], terms[r, j, 1], terms[r, j, 2], i)
                exit_count += truth
                exit_valid = exit_valid and valid
            if exit_valid and exit_count >= votes[r, 1]:
                signals[r, i - begin] = -1
                continue
            entry_count, entry_valid = 0, True
            for j in range(4):
                if terms[r, j, 0] < 0:
                    continue
                valid, truth = _predicate(features, terms[r, j, 0], terms[r, j, 1], terms[r, j, 2], i)
                entry_count += truth
                entry_valid = entry_valid and valid
            if terms[r, 6, 0] >= 0:
                valid, truth = _predicate(features, terms[r, 6, 0], terms[r, 6, 1], terms[r, 6, 2], i)
                entry_valid = entry_valid and valid and truth
            if entry_valid and entry_count >= votes[r, 0]:
                signals[r, i - begin] = 1
    return signals


def evaluate_rules(bank: FeatureBank, rules: pl.DataFrame, start, stop, fee_rate: float,
                   slippage_rate: float, batch_size: int = 256) -> pl.DataFrame:
    """Fresh-cash daily spot windows, [start, stop); compact stats plus rule IDs.

    Uses ONLY the existing financial ledger with reserve_entry_fee=True.
    Synthetic momentum values -1/0/+1 encode exit/hold/entry, not asset prices.
    """
    if (not np.isfinite([fee_rate, slippage_rate]).all() or not 0 <= fee_rate < 1
            or not 0 <= slippage_rate < 1 or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError("Invalid fee, slippage, or batch size")
    categories = _categories(bank)
    first, last = int(bank.dates[0]), int(bank.dates[-1]) + DAY
    bounds = [_bound(start, first, DAY), _bound(stop, last, DAY)]
    if any(bound < first or bound > last for bound in bounds):
        raise ValueError("Window outside complete daily market extent")
    begin, end = map(int, np.searchsorted(bank.dates, bounds))
    if end <= begin:
        raise ValueError("Empty evaluation window")
    if not bank.frame["close_fillable"][end - 1]:
        raise ValueError("Unfillable terminal daily close")
    if not {"rule_id", *RULE_SCHEMA}.issubset(rules.columns):
        raise ValueError("Missing grammar columns")
    ids = rules["rule_id"]
    if (not ids.dtype.is_integer() or ids.null_count() or ids.n_unique() != len(rules)
            or (len(ids) and ids.min() < 0)):
        raise ValueError("Require unique nonnegative integer rule IDs")
    opens = bank.frame["open"].to_numpy()[begin:end]
    closes = bank.frame["close"].to_numpy()[begin:end]
    fillable = bank.frame["open_fillable"].to_numpy()[begin:end]
    funding = np.zeros(end - begin + 1)  # historical spot, not a futures availability assumption
    stats = np.empty((len(rules), 7))
    for offset in range(0, len(rules), batch_size):
        batch = rules.slice(offset, batch_size)
        terms, votes, risk = _parse_rules(bank, batch, categories)
        signals = _compile_signals(bank.features, terms, votes, begin, end)
        indicators = np.broadcast_to(signals[None, :, :], (7, len(batch), end - begin))
        parameters = np.empty((len(batch), 9))
        parameters[:, 0], parameters[:, 1] = np.arange(len(batch)), 0
        parameters[:, 2:5], parameters[:, 5:] = [.5, -.5, 1.], risk
        stats[offset:offset + len(batch)] = _kernel(
            opens, closes, fillable, indicators, funding, 0., 4,
            parameters, 0, end - begin, fee_rate, slippage_rate, True)
    names = ("return_pct", "max_drawdown_pct", "completed_trades", "exposure_pct",
             "final_equity", "funding_pnl", "bankrupt")
    dtypes = {"completed_trades": pl.Int64, "bankrupt": pl.Boolean}
    return rules.hstack([pl.Series(name, stats[:, i]).cast(dtypes.get(name, pl.Float64))
                         for i, name in enumerate(names)])
