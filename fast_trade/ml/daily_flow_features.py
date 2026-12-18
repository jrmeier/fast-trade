"""Causal daily Binance auxiliary features, never execution prices.

Availability is a conservative research assumption, not certified receipt time.
A source day D is available no earlier than D+2 UTC00. The output ``date`` is
its decision bar (closing at date+1); next-open execution is therefore no earlier
than available_at plus additional_delay_days. No raw OHLC fields except close
are consumed. Excluded days remain explicit and break all rolling histories.
"""

from numbers import Integral

import polars as pl


FLOW_FEATURE_COLUMNS = (
    "flow_imbalance", "flow_surprise_20", "quote_volume_log_ratio_20",
    "trade_size_log_ratio_20", "trade_count_log_ratio_20", "binance_return_1",
    "flow_return_interaction", "inactive_minute_fraction",
)
_ECONOMIC = (
    "close", "base_volume", "quote_volume", "trade_count", "buy_base_volume",
    "buy_quote_volume", "zero_volume_minutes",
)


def _reject(frame: pl.DataFrame, condition: pl.Expr, message: str) -> None:
    if frame.select(condition.fill_null(True).any()).item():
        raise ValueError(message)


def build_flow_features(daily_flow: pl.DataFrame, additional_delay_days: int = 0) -> pl.DataFrame:
    """Return eight features and eligibility metadata sorted by decision date, asset.

    Input days must already ascend within each asset on an exact daily grid;
    duplicates and gaps are errors. Economic values must be finite and correctly
    ranged on eligible rows. Optional buy fractions are checked against totals.
    ``status`` preserves source status; ``feature_status`` is valid, excluded, or
    insufficient_history. ``feature_valid`` requires all eight finite features,
    permitting exactly matched price-only/flow samples without filling nulls.
    ``available_at`` remains the original assumption even when extra delay is set.
    """
    if isinstance(additional_delay_days, bool) or not isinstance(additional_delay_days, Integral):
        raise ValueError("additional_delay_days must be a nonnegative integer")
    if additional_delay_days < 0:
        raise ValueError("additional_delay_days must be a nonnegative integer")
    required = {"asset", "day", "available_at", "eligible", "status", *_ECONOMIC}
    missing = required - set(daily_flow.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    for name, dtype in (("day", pl.Date), ("available_at", pl.Date), ("eligible", pl.Boolean),
                        ("asset", pl.String), ("status", pl.String)):
        if daily_flow.schema[name] != dtype:
            raise ValueError(f"{name} must have dtype {dtype}")
    for name in _ECONOMIC:
        if not daily_flow.schema[name].is_numeric():
            raise ValueError(f"{name} must be numeric in native aggregate units")
    identity_columns = ("asset", "day", "available_at", "eligible", "status")
    _reject(daily_flow, pl.any_horizontal(pl.col(n).is_null() for n in identity_columns),
            "Identity, eligibility and status must not be null")
    _reject(daily_flow, pl.col("asset").str.len_chars() == 0, "asset must not be empty")
    if daily_flow.select(pl.struct("asset", "day").is_duplicated().any()).item():
        raise ValueError("Duplicate asset/day")
    _reject(daily_flow, (pl.col("day").diff().over("asset").dt.total_days() != 1).fill_null(False),
            "Days must be sorted on a consecutive daily calendar per asset (no gaps)")
    _reject(daily_flow, pl.col("available_at") < pl.col("day") + pl.duration(days=2),
            "available_at must be at least source day + 2 days")
    eligible = daily_flow.filter("eligible")
    for name in _ECONOMIC:
        _reject(eligible, ~pl.col(name).is_finite(), f"{name} must be finite on eligible rows")
    for name in ("close", "base_volume", "quote_volume", "trade_count"):
        _reject(eligible, pl.col(name) <= 0, f"{name} must be positive on eligible rows")
    for unit in ("base", "quote"):
        buy, total = f"buy_{unit}_volume", f"{unit}_volume"
        _reject(eligible, (pl.col(buy) < 0) | (pl.col(buy) > pl.col(total)),
                f"{buy} must be between zero and {total}")
        fraction = f"buy_{unit}_fraction"
        if fraction in eligible.columns:
            if not eligible.schema[fraction].is_numeric():
                raise ValueError(f"{fraction} must be numeric")
            _reject(eligible, ~pl.col(fraction).is_finite() | (pl.col(fraction) < 0)
                    | (pl.col(fraction) > 1)
                    | ((pl.col(fraction) - pl.col(buy) / pl.col(total)).abs() > 1e-12),
                    f"{fraction} must be a unit fraction consistent with aggregate volumes")
    _reject(eligible, (pl.col("buy_base_volume") == 0) != (pl.col("buy_quote_volume") == 0),
            "Buy base and quote volumes must agree on zero activity")
    for name in ("trade_count", "zero_volume_minutes"):
        _reject(eligible, pl.col(name) != pl.col(name).floor(), f"{name} must use integer counts")
    _reject(eligible, (pl.col("zero_volume_minutes") < 0) | (pl.col("zero_volume_minutes") >= 1440),
            "zero_volume_minutes must be in [0, 1440) with positive daily totals")

    frame = daily_flow.select("asset", "day", "available_at", "eligible", "status", *_ECONOMIC)
    frame = frame.with_columns(
        pl.when("eligible").then(pl.col(name).cast(pl.Float64)).otherwise(None).alias(name)
        for name in _ECONOMIC
    ).with_columns(
        (2 * pl.col("buy_quote_volume") / pl.col("quote_volume") - 1).alias("flow_imbalance"),
        (pl.col("quote_volume") / pl.col("trade_count")).alias("trade_size"),
        (pl.col("close") / pl.col("close").shift(1).over("asset") - 1).alias("binance_return_1"),
        (pl.col("zero_volume_minutes") / 1440).alias("inactive_minute_fraction"),
    )
    frame = frame.with_columns(
        (pl.col("flow_imbalance")
         - pl.col("flow_imbalance").shift(1).rolling_mean(20, min_samples=20).over("asset"))
        .alias("flow_surprise_20"),
        *[(pl.col(name) / pl.col(name).shift(1).rolling_median(20, min_samples=20).over("asset"))
          .log().alias(f"{name}_log_ratio_20") for name in ("quote_volume", "trade_size", "trade_count")],
        (pl.col("flow_imbalance") * pl.col("binance_return_1")).alias("flow_return_interaction"),
    ).with_columns(
        pl.all_horizontal(pl.col(name).is_finite().fill_null(False) for name in FLOW_FEATURE_COLUMNS)
        .alias("feature_valid"),
        pl.col("day").alias("source_day"),
        (pl.col("available_at") + pl.duration(days=int(additional_delay_days) - 1)).alias("date"),
    ).with_columns(
        pl.when(~pl.col("eligible")).then(pl.lit("excluded"))
        .when("feature_valid").then(pl.lit("valid"))
        .otherwise(pl.lit("insufficient_history")).alias("feature_status")
    )
    return frame.select("source_day", "available_at", "date", "asset", *FLOW_FEATURE_COLUMNS,
                        "eligible", "feature_valid", "status", "feature_status").sort("date", "asset")
