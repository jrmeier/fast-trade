from datetime import date, timedelta
from math import log

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from fast_trade.ml.daily_flow_features import FLOW_FEATURE_COLUMNS, build_flow_features


def daily(n=45, asset="BTC"):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(n)]
    return pl.DataFrame({
        "asset": [asset] * n, "day": days,
        "available_at": [d + timedelta(days=2) for d in days],
        "eligible": [True] * n, "status": ["eligible"] * n,
        "close": [100.0 + i for i in range(n)], "base_volume": [10.0] * n,
        "quote_volume": [100.0 + 10 * i for i in range(n)],
        "trade_count": [10 + i for i in range(n)],
        "buy_base_volume": [5.0] * n,
        "buy_quote_volume": [(100.0 + 10 * i) * (0.2 + i / 100) for i in range(n)],
        "zero_volume_minutes": [144] * n,
    })


def replace_at(frame, index, **values):
    return frame.with_columns(
        pl.when(pl.int_range(pl.len()) == index).then(pl.lit(value)).otherwise(pl.col(name)).alias(name)
        for name, value in values.items()
    )


def test_exact_formulas_and_current_excluded_from_reference():
    frame = replace_at(daily(21), 20, quote_volume=390.0, buy_quote_volume=292.5, trade_count=39)
    result = build_flow_features(frame)
    row = result.row(20, named=True)
    expected = {
        "flow_imbalance": 0.5,
        "flow_surprise_20": 0.5 - (-0.41),
        "quote_volume_log_ratio_20": log(390 / 195),
        "trade_size_log_ratio_20": 0.0,
        "trade_count_log_ratio_20": log(39 / 19.5),
        "binance_return_1": 120 / 119 - 1,
        "flow_return_interaction": 0.5 * (120 / 119 - 1),
        "inactive_minute_fraction": 0.1,
    }
    for key, value in expected.items():
        assert row[key] == pytest.approx(value)
    assert row["feature_valid"]
    assert not result["feature_valid"][:20].any()
    assert result["flow_surprise_20"][:20].null_count() == 20
    assert result["binance_return_1"][0] is None


def test_future_perturbation_and_asset_isolation():
    source = daily()
    changed = replace_at(source, 30, quote_volume=10000.0, buy_quote_volume=1000.0, close=999.0)
    assert_frame_equal(build_flow_features(source).head(30), build_flow_features(changed).head(30))
    combined = build_flow_features(pl.concat([daily(asset="ETH"), source]))
    assert_frame_equal(combined.filter(pl.col("asset") == "BTC"), build_flow_features(source))
    assert_frame_equal(combined, combined.sort("date", "asset"))
    assert_frame_equal(build_flow_features(source.head(25)), build_flow_features(source).head(25))


def test_exclusion_nulls_and_window_reset():
    source = replace_at(daily(), 21, eligible=False, status="bad_minutes", close=-1.0, quote_volume=-1.0)
    result = build_flow_features(source)
    row = result.row(21, named=True)
    assert all(row[name] is None for name in FLOW_FEATURE_COLUMNS)
    assert row["status"] == "bad_minutes"
    assert row["feature_status"] == "excluded"
    assert result["binance_return_1"][22] is None
    assert result["binance_return_1"][23] is not None
    assert not result["feature_valid"][22:42].any()
    assert result["feature_valid"][42]


def test_timestamps_delay_and_later_availability():
    source = daily(1)
    for delay in (0, 3):
        row = build_flow_features(source, delay).row(0, named=True)
        assert row["source_day"] == date(2020, 1, 1)
        assert row["available_at"] == date(2020, 1, 3)
        assert row["date"] == date(2020, 1, 2) + timedelta(days=delay)
        assert row["date"] + timedelta(days=1) == row["available_at"] + timedelta(days=delay)
    source = source.with_columns(pl.col("available_at") + pl.duration(days=2))
    assert build_flow_features(source)["date"][0] == date(2020, 1, 4)


@pytest.mark.parametrize("delay", [-1, 1.5, True, "1"])
def test_invalid_delay(delay):
    with pytest.raises(ValueError, match="nonnegative integer"):
        build_flow_features(daily(), delay)


@pytest.mark.parametrize("field,value", [
    ("close", 0), ("close", float("nan")), ("quote_volume", float("inf")),
    ("base_volume", -1), ("trade_count", 0), ("trade_count", 1.5),
    ("buy_base_volume", 11), ("buy_quote_volume", -1), ("buy_quote_volume", 101),
    ("buy_quote_volume", None), ("buy_base_volume", 0),
    ("zero_volume_minutes", -1), ("zero_volume_minutes", 1440), ("zero_volume_minutes", 1.5),
])
def test_invalid_economic_units(field, value):
    with pytest.raises(ValueError):
        build_flow_features(replace_at(daily(), 0, **{field: value}))


def test_fraction_consistency():
    source = daily().with_columns((pl.col("buy_quote_volume") / pl.col("quote_volume")).alias("buy_quote_fraction"))
    build_flow_features(source)
    with pytest.raises(ValueError, match="unit fraction"):
        build_flow_features(replace_at(source, 0, buy_quote_fraction=20.0))
    with pytest.raises(ValueError, match="unit fraction"):
        build_flow_features(replace_at(source, 0, buy_quote_fraction=0.9))


def test_invalid_grid_schema_and_availability():
    source = daily()
    for bad, message in [
        (pl.concat([source, source.head(1)]), "Duplicate"),
        (source.filter(pl.col("day") != date(2020, 1, 4)), "calendar"),
        (source.reverse(), "sorted"),
        (source.with_columns(pl.col("day").alias("available_at")), "at least"),
        (source.with_columns(pl.col("day").cast(pl.Datetime)), "dtype"),
        (source.drop("quote_volume"), "Missing"),
        (replace_at(source, 0, eligible=None), "must not be null"),
    ]:
        with pytest.raises(ValueError, match=message):
            build_flow_features(bad)


def test_empty_and_unused_raw_columns():
    source = daily()
    assert build_flow_features(source.head(0)).height == 0
    assert_frame_equal(build_flow_features(source), build_flow_features(
        source.with_columns(pl.lit(float("nan")).alias("low"), pl.lit(-999).alias("open"))))


@pytest.mark.parametrize("column", ["quote_volume", "buy_quote_fraction"])
def test_string_units_rejected(column):
    with pytest.raises(ValueError, match="numeric"):
        build_flow_features(daily().with_columns(pl.lit("100 USDT").alias(column)))
