from datetime import date, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from scripts.prepare_swing_data import main, read_daily


def candles(minutes=False):
    start = datetime(2024, 1, 1)
    stamps = pl.datetime_range(start, start + timedelta(days=2), "1m" if minutes else "1d", closed="left", eager=True)
    return pl.DataFrame({"date": stamps, "open": 5, "high": 8, "low": 3, "close": 7, "volume": 2})


def test_daily_and_minutes(tmp_path):
    daily = tmp_path / "daily.parquet"
    minutes = tmp_path / "minutes.parquet"
    candles().with_columns(pl.col("date").cast(pl.Date), extra=pl.lit(1)).write_parquet(daily)
    minute_frame = candles(True).with_columns(pl.col("date").dt.replace_time_zone("UTC"))
    minute_frame[0, "open"] = 4
    minute_frame[8, "high"] = 10
    minute_frame[10, "low"] = 1
    minute_frame[1439, "close"] = 6
    minute_frame.write_parquet(minutes)
    output = tmp_path / "out"
    main(["--output", str(output), f"BTC={daily}", f"ETH={minutes}"])
    expected = candles().with_columns(pl.exclude("date").cast(pl.Float64))
    assert_frame_equal(pl.read_parquet(output / "BTC.parquet"), expected)
    assert pl.read_parquet(output / "ETH.parquet").rows() == [
        (datetime(2024, 1, 1), 4, 10, 1, 6, 2880),
        (datetime(2024, 1, 2), 5, 8, 3, 7, 2880),
    ]


@pytest.mark.parametrize("field,value", [
    ("open", 9.0), ("close", 1.0), ("high", float("inf")), ("low", 0.0),
    ("volume", -1.0), ("volume", None), ("open", float("nan")),
])
def test_invalid_minute_before_aggregation(tmp_path, field, value):
    frame = candles(True).with_columns(pl.exclude("date").cast(pl.Float64))
    frame[3, field] = value
    path = tmp_path / "input.parquet"
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="OHLCV"):
        read_daily(path)


def test_invalid_time_grids(tmp_path):
    minutes = candles(True)
    daily = candles()
    path = tmp_path / "input.parquet"
    for frame in [
        daily.clear(), daily.reverse(), daily.with_columns(pl.col("date").shift()),
        daily.with_columns(pl.col("date") + timedelta(hours=1)),
        pl.concat([daily, daily.tail(1)]),
        pl.concat([daily, daily.with_columns(pl.col("date") + timedelta(days=3))]),
        minutes.slice(1), minutes.head(2879),
        minutes.with_columns(pl.col("date") + timedelta(minutes=1)),
        pl.concat([minutes.head(100), minutes.slice(101), minutes.tail(1)]),
        minutes.with_columns(pl.col("date").cast(pl.Datetime("ns")) + pl.duration(nanoseconds=1)),
    ]:
        frame.write_parquet(path)
        with pytest.raises(ValueError):
            read_daily(path)


def test_rejects_bad_batches_without_partial_outputs(tmp_path):
    source = tmp_path / "input.parquet"
    short = tmp_path / "short.parquet"
    candles().write_parquet(source)
    candles().head(1).write_parquet(short)
    output = tmp_path / "out"
    output.mkdir()
    existing = output / "ETH.parquet"
    existing.write_bytes(b"keep")
    btc = f"BTC={source}"
    for args in [[], ["--demo", btc], [btc, btc], [f"../X={source}"], [btc, f"LINK={short}"],
                 [btc, f"ETH={source}"], ["--demo"]]:
        with pytest.raises(SystemExit) as exc:
            main(["--output", str(output), *args])
        assert exc.value.code == 2
        assert list(output.iterdir()) == [existing]
        assert existing.read_bytes() == b"keep"


def test_reproducible_synthetic_demo(tmp_path, capsys):
    for directory in ("first", "second"):
        main(["--output", str(tmp_path / directory), "--demo"])
        assert "Synthetic" in capsys.readouterr().out
        assert (tmp_path / directory / "SYNTHETIC.txt").is_file()
    for asset in ("BTC", "ETH", "LINK"):
        frame = read_daily(tmp_path / "first" / f"{asset}.parquet")
        assert frame.height == 1461
        assert frame["date"][0].date() == date(2020, 1, 1)
        assert frame["date"][-1].date() == date(2023, 12, 31)
        assert_frame_equal(frame, read_daily(tmp_path / "second" / f"{asset}.parquet"))
