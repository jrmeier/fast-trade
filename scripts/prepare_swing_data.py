"""Prepare aligned daily OHLCV Parquet files offline. Naive timestamps denote UTC."""

import argparse
import re
from datetime import date, time, timedelta
from pathlib import Path

from fast_trade.paths import archive_root
import numpy as np
import polars as pl


PRICES = ["open", "high", "low", "close"]
VALUES = [*PRICES, "volume"]
DEMO_NOTICE = "Synthetic BTC, ETH and LINK candles for smoke tests only. No market observations."


def validate_values(frame: pl.DataFrame) -> None:
    invalid = (
        pl.any_horizontal(~pl.col(VALUES).is_finite())
        | (pl.col("low") <= 0)
        | (pl.col("low") > pl.min_horizontal("open", "close"))
        | (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("volume") < 0)
    )
    if frame.select(invalid.fill_null(True).any()).item():
        raise ValueError("Invalid OHLCV values, price bounds or volume")


def read_daily(path: Path) -> pl.DataFrame:
    # A local file handle prevents URI and glob expansion.
    with path.open("rb") as source:
        frame = pl.read_parquet(source, columns=["date", *VALUES])
    if frame.is_empty() or frame["date"].null_count():
        raise ValueError("Expected nonempty candles with no missing timestamps")
    dtype = frame.schema["date"]
    if dtype == pl.Date:
        frame = frame.with_columns(pl.col("date").cast(pl.Datetime("us")))
    elif isinstance(dtype, pl.Datetime):
        if dtype.time_zone:
            frame = frame.with_columns(pl.col("date").dt.convert_time_zone("UTC").dt.replace_time_zone(None))
    else:
        raise ValueError("Expected a Date or Datetime column named date")
    if not all(frame.schema[key].is_numeric() for key in VALUES):
        raise ValueError("Expected numeric OHLCV columns")
    frame = frame.with_columns(pl.col(VALUES).cast(pl.Float64))
    validate_values(frame)

    stamps = frame["date"]
    if not stamps.equals(stamps.dt.truncate("1m")):
        raise ValueError("Timestamps must be on exact minute boundaries")
    if stamps[0].time() != time.min:
        raise ValueError("First candle must start at UTC midnight")
    steps = stamps.diff().slice(1)
    frame = frame.with_columns(pl.col("date").cast(pl.Datetime("us")))
    if (steps == timedelta(days=1)).all():
        return frame
    if frame.height % 1440 or not (steps == timedelta(minutes=1)).all():
        raise ValueError("Expected consecutive daily rows or complete UTC days of consecutive minutes")
    daily = frame.group_by(pl.col("date").dt.truncate("1d"), maintain_order=True).agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    validate_values(daily)
    return daily


def demo() -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(75405)
    dates = pl.datetime_range(date(2020, 1, 1), date(2024, 1, 1), "1d", closed="left", eager=True)
    frames = {}
    for asset, initial in (("BTC", 10000), ("ETH", 200), ("LINK", 5)):
        close = initial * np.exp(rng.normal(0.0005, 0.03, len(dates)).cumsum())
        opening = np.r_[initial, close[:-1]]
        frames[asset] = pl.DataFrame({
            "date": dates,
            "open": opening,
            "high": np.maximum(opening, close) * rng.uniform(1, 1.03, len(dates)),
            "low": np.minimum(opening, close) * rng.uniform(0.97, 1, len(dates)),
            "close": close,
            "volume": rng.lognormal(8, 1, len(dates)),
        })
    return frames


def load_inputs(inputs: list[str]) -> dict[str, pl.DataFrame]:
    frames = {}
    for item in inputs:
        asset, _, filename = item.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", asset) or not filename:
            raise ValueError(f"Expected ASSET=local.parquet, got {item!r}")
        if asset in frames:
            raise ValueError(f"Duplicate asset {asset}")
        try:
            frame = read_daily(Path(filename))
        except (ValueError, pl.exceptions.PolarsError) as exc:
            raise ValueError(f"{asset} ({filename}) is invalid. {exc}") from exc
        if frames and not frame["date"].equals(next(iter(frames.values()))["date"]):
            raise ValueError(f"{asset} must cover the same UTC dates as the other assets")
        frames[asset] = frame
    return frames


def write_outputs(output: Path, frames: dict[str, pl.DataFrame], synthetic: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        if synthetic:
            notice = output / "SYNTHETIC.txt"
            with notice.open("x", encoding="utf-8") as stream:
                created.append(notice)
                stream.write(DEMO_NOTICE + "\n")
        for asset, frame in frames.items():
            path = output / f"{asset}.parquet"
            with path.open("xb") as stream:
                created.append(path)
                frame.write_parquet(stream)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override user data directory. Existing files are never replaced.")
    parser.add_argument("--demo", action="store_true", help="Generate four years of synthetic BTC, ETH and LINK candles.")
    parser.add_argument("inputs", nargs="*", metavar="ASSET=FILE", help="Daily or complete one-minute Parquet archive")
    args = parser.parse_args(argv)
    if args.demo == bool(args.inputs):
        parser.error("Provide either --demo or one or more ASSET=FILE inputs")
    if args.output is None:
        args.output = archive_root() / ("swing-demo" if args.demo else "daily")
    try:
        frames = demo() if args.demo else load_inputs(args.inputs)
        write_outputs(args.output, frames, args.demo)
    except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))
    if args.demo:
        print(DEMO_NOTICE)
    for asset, frame in frames.items():
        print(f"Wrote {frame.height} days to {args.output / (asset + '.parquet')}")


if __name__ == "__main__":
    main()
