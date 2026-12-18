"""Fixed, staggered allocations to already-frozen daily expert decisions."""
import hashlib
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import pickle
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("POLARS_MAX_THREADS", "1")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from numba import njit  # noqa: E402
import yaml  # noqa: E402

from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = archive_root() / "reports/usable_research_20261024/staggered"
PLAN = OUT.parent / "staggered_plan.yml"
_spec = importlib.util.spec_from_file_location(
    "staggered_controls", Path(__file__).with_name("run_router_simple_controls.py"))
controls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(controls)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def schedule_arrays(episodes, days, experts):
    """Retain original choices and boundaries; reject ambiguous or missing intervals."""
    groups = episodes.select("horizon", "offset_id").unique().sort("horizon", "offset_id").rows()
    if groups != [(h, o) for h in (30, 60, 90) for o in range(5)]:
        raise ValueError("Expected all 15 frozen schedules")
    choices = np.full((len(groups), days), -1, dtype=np.int64)
    exits = np.zeros_like(choices, dtype=np.bool_)
    starts, stops = [], []
    for lane, (horizon, offset) in enumerate(groups):
        rows = episodes.filter((pl.col("horizon") == horizon) & (pl.col("offset_id") == offset)).sort("start_index")
        origin = rows["start_index"].to_numpy()
        if not len(rows) or not np.all(np.diff(origin) == horizon):
            raise ValueError("Duplicate, missing or noncontiguous schedule episodes")
        for row in rows.iter_rows(named=True):
            start, expert = row["start_index"], row["expert_id"]
            if start < 1 or start + horizon > days or not 0 <= expert < experts:
                raise ValueError("Invalid expert interval")
            choices[lane, start:start + horizon] = expert
            exits[lane, start + horizon - 1] = True
        starts.append(int(origin[0]))
        stops.append(int(origin[-1]) + horizon)
    first, stop = max(starts), min(stops)
    if first >= stop or (choices[:, first:stop] < 0).any():
        raise ValueError("No complete common period")
    return choices, exits, groups, first, stop


@njit(cache=True)
def _sleeves(opens, closes, targets, choices, exits, start, stop, fee, slip):
    count = len(choices)
    cash, quantity = np.full(count, 1. / count), np.zeros(count)
    points = np.empty((stop - start, 4))
    buys, sells, fees, slippage, turnover, exposure, peak, dd = 0, 0, 0., 0., 0., 0., 1., 0.
    for day in range(start, stop):
        before = cash.sum() + quantity.sum() * opens[day]
        for lane in range(count):
            target = targets[choices[lane, day], day - 1]
            if target == 1 and quantity[lane] == 0:
                quantity[lane] = cash[lane] / (opens[day] * (1 + slip) * (1 + fee))
                raw = quantity[lane] * opens[day]
                fees += raw * (1 + slip) * fee
                slippage += raw * slip
                turnover += raw
                cash[lane] = 0.
                buys += 1
            elif target == 0 and quantity[lane] > 0:
                raw = quantity[lane] * opens[day]
                cash[lane] = raw * (1 - slip) * (1 - fee)
                fees += raw * (1 - slip) * fee
                slippage += raw * slip
                turnover += raw
                quantity[lane] = 0.
                sells += 1
        after = cash.sum() + quantity.sum() * opens[day]
        before_close = cash.sum() + quantity.sum() * closes[day]
        exposure += quantity.sum() * closes[day] / before_close
        for lane in range(count):
            if quantity[lane] > 0 and (exits[lane, day] or day == stop - 1):
                raw = quantity[lane] * closes[day]
                cash[lane] += raw * (1 - slip) * (1 - fee)
                fees += raw * (1 - slip) * fee
                slippage += raw * slip
                turnover += raw
                quantity[lane] = 0.
                sells += 1
        after_close = cash.sum() + quantity.sum() * closes[day]
        points[day - start] = before, after, before_close, after_close
        for value in (before, after, before_close, after_close):
            if value <= 0 or not np.isfinite(value):
                raise ValueError("Invalid sleeve NAV")
            peak = max(peak, value)
            dd = max(dd, 1 - value / peak)
    metrics = np.array([cash.sum(), dd, buys, sells, fees, slippage, turnover, exposure / (stop - start)])
    return metrics, points


def sleeve_path(opens, closes, targets, choices, exits, start, stop, fee, slip):
    if (choices.ndim != 2 or not len(choices) or choices.shape != exits.shape
            or choices.shape[1] != len(opens) or not 1 <= start < stop <= len(opens)
            or not np.isfinite([fee, slip]).all() or not 0 <= fee < 1 or not 0 <= slip < 1
            or (choices[:, start:stop] < 0).any() or (choices[:, start:stop] >= len(targets)).any()):
        raise ValueError("Invalid sleeve replay request")
    return _sleeves(opens, closes, targets, choices, exits, start, stop, fee, slip)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    spec = yaml.safe_load(PLAN.read_text())
    sources = [Path(__file__), PLAN, ROOT / "test/test_staggered_router.py",
               ROOT / "scripts/run_router_simple_controls.py"]
    assets = {}
    for symbol in spec["assets"]:
        run = archive_root() / "reports/regime_router_20261024"
        if symbol not in ("BTC", "ETH", "LTC"):
            run /= "asset_transfer"
        bank_file, ep_file = run / "cache" / f"{symbol}_bank.pickle", run / "episode_results.parquet"
        sources += [bank_file, ep_file]
        with bank_file.open("rb") as stream:
            bank = pickle.load(stream)["bank"]
        controls.validated_frame(bank.frame)
        episodes = pl.read_parquet(ep_file).filter((pl.col("symbol") == symbol) & (pl.col("scenario") == "base"))
        arrays = {}
        for selector in spec["selectors"]:
            arrays[selector] = schedule_arrays(episodes.filter(pl.col("policy") == selector),
                                               len(bank.frame), len(bank.names))
        if arrays["trees_raw"][3:] != arrays["trees_hybrid3"][3:]:
            raise ValueError("Selector schedules differ")
        assets[symbol] = bank, arrays
    manifest = dict(plan=spec, source_hashes={str(p): sha(p) for p in sources},
                    frozen_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT / "manifest.json", manifest)
    began, rows, paths = time.perf_counter(), [], []
    for symbol, (bank, arrays) in assets.items():
        frame = bank.frame
        dates = frame["date"].to_numpy().astype("datetime64[D]")
        first, last = arrays["trees_raw"][3:]
        windows = [("continuous", first, last)]
        for year in range(int(str(dates[first])[:4]), int(str(dates[last - 1])[:4]) + 1):
            take = np.flatnonzero((dates >= np.datetime64(f"{year}-01-01")) &
                                  (dates < np.datetime64(f"{year + 1}-01-01")))
            start, stop = max(first, int(take[0])), min(last, int(take[-1]) + 1)
            if start < stop:
                windows.append((f"year_{year}", start, stop))
        for phase, start, stop in windows:
            for scenario, costs in spec["costs"].items():
                results = []
                for selector, (choices, exits, groups, _, _) in arrays.items():
                    options = [("all15", list(range(15)))]
                    options += [(f"horizon{h}", [i for i, key in enumerate(groups) if key[0] == h])
                                for h in (30, 60, 90)]
                    options += [("single60offset0", [groups.index((60, 0))])]
                    for name, lanes in options:
                        metrics, points = sleeve_path(frame["open"].to_numpy(), frame["close"].to_numpy(), bank.targets,
                                                      choices[lanes], exits[lanes], start, stop, **costs)
                        results.append((selector + "_" + name, len(lanes), metrics, points))
                for name, kind, parameter in controls.CONTROLS:
                    metrics, points = controls.replay(frame, kind, parameter, start, stop, **costs)
                    results.append((name, 1, metrics, points))
                for name, lanes, metrics, points in results:
                    row = dict(symbol=symbol, policy=name, sleeves=lanes, scenario=scenario, phase=phase,
                               first_date=str(dates[start]), last_date=str(dates[stop - 1]),
                               **{key: float(value) for key, value in zip(controls.METRICS, metrics)},
                               net_return_pct=float((metrics[0] - 1) * 100),
                               max_drawdown_pct=float(metrics[1] * 100),
                               utility=float(np.log(metrics[0]) - .5 * metrics[1]))
                    rows.append(row)
                    if phase == "continuous":
                        paths += [dict(symbol=symbol, policy=name, scenario=scenario, date=str(dates[start + i]),
                                       open_before=float(p[0]), open_after=float(p[1]),
                                       close_before=float(p[2]), close_after=float(p[3])) for i, p in enumerate(points)]
    result = pl.DataFrame(rows)
    result.write_csv(OUT / "results.csv")
    pl.DataFrame(paths).write_parquet(OUT / "daily_marks.parquet")
    for path, digest in manifest["source_hashes"].items():
        if sha(path) != digest:
            raise ValueError(f"Source changed: {path}")
    primary = result.filter((pl.col("symbol") == "LINK") & (pl.col("phase") == "continuous") &
                            (pl.col("scenario") == "base"))
    summary = dict(status="completed", wall_seconds=time.perf_counter() - began, result_rows=len(result),
                   primary_asset="LINK", primary_policy=spec["primary_policy"], primary=primary.to_dicts(),
                   source_hashes_unchanged=True, limitations=spec["limitations"])
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "wall_seconds", "result_rows")}))


if __name__ == "__main__":
    main()
