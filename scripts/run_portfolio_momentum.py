"""Frozen, small cross-asset portfolio comparison with self-financing spot accounting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import time

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("BTC", "ETH", "LTC", "BCH", "ETC", "LINK", "XLM")
OUT = archive_root() / "reports/usable_research_20261024/portfolio"
PLAN = OUT.parent / "portfolio_plan.yml"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def rebalance(cash, quantity, prices, weights, fee, slip):
    """Solve post-cost target weights, charging only changes in physical quantity."""
    quantity, prices, weights = [np.asarray(v, dtype=float) for v in (quantity, prices, weights)]
    if (quantity.ndim != 1 or prices.shape != quantity.shape or weights.shape != quantity.shape
            or not np.isfinite(np.r_[cash, quantity, prices, weights, fee, slip]).all()
            or cash < -1e-12 or (quantity < 0).any() or (prices <= 0).any() or (weights < 0).any()
            or weights.sum() > 1 + 1e-12 or not 0 <= fee < 1 or not 0 <= slip < 1):
        raise ValueError("Invalid long/cash portfolio or costs")
    held = quantity * prices
    before = float(cash + held.sum())
    buy_cost, sell_loss = (1 + slip) * (1 + fee) - 1, 1 - (1 - slip) * (1 - fee)

    def costs(equity):
        delta = weights * equity - held
        return float(np.maximum(delta, 0).sum() * buy_cost + np.maximum(-delta, 0).sum() * sell_loss)

    low, high = 0., before
    for _ in range(60):
        middle = (low + high) / 2
        if middle + costs(middle) > before:
            high = middle
        else:
            low = middle
    after = (low + high) / 2
    target_quantity = weights * after / prices
    delta = target_quantity - quantity
    bought, sold = np.maximum(delta, 0), np.maximum(-delta, 0)
    remaining = float(cash + np.dot(sold, prices) * (1 - slip) * (1 - fee)
                      - np.dot(bought, prices) * (1 + slip) * (1 + fee))
    if remaining < -1e-10 * max(1., before):
        raise ValueError("Rebalance borrowed cash")
    if not np.isclose(max(remaining, 0) + np.dot(target_quantity, prices), after, rtol=1e-10, atol=1e-12):
        raise ValueError("Rebalance failed physical accounting")
    return max(remaining, 0.), target_quantity, float(np.dot(np.abs(delta), prices)), before - after


def policies():
    result = [{"name": "cash", "kind": "cash"}, {"name": "equal_initial", "kind": "initial"}]
    result += [{"name": f"hold_{s}", "kind": "hold", "asset": i} for i, s in enumerate(ASSETS)]
    for cadence in ("monthly", "weekly"):
        result.append({"name": f"equal_{cadence}", "kind": "equal", "cadence": cadence})
        for lookback in (20, 60, 120):
            for slots in (1, 2, 3):
                for positive in (False, True):
                    name = f"momentum_{cadence}_{lookback}_top{slots}_{'positive' if positive else 'relative'}"
                    result.append(dict(name=name, kind="momentum", cadence=cadence,
                                       lookback=lookback, slots=slots, positive=positive))
    return result


def target_weights(policy, close, index):
    """Prices strictly before index decide allocations; static universe ties use column order."""
    weights = np.zeros(close.shape[1])
    if policy["kind"] == "cash":
        return weights
    if policy["kind"] == "hold":
        weights[policy["asset"]] = 1.
    elif policy["kind"] in ("equal", "initial"):
        weights[:] = 1 / len(weights)
    else:
        lag = policy["lookback"]
        if index < lag + 1:
            raise ValueError("Insufficient prior closes for momentum")
        momentum = close[index - 1] / close[index - 1 - lag] - 1
        order = np.argsort(-momentum, kind="stable")[:policy["slots"]]
        if policy["positive"]:
            order = order[momentum[order] > 0]
        weights[order] = 1 / policy["slots"]
    return weights


def simulate(dates, opens, closes, policy, start, stop, fee, slip):
    """Trade at calendar rebalances, keeping physical holdings between them."""
    indexes = np.flatnonzero((dates >= np.datetime64(start)) & (dates < np.datetime64(stop)))
    if not len(indexes) or not np.all(np.diff(indexes) == 1):
        raise ValueError("Empty or discontinuous evaluation slice")
    cash, quantity = 1., np.zeros(opens.shape[1])
    marks, daily, turnover, cost, rebalances = [1.], [], 0., 0., 0
    for i in indexes:
        before = float(cash + np.dot(quantity, opens[i]))
        marks.append(before)
        cadence = policy.get("cadence")
        month_start = str(dates[i])[-2:] == "01"
        monday = int(dates[i].astype(np.int64)) % 7 == 4
        execute = i == indexes[0] or (cadence == "monthly" and month_start) or (cadence == "weekly" and monday)
        if execute:
            weights = target_weights(policy, closes, int(i))
            cash, quantity, traded, paid = rebalance(cash, quantity, opens[i], weights, fee, slip)
            turnover += traded / before
            cost += paid
            rebalances += traded > 1e-12
        after_open = float(cash + np.dot(quantity, opens[i]))
        at_close = float(cash + np.dot(quantity, closes[i]))
        exposure = float(np.dot(quantity, closes[i]) / at_close)
        marks.extend([after_open, at_close])
        if i == indexes[-1]:
            gross = float(np.dot(quantity, closes[i]))
            proceeds = gross * (1 - slip) * (1 - fee)
            turnover += gross / at_close
            cost += gross - proceeds
            cash += proceeds
            quantity[:] = 0
        after_close = float(cash + np.dot(quantity, closes[i]))
        marks.append(after_close)
        daily.append({"date": str(dates[i]), "equity": after_close, "exposure_before_terminal_sale": exposure})
    marks = np.array(marks)
    if not np.isfinite(marks).all() or (marks <= 0).any():
        raise ValueError("Insolvent or nonfinite portfolio")
    dd = float((1 - marks / np.maximum.accumulate(marks)).max())
    years = len(indexes) / 365.25
    result = dict(policy=policy["name"], first_date=str(dates[indexes[0]]), last_date=str(dates[indexes[-1]]),
                  days=len(indexes), final_equity=float(marks[-1]), net_return_pct=float((marks[-1] - 1) * 100),
                  cagr_pct=float((marks[-1] ** (1 / years) - 1) * 100), max_marked_drawdown_pct=dd * 100,
                  utility=float(np.log(marks[-1]) - .5 * dd), one_way_turnover=turnover,
                  trading_cost_in_initial_equity_units=cost, rebalances=int(rebalances),
                  average_close_asset_weight=float(np.mean([r["exposure_before_terminal_sale"] for r in daily])))
    return result, daily


def load_panel():
    frames, inputs = [], []
    for symbol in ASSETS:
        parent = archive_root() / "reports/regime_router_20261024"
        if symbol not in ("BTC", "ETH", "LTC"):
            parent /= "asset_transfer"
        path = parent / "cache" / f"{symbol}_bank.pickle"
        inputs.append(path)
        with path.open("rb") as stream:
            frame = pickle.load(stream)["bank"].frame  # trusted frozen local cache
        frame = frame.filter(pl.col("date") >= datetime(2020, 1, 1)).sort("date")
        if len(frame) != 2488 or frame["date"].n_unique() != len(frame):
            raise ValueError(f"Unexpected source rows: {symbol}")
        if not np.all(np.diff(frame["date"].to_numpy().astype("datetime64[D]")) == np.timedelta64(1, "D")):
            raise ValueError("Source calendar gap")
        if frames and not frame["date"].equals(frames[0]["date"]):
            raise ValueError("Unaligned asset calendars")
        values = frame.select("open", "high", "low", "close", "volume").to_numpy()
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid market source")
        if ((values[:, 1] < np.maximum(values[:, 0], values[:, 3])).any()
                or (values[:, 2] > np.minimum(values[:, 0], values[:, 3])).any()):
            raise ValueError("Inconsistent OHLC bounds")
        frames.append(frame)
    return (frames[0]["date"].to_numpy().astype("datetime64[D]"),
            np.column_stack([f["open"].to_numpy() for f in frames]),
            np.column_stack([f["close"].to_numpy() for f in frames]), inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load(PLAN.read_text())
    dates, opens, closes, sources = load_panel()
    sources += [PLAN, Path(__file__), ROOT / "test/test_portfolio_momentum.py"]
    manifest = dict(at_utc=datetime.now(timezone.utc).isoformat(), plan=spec,
                    input_hashes={str(p): sha(p) for p in sources}, policies=policies(),
                    data_rows=len(dates), first_date=str(dates[0]), last_date=str(dates[-1]))
    write_json(args.out / "experiment.json", manifest)
    began = time.perf_counter()
    rows, paths = [], []
    for policy in policies():
        row, _ = simulate(dates, opens, closes, policy, *spec["training"], **spec["costs"]["base"])
        row.update(phase="training", scenario="base")
        rows.append(row)
    candidates = [r for r in rows if r["policy"].startswith("momentum_") or r["policy"] == "cash"]
    selected = min(candidates, key=lambda r: (-r["utility"], r["policy"]))
    write_json(args.out / "training_selection.json", dict(policy=selected["policy"], training=selected,
                                                          all_training_rows=rows))
    windows = [("evaluation", *spec["evaluation"])]
    windows += [(f"year_{year}", f"{year}-01-01", min(f"{year + 1}-01-01", spec["evaluation"][1]))
                for year in range(2023, 2027)]
    for phase, start, stop in windows:
        for scenario, costs in spec["costs"].items():
            for policy in policies():
                row, daily = simulate(dates, opens, closes, policy, start, stop, **costs)
                row.update(phase=phase, scenario=scenario)
                rows.append(row)
                if phase == "evaluation":
                    paths.extend(dict(**r, policy=policy["name"], scenario=scenario) for r in daily)
    pl.DataFrame(rows).write_csv(args.out / "results.csv")
    pl.DataFrame(paths).write_parquet(args.out / "daily_paths.parquet")
    for p, expected in manifest["input_hashes"].items():
        if sha(p) != expected:
            raise ValueError(f"Source changed during run: {p}")
    named = {selected["policy"], spec["primary"], "cash", "equal_monthly", "equal_initial", "hold_BTC"}
    summary = dict(status="completed", training_selected=selected["policy"], primary=spec["primary"],
                   strategies=len(policies()), result_rows=len(rows),
                   highlighted=[r for r in rows if r["policy"] in named and r["phase"] == "evaluation"],
                   wall_seconds=time.perf_counter() - began,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   limitations=spec["limitations"], equity_marks=spec["execution"]["equity_marks"])
    write_json(args.out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "training_selected", "primary", "strategies", "result_rows")}))


if __name__ == "__main__":
    main()
