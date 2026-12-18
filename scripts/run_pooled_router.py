"""Fixed, date-aligned pooled/leave-asset-out router diagnostic on seen data."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import datetime as dt
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits
import yaml

from fast_trade.ml.regime_router import choose_expert, fit_predict


from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = archive_root() / "reports/usable_research_20261024/pooled_router"
ASSETS = ("BTC", "ETH", "LTC", "BCH", "ETC", "XLM", "LINK")
POLICIES = ("same_asset_trees_raw", "pooled_trees_raw", "leave_target_out_trees_raw")
HORIZONS = (30, 60, 90)
SEED = 20261024
CACHE = {}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def day_string(day):
    return str(np.datetime64(int(day), "D"))


def original_module():
    name = "pooled_original_schedule_adapter"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/run_regime_router.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_roots():
    base = archive_root() / "reports/regime_router_20261024"
    return {symbol: base if symbol in ASSETS[:3] else base / "asset_transfer" for symbol in ASSETS}


@dataclass
class AssetInputs:
    symbol: str
    days: np.ndarray
    raw: np.ndarray
    eligible: np.ndarray
    labels: dict
    bundle: dict | None = None


def training_indices(asset, horizon, forecast_day, lookback=1095):
    """Integer UTC day ordinals, never another asset's row index."""
    if horizon <= 0 or lookback < 0:
        raise ValueError("Invalid horizon/lookback")
    days = asset.days
    candidates = np.arange(len(days), dtype=np.int64)
    mask = ((days >= int(forecast_day) - lookback) & (days + horizon <= int(forecast_day))
            & (days % 7 == 4) & asset.eligible & (candidates >= 1))
    selected = candidates[mask]
    labels = asset.labels[horizon][selected, :, :2]
    good = np.isfinite(labels).all(axis=(1, 2)) & np.isfinite(asset.raw[selected - 1]).all(axis=1)
    return selected[good]


def donor_matrix(assets, selected, target, policy, horizon):
    donors = ([target] if policy == POLICIES[0] else
              [s for s in assets if policy != POLICIES[2] or s != target])
    counts = {s: len(selected[s]) if s in donors else 0 for s in assets}
    blocks = [(assets[s].raw[selected[s] - 1],
               assets[s].labels[horizon][selected[s], :, :2])
              for s in donors if len(selected[s])]
    if not blocks:
        return np.empty((0, next(iter(assets.values())).raw.shape[1])), np.empty((0, 50)), counts
    x = np.concatenate([b[0] for b in blocks])
    y = np.concatenate([b[1][:, :, 0] - .5 * b[1][:, :, 1] for b in blocks])
    return x, y, counts


def predict_date(assets, horizon, forecast_day, targets, minimum=40, seed=SEED):
    """Fit pooled once per common UTC origin; freeze all failed forecasts as cash."""
    selected = {s: training_indices(a, horizon, forecast_day) for s, a in assets.items()}
    records, predictions = [], {}
    valid = []
    for target, start in targets:
        asset = assets[target]
        if not 1 <= start < len(asset.days) or int(asset.days[start]) != int(forecast_day):
            raise ValueError("Target origin must match its exact retained UTC day")
        reason = None
        if not asset.eligible[start] or not np.isfinite(asset.raw[start - 1]).all():
            reason = "original_target_feature_ineligible"
        elif len(selected[target]) < minimum:
            reason = "original_same_asset_insufficient_history"
        if reason is None:
            valid.append((target, start))
        for policy in POLICIES:
            donors = [target] if policy == POLICIES[0] else [s for s in assets if policy != POLICIES[2] or s != target]
            counts = {s: len(selected[s]) if s in donors else 0 for s in assets}
            first_days = [int(assets[s].days[selected[s][0]]) for s in donors if len(selected[s])]
            last_days = [int(assets[s].days[selected[s][-1]] + horizon - 1) for s in donors if len(selected[s])]
            record = {"symbol": target, "horizon": horizon, "start": start, "date": day_string(forecast_day),
                      "policy": policy, "query_feature_date": day_string(asset.days[start - 1]),
                      "target_same_asset_train_rows": len(selected[target]), "train_rows": sum(counts.values()),
                      "donor_counts_json": json.dumps(counts, sort_keys=True),
                      "first_training_origin": day_string(min(first_days)) if first_days else None,
                      "last_training_label_close": day_string(max(last_days)) if last_days else None,
                      "status": "pending" if reason is None else "cash_fallback", "reason": reason, "error": None}
            records.append(record)
            predictions[target, policy] = np.zeros(50)

    def apply(policy, requested, x, y):
        if not requested:
            return
        relevant = [r for r in records if r["policy"] == policy and r["symbol"] in {s for s, _ in requested}]
        if len(x) < minimum:
            for r in relevant:
                r.update(status="cash_fallback", reason="insufficient_donor_history")
            return
        query = np.vstack([assets[s].raw[start - 1] for s, start in requested])
        try:
            estimate = fit_predict("trees", x, y, query, seed=seed)
        except Exception as error:
            for r in relevant:
                r.update(status="cash_fallback", reason="fit_or_prediction_failed", error=repr(error))
            return
        for (symbol, _), values in zip(requested, estimate):
            predictions[symbol, policy] = values
        for r in relevant:
            r.update(status="fitted")
    # Each same/LTO fit preserves target-specific data; pooled fits share only identical date/horizon.
    for target, start in valid:
        for policy in (POLICIES[0], POLICIES[2]):
            x, y, _ = donor_matrix(assets, selected, target, policy, horizon)
            apply(policy, [(target, start)], x, y)
    if valid:
        x, y, _ = donor_matrix(assets, selected, valid[0][0], POLICIES[1], horizon)
        apply(POLICIES[1], valid, x, y)
    return records, [(s, start, np.vstack([predictions[s, p] for p in POLICIES])) for s, start in targets]


def initialize_worker(manifest):
    global CACHE
    threadpool_limits(1)
    os.environ["NUMBA_CACHE_DIR"] = str(Path(manifest["out"]) / "numba_cache")
    CACHE = {"assets": {}, "labels": {}, "roots": run_roots(), "manifest": manifest}
    for symbol in ASSETS:
        run = CACHE["roots"][symbol]
        with (run / "cache" / f"{symbol}_bank.pickle").open("rb") as source:
            bundle = pickle.load(source)
        raw = bundle["context"].select(bundle["raw_columns"]).to_numpy()
        days = bundle["bank"].dates.astype("datetime64[D]").astype(np.int64)
        labels = {h: np.load(run / "cache" / f"{symbol}_{h}_base.npy", mmap_mode="r") for h in HORIZONS}
        CACHE["assets"][symbol] = AssetInputs(symbol, days, raw, bundle["eligible_origins"], labels, bundle)


def forecast_job(job):
    horizon, day, targets = job
    return predict_date(CACHE["assets"], horizon, day, targets)


def eval_job(job):
    adapter = original_module()
    adapter.METHODS = POLICIES
    adapter.cached_asset = lambda symbol: CACHE["assets"][symbol].bundle

    def cached_labels(symbol, horizon, scenario="base"):
        key = symbol, horizon, scenario
        if key not in CACHE["labels"]:
            CACHE["labels"][key] = np.load(CACHE["roots"][symbol] / "cache" /
                                           f"{symbol}_{horizon}_{scenario}.npy", mmap_mode="r")
        return CACHE["labels"][key]
    adapter.cached_labels = cached_labels
    return adapter.evaluate_schedule(job)


def prepare_manifest(out, workers):
    """Read metadata/hashes only; no models or outcome statistics before this freeze."""
    if (out / "manifest.json").exists():
        raise ValueError("Refusing to overwrite a frozen run")
    adapter = original_module()
    plan_path = out / "plan.yml"
    plan = yaml.safe_load(plan_path.read_text())
    assert plan["assets_in_donor_order"] == list(ASSETS) and plan["policies"] == list(POLICIES)
    assert plan["training"]["minimum_examples"] == 40 and plan["training"]["lookback_days"] == 1095
    inputs = [plan_path, Path(__file__), ROOT / "test/test_pooled_router.py", ROOT / "scripts/run_regime_router.py",
              ROOT / "fast_trade/ml/regime_router.py", ROOT / "fast_trade/ml/regime_experts.py"]
    inputs += [out / name for name in ("prelaunch_verification.json", "tests.txt", "lint.txt", "development_notes.txt")
               if (out / name).exists()]
    roots = run_roots()
    catalog = None
    schedules = []
    specifications = {}
    for run in dict.fromkeys(roots.values()):
        specifications[str(run)] = yaml.safe_load((run / "experiment.yml").read_text())
        inputs.extend(run / name for name in ("experiment.yml", "forecast_origins.parquet", "utility_predictions.npy",
                                              "policy_results.csv", "episode_results.parquet"))
    for symbol in ASSETS:
        run = roots[symbol]
        spec = specifications[str(run)]
        assert spec["seed"] == SEED and tuple(spec["horizons"]) == HORIZONS
        assert spec["routing"]["minimum_examples"] == 40 and spec["routing"]["lookback_days"] == 1095
        with (run / "cache" / f"{symbol}_bank.pickle").open("rb") as source:
            bundle = pickle.load(source)
        bank = bundle["bank"]
        this_catalog = (tuple(bank.names), tuple(bundle["raw_columns"]))
        if catalog is None:
            catalog = this_catalog
        assert this_catalog == catalog and len(catalog[0]) == 50 and len(catalog[1]) == 25
        assert np.all(np.diff(bank.dates.astype("datetime64[D]").astype(np.int64)) == 1)
        inputs.append(run / "cache" / f"{symbol}_bank.pickle")
        for h in HORIZONS:
            assert len(spec["frozen_offsets"][h]) == 5
            for scenario in spec["cost_scenarios"]:
                inputs.append(run / "cache" / f"{symbol}_{h}_{scenario}.npy")
            for offset_id, offset in enumerate(spec["frozen_offsets"][h]):
                starts = adapter.window_starts(bank.dates, h, offset, spec["evaluation_start"], spec["stop_exclusive"])
                assert len(starts)
                schedules.append({"symbol": symbol, "horizon": h, "offset_id": offset_id,
                                  "offset_days": offset, "starts": starts.tolist(),
                                  "days": bank.dates[starts].astype("datetime64[D]").astype(np.int64).tolist(),
                                  "source_run": str(run)})
    import sklearn
    manifest = {"frozen_at_utc": utc_now(), "out": str(out), "workers": workers, "plan": plan,
                "source_and_data_hashes": {str(p): digest(p) for p in dict.fromkeys(inputs)},
                "raw_features": list(catalog[1]), "expert_names": list(catalog[0]),
                "source_specifications": specifications, "schedules": schedules,
                "versions": {"numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__},
                "outcome_scoring_started": False, "historical_prices_previously_inspected": True}
    write_json(out / "manifest.json", manifest)
    return manifest


def reproduction_check(out, records, predictions):
    errors, maximum = [], 0.
    choices = choose_expert(predictions[:, 0])
    lookup = {(r["symbol"], r["horizon"], r["start"]): i for i, r in enumerate(records)}
    compared = 0
    for run in dict.fromkeys(run_roots().values()):
        reference_records = pl.read_parquet(run / "forecast_origins.parquet").to_dicts()
        reference = np.load(run / "utility_predictions.npy", mmap_mode="r")
        spec = yaml.safe_load((run / "experiment.yml").read_text())
        column = spec["routing"]["methods"].index("trees_raw")
        for j, record in enumerate(reference_records):
            key = record["symbol"], record["horizon"], record["start"]
            if key not in lookup:
                errors.append({"key": key, "error": "missing_forecast"})
                continue
            i = lookup[key]
            expected = reference[j, column]
            delta = float(np.max(np.abs(expected - predictions[i, 0])))
            maximum = max(maximum, delta)
            if (not np.allclose(expected, predictions[i, 0], atol=1e-12, rtol=1e-12)
                    or choices[i] != choose_expert(expected[None])[0]):
                errors.append({"key": key, "maximum_absolute_error": delta})
            compared += 1
    result = {"passed": not errors and compared == len(records), "forecasts_compared": compared,
              "max_absolute_utility_prediction_error": maximum, "errors": errors}
    write_json(out / "same_asset_reproduction.json", result)
    return result


def paired_intervals(episodes, seed=SEED):
    adapter = original_module()
    rows = []
    base = episodes.filter(pl.col("scenario") == "base")
    for symbol in ASSETS:
        for h in HORIZONS:
            for offset in range(5):
                group = base.filter((pl.col("symbol") == symbol) & (pl.col("horizon") == h) &
                                    (pl.col("offset_id") == offset))
                reference = group.filter(pl.col("policy") == POLICIES[0]).sort("start_date")
                keys = ["start_index", "start_date"]
                assert len(reference) and not reference.select(keys).is_duplicated().any()
                for policy in POLICIES[1:]:
                    other = group.filter(pl.col("policy") == policy).sort("start_date")
                    assert reference.select(keys).equals(other.select(keys))
                    differences = other["utility"].to_numpy() - reference["utility"].to_numpy()
                    mean, low, high = adapter.block_interval(differences, seed)
                    rows.append({"symbol": symbol, "horizon": h, "offset_id": offset, "policy": policy,
                                 "reference": POLICIES[0], "episodes": len(reference), "mean_utility_difference": mean,
                                 "lower_95": low, "upper_95": high, "block_episodes": 3, "bootstrap_draws": 10000})
    return pl.DataFrame(rows)


def run(args):
    begun = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(out / "numba_cache")
    manifest = prepare_manifest(out, args.workers)
    print("Frozen manifest " + digest(out / "manifest.json") + " before new outcome scoring", flush=True)
    grouped = {}
    for schedule in manifest["schedules"]:
        for start, day in zip(schedule["starts"], schedule["days"]):
            grouped.setdefault((schedule["horizon"], day), set()).add((schedule["symbol"], start))
    jobs = [(h, day, sorted(targets, key=lambda x: ASSETS.index(x[0]))) for (h, day), targets in sorted(grouped.items())]
    all_records = []
    phase = time.perf_counter()
    with (out / "forecast_checkpoints.jsonl").open("x") as checkpoint:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(manifest,)) as pool:
            futures = [pool.submit(forecast_job, job) for job in jobs]
            for n, future in enumerate(as_completed(futures), 1):
                records, estimated = future.result()
                all_records.extend(records)
                checkpoint.write(json.dumps({"records": records,
                                             "predictions": [{"symbol": s, "start": start,
                                                              "horizon": records[0]["horizon"], "values": v.tolist()}
                                                             for s, start, v in estimated]}) + "\n")
                checkpoint.flush()
                if n % 100 == 0 or n == len(jobs):
                    print(f"Date/horizon model groups {n}/{len(jobs)}", flush=True)
    routing_seconds = time.perf_counter() - phase
    # Match each forecast to its metadata via the records created by its date-group job.
    keys = sorted({(r["symbol"], r["horizon"], r["start"]) for r in all_records})
    # Checkpoint carries the horizon explicitly, avoiding ambiguous equal row indices across horizons.
    predicted = {}
    for line in (out / "forecast_checkpoints.jsonl").read_text().splitlines():
        for item in json.loads(line)["predictions"]:
            predicted[item["symbol"], item["horizon"], item["start"]] = np.asarray(item["values"])
    assert set(predicted) == set(keys)
    predictions = np.stack([predicted[k] for k in keys])
    metadata = [{"symbol": s, "horizon": h, "start": start} for s, h, start in keys]
    pl.DataFrame(all_records).sort("symbol", "horizon", "start", "policy").write_parquet(out / "forecasts.parquet")
    np.save(out / "predictions.npy", predictions)
    decisions = {k: choose_expert(values) for k, values in zip(keys, predictions)}
    choices = [{**m, "policy": policy, "expert_id": int(decisions[k][j])}
               for k, m in zip(keys, metadata) for j, policy in enumerate(POLICIES)]
    pl.DataFrame(choices).write_parquet(out / "choices.parquet")
    parity = reproduction_check(out, metadata, predictions)
    write_json(out / "choices_frozen.json", {"frozen_at_utc": utc_now(), "manifest_sha256": digest(out / "manifest.json"),
               "choices_sha256": digest(out / "choices.parquet"), "predictions_sha256": digest(out / "predictions.npy"),
               "forecasts_sha256": digest(out / "forecasts.parquet"), "same_asset_reproduction": parity,
               "lower_stress_reuse_same_choices": True})
    if not parity["passed"]:
        raise RuntimeError("Same-asset reproduction gate failed; no new outcome replay performed")
    eval_jobs = []
    for schedule in manifest["schedules"]:
        s, h = schedule["symbol"], schedule["horizon"]
        subset = {start: decisions[s, h, start] for start in schedule["starts"]}
        spec = manifest["source_specifications"][schedule["source_run"]]
        eval_jobs.append((s, h, schedule["offset_id"], schedule["offset_days"], subset, spec))
    summaries, episodes, nav = [], [], []
    phase = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=initialize_worker,
                             initargs=(manifest,)) as pool:
        for n, (a, b, c) in enumerate(pool.map(eval_job, eval_jobs), 1):
            summaries.extend(a)
            episodes.extend(b)
            nav.extend(c)
            if n % 21 == 0:
                print(f"Audited schedule replays {n}/{len(eval_jobs)}", flush=True)
    replay_seconds = time.perf_counter() - phase
    policy_frame = pl.DataFrame(summaries).sort("symbol", "horizon", "offset_id", "scenario", "policy")
    episode_frame = pl.DataFrame(episodes)
    policy_frame.write_csv(out / "policy_results.csv")
    episode_frame.write_parquet(out / "episode_results.parquet")
    pl.DataFrame(nav).write_parquet(out / "daily_nav.parquet")
    intervals = paired_intervals(episode_frame)
    intervals.write_csv(out / "paired_intervals.csv")
    # Same-asset realized values must also reproduce the saved original policy CSVs.
    for source in dict.fromkeys(run_roots().values()):
        original = pl.read_csv(source / "policy_results.csv").filter(pl.col("policy") == "trees_raw")
        for r in original.iter_rows(named=True):
            current = policy_frame.filter(
                (pl.col("symbol") == r["symbol"]) & (pl.col("horizon") == r["horizon"]) &
                (pl.col("offset_id") == r["offset_id"]) & (pl.col("scenario") == r["scenario"]) &
                (pl.col("policy") == POLICIES[0])).row(0, named=True)
            assert np.allclose([current[k] for k in ("net_return_pct", "max_drawdown_pct", "final_equity")],
                               [r[k] for k in ("net_return_pct", "max_drawdown_pct", "final_equity")],
                               rtol=1e-10, atol=1e-10)
    changed = [name for name, value in manifest["source_and_data_hashes"].items() if digest(name) != value]
    assert not changed, changed
    primary = policy_frame.filter((pl.col("symbol") == "LINK") & (pl.col("horizon") == 60) &
                                  (pl.col("offset_id") == 0) & (pl.col("scenario") == "base") &
                                  pl.col("policy").is_in(POLICIES))
    primary_intervals = intervals.filter((pl.col("symbol") == "LINK") & (pl.col("horizon") == 60) &
                                         (pl.col("offset_id") == 0))
    failures = [r for r in all_records if r["status"] != "fitted"]
    summary = {"status": "complete", "completed_at_utc": utc_now(), "forecasts": len(keys),
               "policy_forecasts": len(all_records), "date_horizon_groups": len(jobs), "workers": args.workers,
               "routing_seconds": routing_seconds, "replay_seconds": replay_seconds,
               "total_seconds": time.perf_counter() - begun, "policy_result_rows": len(policy_frame),
               "episode_result_rows": len(episode_frame), "same_asset_reproduction": parity,
               "same_asset_realized_policy_rows_reproduced": 315, "failed_or_fallback_predictions": len(failures),
               "failure_counts": pl.DataFrame(all_records).group_by("policy", "status").len().to_dicts(),
               "primary_LINK": primary.to_dicts(), "primary_paired_intervals": primary_intervals.to_dicts(),
               "source_and_data_unchanged": not changed,
               "interpretation": ("Retrospective shared-structure diagnostic on already inspected history. "
                                  "No model adoption, new holdout, or prospective alpha claim.")}
    write_json(out / "summary.json", summary)
    write_json(out / "failures.json", failures)
    report = ["Pooled raw utility-router diagnostic — retrospective development only", "",
              "Same-asset predictions and paths reproduce prior trees_raw. No HMM or asset identity enters models.",
              f"{len(keys)} origins; {len(all_records)} policy forecasts; {len(failures)} failures/cash fallbacks.",
              "", "Primary LINK60/offset0/base cumulative results:"]
    for r in primary.to_dicts():
        report.append(f"{r['policy']}: return {r['net_return_pct']:.3f}%, drawdown {r['max_drawdown_pct']:.3f}%")
    for r in primary_intervals.to_dicts():
        report.append(f"{r['policy']} minus same-asset mean episode utility {r['mean_utility_difference']:.6f}; "
                      f"descriptive95% block interval [{r['lower_95']:.6f},{r['upper_95']:.6f}]")
    report += ["", "All assets/horizons/offsets/costs: policy_results.csv; base intervals: paired_intervals.csv.",
               "Shared history, overlapping weekly labels, schedules and correlated donors create dependence. "
               "Pooling changes sample count and minimum leaf size; this is not sample-count-matched causal attribution.",
               "Original HMM-era eligibility masks are retained for raw-model fairness. "
               "Training uses UTC dates; all labels mature before their forecast open.",
               "Positive results remain retrospective leads. Do not tune donors/costs/methods from these outcomes. "
               "Freeze a separate timely protocol for any follow-up."]
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    hashes = {p.name: digest(p) for p in sorted(out.iterdir())
              if p.is_file() and p.name != "artifact_hashes.json"}
    write_json(out / "artifact_hashes.json", hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("workers must be1..12")
    run(args)


if __name__ == "__main__":
    main()
