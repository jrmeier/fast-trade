"""Frozen rolling portfolio research: preparation, supervision and local reporting."""
from __future__ import annotations

import argparse
import calendar
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import fields
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import time

for _name in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402

from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("BTC", "ETH", "LTC", "BCH", "ETC", "LINK", "XLM")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value, replace=True):
    """Atomic durable JSON publication; refuse to overwrite immutable artifacts."""
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)
    else:
        os.link(temporary, path)
        temporary.unlink()
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def shift_months(day, months):
    ordinal = day.year * 12 + day.month - 1 + months
    year, month = divmod(ordinal, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def origin_windows(dates, first="2024-01-01", spacing=30):
    """One computation day; five fitness folds and one untouched inner fold."""
    result = []
    origin = date.fromisoformat(first)
    last = date.fromisoformat(str(dates[-1]))
    while origin <= last:
        cutoff = origin - timedelta(days=1)
        boundaries = [shift_months(cutoff, -36 + 6 * k) for k in range(7)]
        indexes = [int(np.searchsorted(dates, np.datetime64(d))) for d in boundaries]
        if np.datetime64(boundaries[0]) < dates[0] or indexes[-1] >= len(dates):
            raise ValueError("Insufficient panel for frozen chronology")
        result.append(dict(origin=origin.isoformat(), cutoff_exclusive=cutoff.isoformat(),
                           training_dates=[d.isoformat() for d in boundaries],
                           fitness_folds=[[indexes[k], indexes[k + 1]] for k in range(5)],
                           inner_bounds=indexes[5:7], panel_stop=indexes[-1]))
        origin += timedelta(days=spacing)
    return result


def slice_panel(panel, start=0, stop=None):
    """Copy every time array so no worker holds future bars through an array base."""
    values = {}
    for field in fields(panel):
        value = getattr(panel, field.name)
        values[field.name] = value[start:stop].copy() if isinstance(value, np.ndarray) else value
    return type(panel)(**values)


def prepare_data(out, inputs, fingerprints):
    from fast_trade.ml.adaptive_portfolio import build_panel

    out.mkdir(parents=True, exist_ok=True)
    reference = yaml.safe_load(fingerprints.read_text())["data"]
    frames, pins, audits = {}, {str(fingerprints.resolve()): sha(fingerprints)}, []
    for symbol in ASSETS:
        path = (inputs / f"{symbol}.parquet").resolve()
        digest = sha(path)
        if reference.get(symbol) != digest:
            raise ValueError(f"Trusted archive identity changed: {symbol}")
        pins[str(path)] = digest
        frame = pl.read_parquet(path)
        dates = frame["date"].to_numpy().astype("datetime64[D]")
        values = frame.select("open", "high", "low", "close", "volume").to_numpy()
        if (len(dates) != len(np.unique(dates)) or not np.all(np.diff(dates) == np.timedelta64(1, "D"))
                or not np.isfinite(values).all() or (values <= 0).any()
                or (values[:, 1] < np.maximum(values[:, 0], values[:, 3])).any()
                or (values[:, 2] > np.minimum(values[:, 0], values[:, 3])).any()):
            raise ValueError(f"Invalid dense daily OHLCV archive: {symbol}")
        frames[symbol] = frame
        audits.append(dict(asset=symbol, rows=len(frame), first=str(dates[0]), last=str(dates[-1]),
                           positive_finite_ohlcv=True, duplicate_dates=0, missing_dates=0))
    panel = build_panel(frames)
    start = int(np.searchsorted(panel.dates, np.datetime64("2020-01-01")))
    panel = slice_panel(panel, start)
    if (tuple(panel.assets) != ASSETS or len(panel.dates) != 2488
            or str(panel.dates[-1]) != "2026-10-23"):
        raise ValueError("Unexpected aligned source coverage")
    full_path = out / "panel.pickle"
    with full_path.open("xb") as stream:
        pickle.dump(panel, stream, protocol=5)
    windows = origin_windows(panel.dates)
    (out / "panels").mkdir(exist_ok=True)
    for window in windows:
        path = out / "panels" / f"{window['origin']}.pickle"
        with path.open("xb") as stream:
            pickle.dump(slice_panel(panel, stop=window["panel_stop"]), stream, protocol=5)
        window.update(panel_path=str(path.resolve()), panel_sha256=sha(path))
    audit = dict(at_utc=now(), assets=list(ASSETS), input_hashes=pins, source_audits=audits,
                 rows=len(panel.dates), first=str(panel.dates[0]), last=str(panel.dates[-1]),
                 panel_path=str(full_path.resolve()), panel_sha256=sha(full_path), windows=windows,
                 limitation="Previously selected surviving/available seven-asset universe; historical prices reused.")
    write_json(out / "data_manifest.json", audit, replace=False)
    return audit


def verify_pins(manifest):
    for path, expected in manifest["pins"].items():
        if sha(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")


def freeze(config, out):
    """Freeze complete source, methodology and workload before full search."""
    import pygad

    spec = yaml.safe_load(Path(config).read_text())
    data = json.loads((out / "data_manifest.json").read_text())
    if (tuple(spec["assets"]) != ASSETS or len(spec["seeds"]) != len(set(spec["seeds"]))
            or spec["chronology"]["first_deployment"] != data["windows"][0]["origin"]):
        raise ValueError("Plan universe, seed or chronology mismatch")
    if (spec["runtime"]["workers"] != spec["search"]["workers"]
            or not 1 <= spec["runtime"]["workers"] <= 16
            or spec["evaluation"]["cadences"] != [30, 60, 90]
            or spec["chronology"]["origin_spacing_days"] != 30
            or spec["chronology"]["training_months"] != 36
            or spec["chronology"]["inner_selection_months"] != 6
            or spec["chronology"]["computation_gap_days"] != 1):
        raise ValueError("Plan differs from implemented frozen protocol")
    source_paths = [Path(config).resolve(), Path(__file__).resolve(), out / "data_manifest.json",
                    ROOT / "scripts/run_adaptive_search.py", ROOT / "fast_trade/ml/adaptive_portfolio.py",
                    ROOT / "fast_trade/ml/regime_experts.py", ROOT / "scripts/run_portfolio_momentum.py",
                    ROOT / "scripts/run_pygad_large.py", ROOT / "scripts/run_pygad_pilot.py",
                    ROOT / "fast_trade/ml/exotic_search.py", ROOT / "fast_trade/ml/parameter_sweep.py",
                    ROOT / "fast_trade/finta.py",
                    ROOT / "test/test_adaptive_portfolio.py", ROOT / "test/test_adaptive_search.py",
                    ROOT / "test/test_adaptive_campaign.py"]
    if (out / "implementation_contract.md").is_file():
        source_paths.append(out / "implementation_contract.md")
    source_paths += list(sorted(Path(pygad.__file__).parent.rglob("*.py")))
    pins = {str(p): sha(p) for p in source_paths}
    pins.update(data["input_hashes"])
    pins[data["panel_path"]] = data["panel_sha256"]
    pins.update({w["panel_path"]: w["panel_sha256"] for w in data["windows"]})
    manifest = dict(schema_version=1, prepared_utc=now(), spec=spec, data=data, pins=pins,
                    versions=dict(pygad=pygad.__version__, numpy=np.__version__, polars=pl.__version__),
                    source_policy="No mutation of pinned files; no automatic trading or promotion.")
    write_json(out / "prepared.json", manifest, replace=False)
    return manifest


def initialize_worker(event):
    global STOP
    STOP = event
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: event.set())


def job_spec(manifest, window):
    spec = dict(manifest["spec"]["search"])
    spec.update(training_folds=window["fitness_folds"], inner_bounds=window["inner_bounds"])
    return spec


def worker(job):
    from scripts.run_adaptive_search import run_pair
    from threadpoolctl import threadpool_info

    out_string, window, seed = job
    out = Path(out_string)
    manifest = json.loads((out / "prepared.json").read_text())
    verify_pins(manifest)
    if pl.thread_pool_size() != 1 or any(p["num_threads"] != 1 for p in threadpool_info()):
        raise ValueError("Worker thread oversubscription")
    panel = pickle.loads(Path(window["panel_path"]).read_bytes())
    if len(panel.dates) != window["panel_stop"] or panel.dates[-1] >= np.datetime64(window["cutoff_exclusive"]):
        raise ValueError("Worker panel exposes bars past its cutoff")
    identity = dict(prepared_sha256=sha(out / "prepared.json"), origin=window["origin"], seed=seed,
                    panel_sha256=window["panel_sha256"], checkpoint_schema=1)
    result = run_pair(out / "jobs" / f"{window['origin']}_{seed}", identity, panel,
                      job_spec(manifest, window), seed, stop=STOP)
    return dict(origin=window["origin"], seed=seed, result=result)


def process_usage():
    process = psutil.Process()
    rss, cpus = 0, 0.
    for item in [process, *process.children(recursive=True)]:
        try:
            rss += item.memory_info().rss
            times = item.cpu_times()
            cpus += times.user + times.system
        except psutil.NoSuchProcess:
            pass
    return rss, cpus


def run(out):
    """Durable supervised worker pool; financial replay requires every pair complete."""
    manifest = json.loads((out / "prepared.json").read_text())
    verify_pins(manifest)
    runtime = manifest["spec"]["runtime"]
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "selected.json").exists():
            return evaluate(out)
        ctx = mp.get_context("spawn")
        event = ctx.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: event.set())
        os.nice(5)
        jobs = [(str(out), w, s) for w in manifest["data"]["windows"] for s in manifest["spec"]["seeds"]]
        queued = iter(jobs)
        began, started = time.monotonic(), now()
        results, errors, peak, reason = [], [], 0, None
        with ProcessPoolExecutor(max_workers=runtime["workers"], mp_context=ctx,
                                 initializer=initialize_worker, initargs=(event,)) as pool:
            pending = {}

            def fill():
                while len(pending) < runtime["workers"] and not event.is_set():
                    job = next(queued, None)
                    if job is None:
                        break
                    pending[pool.submit(worker, job)] = job

            fill()
            while pending:
                done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    job = pending.pop(future)
                    try:
                        result = future.result()
                        results.append(result)
                        if result["result"]["status"] != "completed":
                            reason = "worker_paused_or_uncertain"
                            event.set()
                    except Exception as exc:
                        errors.append(dict(origin=job[1]["origin"], seed=job[2], error=f"{type(exc).__name__}: {exc}"))
                        reason = "worker_failure"
                        event.set()
                rss, cpu = process_usage()
                peak = max(peak, rss)
                available = psutil.virtual_memory().available
                free_disk = psutil.disk_usage(out).free
                elapsed = time.monotonic() - began
                if elapsed >= runtime["wall_seconds"]:
                    reason = reason or "wall_budget"
                    event.set()
                if rss > runtime["memory_budget_bytes"] or available < runtime["minimum_available_bytes"]:
                    reason = reason or "memory_budget"
                    event.set()
                if free_disk < runtime["minimum_disk_free_bytes"]:
                    reason = reason or "disk_reserve"
                    event.set()
                if event.is_set():
                    reason = reason or "external_stop"
                fill()
                write_json(out / "status.json", dict(status="stopping_at_checkpoint" if event.is_set() else "running",
                           at_utc=now(), started_utc=started, pid=os.getpid(), completed_jobs=sum(
                               r["result"]["status"] == "completed" for r in results),
                           total_jobs=len(jobs), active_jobs=len(pending), elapsed_seconds=elapsed,
                           sampled_process_sum_rss_bytes=rss, peak_sampled_process_sum_rss_bytes=peak,
                           live_process_cpu_seconds=cpu, available_memory_bytes=available,
                           free_disk_bytes=free_disk, stop_reason=reason, errors=errors))
        if errors or len(results) != len(jobs) or any(r["result"]["status"] != "completed" for r in results):
            status = dict(status="paused_or_failed_requires_review", at_utc=now(), stop_reason=reason,
                          completed_jobs=sum(r["result"]["status"] == "completed" for r in results),
                          total_jobs=len(jobs), errors=errors, financial_evaluation_performed=False)
            write_json(out / "status.json", status)
            return status
        verify_pins(manifest)
        results.sort(key=lambda r: (r["origin"], r["seed"]))
        selected = dict(prepared_sha256=sha(out / "prepared.json"), frozen_utc=now(),
                        results=results, financial_evaluation_performed=False,
                        search_wall_seconds=time.monotonic() - began,
                        peak_sampled_process_sum_rss_bytes=peak)
        write_json(out / "selected.json", selected, replace=False)
        write_json(out / "status.json", dict(status="evaluating_frozen_selections", at_utc=now(),
                                             completed_jobs=len(jobs), total_jobs=len(jobs)))
        return evaluate(out)


def schedule(panel, selections, method, seed, cadence, perturb=None):
    """The new policy is known at S-1 close, for execution at S open."""
    from fast_trade.ml.adaptive_portfolio import GENE_SIZES, canonical_genes

    chosen = sorted((r for r in selections if r["seed"] == seed), key=lambda r: r["origin"])
    chosen = chosen[::cadence // 30]
    if not chosen:
        raise ValueError("Missing origin selections")
    genes = np.asarray([r["result"]["winners"][method]["genes"] for r in chosen], dtype=np.int64)
    if perturb is not None:
        gene, delta = perturb
        genes[:, gene] = np.clip(genes[:, gene] + delta, 0, GENE_SIZES[gene] - 1)
        genes = canonical_genes(genes)
    mapping = np.full(len(panel.dates), -1, dtype=np.int64)
    for index, record in enumerate(chosen):
        start = int(np.searchsorted(panel.dates, np.datetime64(record["origin"]))) - 1
        if start < 0:
            raise ValueError("Policy decision precedes panel")
        mapping[start:] = index
    return genes, mapping


def control_path(panel, policy, start, stop, fee, slip, delay=0):
    """Independent reference ledger, with the same physical marks and cost model."""
    from scripts.run_portfolio_momentum import rebalance, target_weights

    quantity = np.zeros(len(panel.assets))
    cash, turnover, costs, fills = 1., 0., 0., 0
    marks, exposure, nav = [1.], [], []
    for day in range(start, stop):
        before = cash + np.dot(quantity, panel.opens[day])
        marks.append(before)
        intended_day = day - delay
        monthly = intended_day >= start and str(panel.dates[intended_day])[-2:] == "01"
        if intended_day == start or (policy.get("cadence") == "monthly" and monthly):
            # target_weights expects execution index and uses its previous completed close.
            weights = target_weights(policy, panel.closes, intended_day)
            previous = quantity.copy()
            cash, quantity, traded, paid = rebalance(cash, quantity, panel.opens[day], weights, fee, slip)
            fills += int(np.count_nonzero(np.abs(quantity - previous) * panel.opens[day] > 1e-12))
            turnover += traded
            costs += paid
        marks.append(cash + np.dot(quantity, panel.opens[day]))
        gross = np.dot(quantity, panel.closes[day])
        close = cash + gross
        exposure.append(gross / close)
        marks.append(close)
        if day == stop - 1:
            proceeds = gross * (1 - fee) * (1 - slip)
            cash += proceeds
            costs += gross - proceeds
            turnover += gross
            fills += int(np.count_nonzero(quantity))
            quantity[:] = 0
        marks.append(cash + np.dot(quantity, panel.closes[day]))
        nav.append(marks[-1])
    marks = np.asarray(marks)
    if not np.isfinite(marks).all() or np.any(marks <= 0):
        raise ValueError("Invalid reference ledger")
    drawdown = float(np.max(1 - marks / np.maximum.accumulate(marks)))
    final = float(marks[-1])
    return dict(final_equity=final, return_pct=100 * (final - 1), max_drawdown_pct=100 * drawdown,
                utility=float(np.log(final) - .5 * drawdown), turnover=float(turnover), cost=float(costs),
                transaction_count=fills, average_exposure=float(np.mean(exposure))), nav


def compact_metrics(result):
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in result.items()
            if k != "path" and np.isscalar(v)}


def evaluate(out):
    """Score only the globally frozen policies; all robustness cases are predeclared."""
    from fast_trade.ml.adaptive_portfolio import simulate_path

    manifest = json.loads((out / "prepared.json").read_text())
    verify_pins(manifest)
    selected_path = out / "selected.json"
    selection = json.loads(selected_path.read_text())
    if selection["prepared_sha256"] != sha(out / "prepared.json"):
        raise ValueError("Selection identity differs from frozen plan")
    expected = {(w["origin"], s) for w in manifest["data"]["windows"] for s in manifest["spec"]["seeds"]}
    actual = [(r["origin"], r["seed"]) for r in selection["results"]]
    if (len(actual) != len(expected) or set(actual) != expected
            or any(r["result"]["status"] != "completed" for r in selection["results"])):
        raise ValueError("Incomplete or duplicated global selection")
    if (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
        if summary["selected_sha256"] != sha(selected_path):
            raise ValueError("Completed result identity mismatch")
        for name, digest in summary["outputs"].items():
            if sha(out / name) != digest:
                raise ValueError("Completed output identity mismatch")
        write_report(out, summary)
        write_json(out / "status.json", summary)
        return summary
    panel = pickle.loads(Path(manifest["data"]["panel_path"]).read_bytes())
    spec = manifest["spec"]
    first = manifest["data"]["windows"][0]["origin"]
    start, stop = int(np.searchsorted(panel.dates, np.datetime64(first))), len(panel.dates)
    rows, paths = [], []
    for seed in spec["seeds"]:
        for method in ("ga", "random"):
            for cadence in spec["evaluation"]["cadences"]:
                genes, mapping = schedule(panel, selection["results"], method, seed, cadence)
                for scenario, parameters in spec["evaluation"]["scenarios"].items():
                    primary = cadence == 30 and scenario == "base"
                    result = simulate_path(panel, genes, mapping, start, stop, **parameters, return_path=primary)
                    rows.append(dict(method=method, seed=seed, cadence=cadence, scenario=scenario,
                                     diagnostic="schedule", **compact_metrics(result)))
                    if primary:
                        paths.extend(dict(date=str(panel.dates[start + i]), method=method, seed=seed, equity=float(v))
                                     for i, v in enumerate(result["path"]["nav"]))
            base = spec["evaluation"]["scenarios"]["base"]
            genes, mapping = schedule(panel, selection["results"], method, seed, 30)
            for excluded in range(len(panel.assets)):
                mask = np.ones(len(panel.assets), dtype=bool)
                mask[excluded] = False
                result = simulate_path(panel, genes, mapping, start, stop, **base, asset_mask=mask)
                rows.append(dict(method=method, seed=seed, cadence=30, scenario="base",
                                 diagnostic=f"without_{panel.assets[excluded]}", **compact_metrics(result)))
            for gene in spec["evaluation"]["neighbor_genes"]:
                for delta in (-1, 1):
                    mutated, mapping = schedule(panel, selection["results"], method, seed, 30, (gene, delta))
                    result = simulate_path(panel, mutated, mapping, start, stop, **base)
                    rows.append(dict(method=method, seed=seed, cadence=30, scenario="base",
                                     diagnostic=f"gene{gene}_{delta:+d}", **compact_metrics(result)))
    controls = [dict(name="cash", kind="cash"), dict(name="equal_initial", kind="initial"),
                dict(name="equal_monthly", kind="equal", cadence="monthly"),
                dict(name="momentum_monthly_60_top3_positive", kind="momentum", cadence="monthly",
                     lookback=60, slots=3, positive=True)]
    controls += [dict(name=f"hold_{asset}", kind="hold", asset=i) for i, asset in enumerate(panel.assets)]
    for policy in controls:
        for scenario, parameters in spec["evaluation"]["scenarios"].items():
            result, nav = control_path(panel, policy, start, stop, **parameters)
            rows.append(dict(method=policy["name"], seed=-1, cadence=0, scenario=scenario,
                             diagnostic="control", **result))
            if scenario == "base":
                paths.extend(dict(date=str(panel.dates[start + i]), method=policy["name"], seed=-1, equity=float(v))
                             for i, v in enumerate(nav))
    verify_pins(manifest)
    frame = pl.DataFrame(rows)
    frame.write_csv(out / "results.csv")
    pl.DataFrame(paths).write_parquet(out / "daily_paths.parquet")
    primary = [r for r in rows if r["cadence"] == 30 and r["scenario"] == "base" and r["diagnostic"] == "schedule"]
    benchmark = {r["method"]: r for r in rows if r["diagnostic"] == "control" and r["scenario"] == "base"}
    paired = []
    for seed in spec["seeds"]:
        by_method = {r["method"]: r for r in primary if r["seed"] == seed}
        paired.append(dict(seed=seed, ga_utility=by_method["ga"]["utility"],
                           random_utility=by_method["random"]["utility"],
                           difference=by_method["ga"]["utility"] - by_method["random"]["utility"]))
    methods = {}
    for method in ("ga", "random"):
        subset = [r for r in primary if r["method"] == method]
        methods[method] = dict(median_return_pct=float(np.median([r["return_pct"] for r in subset])),
                               median_drawdown_pct=float(np.median([r["max_drawdown_pct"] for r in subset])),
                               median_utility=float(np.median([r["utility"] for r in subset])),
                               positive_returns=sum(r["return_pct"] > 0 for r in subset),
                               beats_simple_momentum=sum(r["utility"] > benchmark[
                                   "momentum_monthly_60_top3_positive"]["utility"] for r in subset))
    summary = dict(status="completed", completed_utc=now(), prepared_sha256=sha(out / "prepared.json"),
                   selected_sha256=sha(selected_path), evaluation_first=first, evaluation_last=str(panel.dates[-1]),
                   result_rows=len(rows), primary=methods, primary_pairs=paired, controls=list(benchmark.values()),
                   mean_paired_utility_difference=float(np.mean([r["difference"] for r in paired])),
                   ga_beats_random_seeds=sum(r["difference"] > 0 for r in paired), seeds=len(spec["seeds"]),
                   search_wall_seconds=selection["search_wall_seconds"],
                   peak_sampled_process_sum_rss_bytes=selection["peak_sampled_process_sum_rss_bytes"],
                   outputs={name: sha(out / name) for name in ("results.csv", "daily_paths.parquet")},
                   limitations=spec["limitations"], automatic_promotion=False)
    write_json(out / "summary.json", summary, replace=False)
    write_report(out, summary)
    write_json(out / "status.json", summary)
    return summary


def write_report(out, summary):
    import html

    body = "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
    body += "<title>Adaptive portfolio overnight results</title><style>body{font:17px system-ui;max-width:1100px;"
    body += "margin:40px auto;padding:20px}td,th{padding:10px;text-align:right}table{border-collapse:collapse}"
    body += "tr{border-bottom:1px solid #bbb}</style><h1>Adaptive portfolio overnight results</h1>"
    body += "<p>Completed " + html.escape(summary["completed_utc"])
    body += ". Retrospective research; no automatic promotion.</p>"
    body += "<p>All origin selections were frozen before this continuous portfolio replay. Primary: 30-day refits, "
    body += "base costs. Each seed reuses the same market history; seeds are optimizer replicates, "
    body += "not independent financial samples.</p>"
    body += "<table><tr><th>Method</th><th>Median return</th><th>Median drawdown</th><th>Median utility</th></tr>"
    for method, row in summary["primary"].items():
        body += (f"<tr><td>{method}</td><td>{row['median_return_pct']:+.2f}%</td>"
                 f"<td>{row['median_drawdown_pct']:.2f}%</td><td>{row['median_utility']:.4f}</td></tr>")
    body += "</table><h2>Fixed controls</h2><table>"
    body += "<tr><th>Control</th><th>Return</th><th>Drawdown</th><th>Utility</th></tr>"
    for row in summary["controls"]:
        body += (f"<tr><td>{html.escape(row['method'])}</td><td>{row['return_pct']:+.2f}%</td>"
                 f"<td>{row['max_drawdown_pct']:.2f}%</td><td>{row['utility']:.4f}</td></tr>")
    body += "</table><p>All predeclared stresses, asset exclusions and parameter neighbors are retained in "
    body += "<a href='results.csv'>results.csv</a>. <a href='summary.json'>Machine-readable summary</a>.</p><ul>"
    body += "".join(f"<li>{html.escape(s)}</li>" for s in summary["limitations"]) + "</ul>"
    (out / "report.html").write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-data", "freeze", "run", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "research/campaigns/adaptive_overnight_example.yml")
    parser.add_argument("--inputs", type=Path, default=archive_root() / "daily")
    parser.add_argument("--fingerprints", type=Path, default=ROOT / "research/findings/pullback_inputs.yml")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "prepare-data":
        value = prepare_data(out, args.inputs, args.fingerprints)
        print(json.dumps(dict(rows=value["rows"], origins=len(value["windows"]))))
    elif args.command == "freeze":
        freeze(args.config, out)
        print(json.dumps(dict(prepared_sha256=sha(out / "prepared.json"))))
    else:
        try:
            value = run(out) if args.command == "run" else evaluate(out)
        except Exception as exc:
            write_json(out / "status.json", dict(status="failed_requires_review", at_utc=now(),
                                                 error=f"{type(exc).__name__}: {exc}",
                                                 selections_frozen=(out / "selected.json").exists()))
            raise
        print(json.dumps(value))


if __name__ == "__main__":
    main()
