#!/usr/bin/env python
"""Bounded rolling allocation search; inner selection never enters GA fitness."""

from contextlib import contextmanager
from dataclasses import fields
import hashlib
import os
from pathlib import Path
import signal
import sys
import threading
import time

for _key in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_pygad_large as reviewed  # noqa: E402
from fast_trade.ml import adaptive_portfolio as core  # noqa: E402

atomic = reviewed.atomic
encoded = reviewed.encoded
envelope = reviewed.envelope
read_envelope = reviewed.read_envelope
require = reviewed.require
sha = reviewed.sha
log = reviewed.log
save_checkpoint = reviewed.save_checkpoint
load_checkpoint = reviewed.load_checkpoint


def costs(spec):
    value = spec["costs"]
    fee = value["fee"] if "fee" in value else value["fee_rate"]
    slip = value["slip"] if "slip" in value else value["slippage_rate"]
    require(np.isfinite([fee, slip]).all() and 0 <= fee < 1 and 0 <= slip < 1, "Invalid costs")
    return float(fee), float(slip)


def fitness_folds(spec):
    folds = spec.get("fitness_folds", spec.get("training_folds"))
    require(folds is not None, "Missing fitness_folds")
    if "fitness_folds" in spec and "training_folds" in spec:
        require(spec["fitness_folds"] == spec["training_folds"], "Conflicting fitness fold aliases")
    return folds


def validate(panel, spec, seed):
    require(type(seed) is int and 0 <= seed < 2**32, "Invalid seed")
    require(isinstance(panel, core.PortfolioPanel), "Require PortfolioPanel")
    require(reviewed.pygad.__version__ == "3.8.1", "Require installed PyGAD3.8.1")
    folds = np.asarray(fitness_folds(spec))
    bounds = np.asarray(spec["inner_bounds"])
    require(folds.ndim == 2 and folds.shape[1] == 2 and len(folds) and folds.dtype.kind in "iu"
            and bounds.shape == (2,) and bounds.dtype.kind in "iu", "Require integer fitness/inner bounds")
    require((folds[:, 0] >= 0).all() and (folds[:, 1] > folds[:, 0]).all()
            and np.all(folds[1:, 0] == folds[:-1, 1]) and folds[-1, 1] == bounds[0]
            and 0 < bounds[0] < bounds[1] == len(panel.dates),
            "Fitness must end at inner start; panel must end exactly at inner stop")
    g, e = spec["genetic_algorithm"], spec["execution"]
    for name in ("population", "generations", "parents", "selection", "tournament_size", "crossover",
                 "mutation", "mutation_percent_genes", "keep_elitism"):
        require(name in g, f"Missing genetic_algorithm.{name}")
    for name, low, high in (("population", 2, 8192), ("generations", 1, 1000000),
                            ("parents", 1, g["population"]), ("tournament_size", 1, g["population"]),
                            ("keep_elitism", 0, g["population"] - 1)):
        require(type(g[name]) is int and low <= g[name] <= high, f"Invalid {name}")
    require(g["selection"] == "tournament" and g["crossover"] == "uniform" and g["mutation"] == "random"
            and not g.get("seed_with_previous_winners", False) and 0 < g["mutation_percent_genes"] <= 100,
            "Unfrozen GA operators")
    for name, high in (("cache_capacity", 8192), ("elite_capacity", 16), ("checkpoint_every", 1000000),
                       ("batch_size", g["population"])):
        require(name in e and type(e[name]) is int and 1 <= e[name] <= high, f"Invalid execution.{name}")
    for name in ("max_job_seconds", "memory_budget_bytes"):
        require(name in e and np.isfinite(e[name]) and e[name] > 0, f"Invalid execution.{name}")
    workers = spec.get("workers", 1)
    require(type(workers) is int and 1 <= workers <= 16, "Invalid workers")
    costs(spec)


def prefix_panel(panel, stop):
    values = {field.name: getattr(panel, field.name) for field in fields(panel)}
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            values[name] = value[:stop].copy()
    return type(panel)(**values)


def bound_identity(identity, panel, spec, seed):
    hasher = hashlib.sha256()
    for field in fields(panel):
        value = getattr(panel, field.name)
        if isinstance(value, np.ndarray):
            hasher.update(encoded([field.name, value.dtype.str, value.shape]))
            hasher.update(value.tobytes(order="C"))
        else:
            hasher.update(encoded([field.name, value]))
    sources = {str(Path(p).resolve()): sha(p) for p in (__file__, core.__file__, reviewed.__file__)}
    return dict(parent=identity, search_schema=1, seed=seed, source_hashes=sources,
                spec_sha256=hashlib.sha256(encoded(spec)).hexdigest(), panel_arrays_sha256=hasher.hexdigest(),
                pygad_version=reviewed.pygad.__version__)


def verify_identity(identity):
    pins = dict(identity["source_hashes"])
    for key in ("pins", "source_hashes"):
        pins.update(identity["parent"].get(key, {}))
    require(all(sha(p) == expected for p, expected in pins.items()), "Pinned source/data changed")


class Codec:
    sizes = core.GENE_SIZES

    def sample(self, rng, count):
        """Keep latent cash genes for evolution; evaluation/archive canonicalize."""
        require(isinstance(rng, np.random.Generator) and isinstance(count, (int, np.integer))
                and not isinstance(count, (bool, np.bool_)) and count >= 0, "Invalid sampling RNG/count")
        return rng.integers(0, self.sizes, size=(count, len(self.sizes)), dtype=np.int64)


def utilities(metrics, rows, folds):
    metrics = np.asarray(metrics, dtype=float)
    require(metrics.shape == (rows, folds, 4) and np.isfinite(metrics).all(), "Invalid/nonfinite metrics")
    equity, dd, turnover, transactions = (metrics[:, :, i] for i in range(4))
    require((equity > 0).all() and ((dd >= 0) & (dd <= 100 + 1e-8)).all()
            and (turnover >= 0).all() and (transactions >= 0).all()
            and (transactions == np.floor(transactions)).all(), "Invalid physical fitness metrics")
    return np.log(equity) - .5 * dd / 100


class BoundedFitness(reviewed.BoundedFitness):
    """Reviewed LRU/archive mechanics; canonical allocation genes and new metrics."""
    def evaluate(self, genes, cache=True):
        from collections import OrderedDict

        canonical = core.canonical_genes(genes)
        keys = [tuple(map(int, row)) for row in canonical]
        scores, pending = np.empty(len(keys)), OrderedDict()
        self.counts["requests"] += len(keys)
        for i, key in enumerate(keys):
            if cache and key in self.cache:
                entry = self.cache.pop(key)
                self.cache[key] = entry
                scores[i] = entry[0]
                self.counts["cache_hits"] += 1
            elif cache and key in pending:
                pending[key].append(i)
                self.counts["cache_hits"] += 1
            else:
                pending[key if cache else (i, key)] = [i]
        positions = list(pending.values())
        for offset in range(0, len(positions), self.spec["execution"]["batch_size"]):
            batch_positions = positions[offset:offset + self.spec["execution"]["batch_size"]]
            indexes = [p[0] for p in batch_positions]
            if self.progress:
                self.progress(self, "invoked", len(indexes))
            self.counts["evaluator_rows"] += len(indexes)
            self.counts["evaluator_calls"] += 1
            try:
                metrics = self.evaluator(canonical[indexes])
                u = utilities(metrics, len(indexes), len(fitness_folds(self.spec)))
                values = np.median(u, axis=1) - .25 * u.std(axis=1, ddof=0)
                for j, ix in enumerate(indexes):
                    key = keys[ix]
                    record = dict(phenotype=list(key), genes=list(key), score=float(values[j]), feasible=True,
                                  fold_utilities=u[j].tolist(), training_metrics=np.asarray(metrics[j]).tolist())
                    self.merge_elite([record])
                    if cache:
                        self.cache[key] = (float(values[j]), True)
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.capacity:
                            self.cache.popitem(last=False)
                    scores[batch_positions[j]] = values[j]
            except Exception:
                self.counts["failed_rows"] += len(indexes)
                if self.progress:
                    self.progress(self, "failed", len(indexes))
                raise
            if self.progress:
                self.progress(self, "completed", len(indexes))
        return scores


def select_inner(job_dir, identity, state, panel, spec, method, progress):
    path = job_dir / f"inner.{method}.json"
    if path.exists():
        return read_envelope(path, identity)
    archive = state["results"][method]["top16"]
    candidates = list(archive)
    cash = [0] * 40
    extra = not any(r["genes"] == cash for r in archive)
    if extra:
        candidates.append(dict(genes=cash, phenotype=cash, score=0., feasible=True,
                               fold_utilities=[0.] * len(fitness_folds(spec)),
                               training_metrics=[[1., 0., 0., 0.]] * len(fitness_folds(spec)),
                               explicit_cash_baseline=True))
    counts = state["inner_counts"][method]
    progress(None, "inner_invoked", len(candidates))
    counts["evaluator_rows"] += len(candidates)
    counts["evaluator_calls"] += 1
    try:
        metrics = core.evaluate_training(panel, np.array([r["genes"] for r in candidates], dtype=np.int64),
                                         [spec["inner_bounds"]], *costs(spec))
        u = utilities(metrics, len(candidates), 1)[:, 0]
    except Exception:
        counts["failed_rows"] += len(candidates)
        raise
    scored = [dict(record, training_score=record["score"], inner_utility=float(u[i]),
                   inner_metrics=np.asarray(metrics[i, 0]).tolist()) for i, record in enumerate(candidates)]
    selected = min(scored, key=lambda r: (-r["inner_utility"], -r["training_score"], tuple(r["genes"])))
    result = dict(candidates=scored, selected=selected, counts=counts.copy(), explicit_cash_added=extra)
    # A bounded completed head permits recovery without evaluating the inner candidates twice.
    state["pending_inner_result"] = result
    progress(None, "inner_completed", len(candidates))
    try:
        atomic(path, envelope(identity, result), replace=False)
    except Exception as exc:
        if not path.exists():
            raise
        published = read_envelope(path, identity)
        log(job_dir / "progress.jsonl", dict(event="inner_publication_warning", method=method, warning=str(exc)))
        return published
    return result


@contextmanager
def cooperative_stop(stop):
    previous = {}
    if stop is None:
        stop = threading.Event()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_pair(job_dir, identity, panel, spec, seed, stop=None, max_steps=None):
    """No outer access: fitness prefix + one held-back inner window per method."""
    import fcntl
    import resource

    validate(panel, spec, seed)
    identity = bound_identity(identity, panel, spec, seed)
    verify_identity(identity)
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / ".lock").open("a") as lock, cooperative_stop(stop) as stopping:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = job_dir / "final.json"
        if final.exists():
            return read_envelope(final, identity)
        codec = Codec()
        state = load_checkpoint(job_dir, identity)
        if state is None:
            state = reviewed.new_state(codec, spec, seed)
            state["inner_counts"] = {
                m: dict(evaluator_rows=0, evaluator_calls=0, failed_rows=0) for m in ("ga", "random")}
            state["uncertain_inner_rows"] = dict(ga=0, random=0)
        train = prefix_panel(panel, int(spec["inner_bounds"][0]))

        def evaluator(genes):
            return core.evaluate_training(train, genes, fitness_folds(spec), *costs(spec))

        def monitor(current, event, rows):
            method = state["phase"].split("_", 1)[0]
            payload = dict(phase=state["phase"], generation=state["generation"], event=event, rows=rows,
                           counts=current.counts if current else state["inner_counts"][method],
                           elite=current.top() if current else [],
                           replayed_evaluator_rows=state["replayed_evaluator_rows"])
            if event == "inner_completed":
                payload["inner_result"] = state["pending_inner_result"]
            atomic(job_dir / "progress.json", envelope(identity, payload))

        fitness = BoundedFitness(codec, evaluator, spec, state["active"], monitor)
        head = job_dir / "progress.json"
        if head.exists():
            prior = read_envelope(head, identity)
            if prior["phase"] == state["phase"] and state["phase"] in ("ga", "random"):
                method = state["phase"]
                total = prior["counts"]["evaluator_rows"] + prior["replayed_evaluator_rows"][method]
                replayed = total - fitness.counts["evaluator_rows"]
                require(replayed >= state["replayed_evaluator_rows"][method], "Progress counter regression")
                state["replayed_evaluator_rows"][method] = replayed
                fitness.merge_elite(prior["elite"])
                if prior["event"] == "invoked":
                    state["uncertain_invocations"] += prior["rows"]
                log(job_dir / "progress.jsonl", dict(event="resume", phase=method, replayed_rows=replayed))
        began, cpu, steps, warmup = time.monotonic(), time.process_time(), 0, []
        failure_stage = state["phase"]
        try:
            if state["phase"] not in ("done", "failed"):
                for _ in range(2):
                    t = time.monotonic()
                    first, end = fitness_folds(spec)[0]
                    core.evaluate_training(train, np.zeros((1, 40), dtype=np.int64),
                                           [[first, min(end, first + 7)]], *costs(spec))
                    warmup.append(time.monotonic() - t)
            log(job_dir / "progress.jsonl", dict(event="warmup_outside_counts", seconds=warmup))
            while state["phase"] not in ("done", "failed"):
                if stopping.is_set() or time.monotonic() - began >= spec["execution"]["max_job_seconds"]:
                    break
                phase = failure_stage = state["phase"]
                if phase in ("ga", "random"):
                    reviewed.advance(state, fitness, codec, spec, seed)
                    if phase == "ga" and state["phase"] == "random":
                        state["phase"] = "ga_inner"
                    elif phase == "random" and state["phase"] == "done":
                        state["phase"] = "random_inner"
                else:
                    method = phase.split("_", 1)[0]
                    receipt = job_dir / f"inner.{method}.json"
                    if not receipt.exists() and head.exists():
                        previous_head = read_envelope(head, identity)
                        if previous_head["phase"] == phase and previous_head["event"] == "inner_completed":
                            atomic(receipt, envelope(identity, previous_head["inner_result"]), replace=False)
                        elif previous_head["phase"] == phase and previous_head["event"] == "inner_invoked":
                            state["uncertain_inner_rows"][method] += previous_head["rows"]
                            raise RuntimeError("Uncertain inner invocation: refusing to evaluate candidates twice")
                    inner = select_inner(job_dir, identity, state, panel, spec, method, monitor)
                    state["inner_counts"][method] = inner["counts"]
                    state["results"][method]["inner"] = inner
                    state.pop("pending_inner_result", None)
                    state["phase"] = "random" if method == "ga" else "done"
                    state["active"] = None
                    if method == "ga":
                        fitness = BoundedFitness(codec, evaluator, spec, progress=monitor)
                steps += 1
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                require(rss <= spec["execution"]["memory_budget_bytes"] / spec.get("workers", 1),
                        "Memory budget exceeded")
                index = state["generation"] if state["phase"] == "ga" else state["random_step"]
                if state["phase"] != phase or steps == 1 or index % spec["execution"]["checkpoint_every"] == 0:
                    save_checkpoint(job_dir, identity, state)
                    log(job_dir / "progress.jsonl", dict(event="checkpoint", phase=state["phase"],
                        generation=state["generation"], random_step=state["random_step"], rss_bytes=rss))
                if max_steps is not None and steps >= max_steps:
                    break
            if state["phase"] in ("ga", "random"):
                state["active"] = fitness.snapshot()
            save_checkpoint(job_dir, identity, state)
            if state["phase"] != "done":
                return dict(status="paused", phase=state["phase"], generation=state["generation"], identity=identity)
            verify_identity(identity)
            failure_stage = "final_publication"
            methods = {m: dict(
                train_winner=r["winner"], top16=r["top16"], inner_candidates=r["inner"]["candidates"],
                inner_selected=r["inner"]["selected"], fitness_counts=r["counts"],
                inner_counts=r["inner"]["counts"], explicit_cash_added=r["inner"]["explicit_cash_added"])
                       for m, r in state["results"].items()}
            require(methods["ga"]["fitness_counts"]["evaluator_rows"] ==
                    methods["random"]["fitness_counts"]["evaluator_rows"],
                    "Unmatched actual fitness budgets")
            counts = {m: dict(fitness=r["fitness_counts"], inner=r["inner_counts"]) for m, r in methods.items()}
            result = dict(status="completed" if not state["uncertain_invocations"] else "completed_uncertain_rows",
                          identity=identity, seed=seed, generations=state["generation"], methods=methods,
                          winners={m: r["inner_selected"] for m, r in methods.items()},
                          counts=counts,
                          uncertain_fitness_rows=state["uncertain_invocations"], warmup_seconds=warmup,
                          invocation_wall_seconds=time.monotonic() - began,
                          invocation_cpu_seconds=time.process_time() - cpu,
                          process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                          inner_cash_policy="Archive plus explicit cash, maximum17rows; no minimum-trade filter")
            atomic(final, envelope(identity, result), replace=False)
            return result
        except Exception as exc:
            if final.exists():
                published = read_envelope(final, identity)
                if published["status"] in ("completed", "completed_uncertain_rows"):
                    log(job_dir / "progress.jsonl", dict(
                        event="completed_publication_warning", warning=str(exc), counts=published["counts"]))
                    return published
            if state["phase"] in ("ga", "random"):
                state["active"] = fitness.snapshot()
            completed = {m: r["counts"] for m, r in state["results"].items()}
            active = fitness.counts.copy() if state["phase"] in ("ga", "random") else None
            failure = dict(status="failed", identity=identity, seed=seed, phase=state["phase"],
                           failure_stage=failure_stage, error=f"{type(exc).__name__}: {exc}",
                           completed_method_counts=completed, active_fitness_counts=active,
                           inner_counts=state["inner_counts"], uncertain_inner_rows=state["uncertain_inner_rows"],
                           generation=state["generation"])
            state.update(phase="failed", failure=failure)
            save_checkpoint(job_dir, identity, state)
            log(job_dir / "progress.jsonl", failure)
            atomic(final, envelope(identity, failure), replace=False)
            raise
