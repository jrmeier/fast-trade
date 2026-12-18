#!/usr/bin/env python
"""Bounded train-only research: seeded one-generation PyGAD transitions vs random."""

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import resource
import signal
import sys
import tempfile
import time
import uuid

for _key in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pygad  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_pygad_pilot import Codec, RULE_SCHEMA, evaluate_folds, score_metrics  # noqa: E402
from fast_trade.ml.exotic_search import FeatureBank, evaluate_rules  # noqa: E402

STOP = None
BANKS = {}


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def envelope(identity, payload):
    return dict(identity=identity, payload=payload, payload_sha256=hashlib.sha256(encoded(payload)).hexdigest())


def read_envelope(path, identity):
    value = json.loads(Path(path).read_text())
    require(value["identity"] == identity, "Checkpoint/result source-spec identity drift")
    require(value["payload_sha256"] == hashlib.sha256(encoded(value["payload"])).hexdigest(), "Corrupt checksum")
    return value["payload"]


def atomic(path, value, replace=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def log(path, value):
    with Path(path).open("a") as handle:
        handle.write(encoded(dict(at_utc=now(), **value)).decode() + "\n")
        handle.flush()


def validate_spec(spec):
    """Require operational keys, retain additional frozen methodological fields."""
    for key in ("bank_dir", "assets", "seeds", "workers", "training_folds", "costs",
                "genetic_algorithm", "fitness", "execution"):
        require(key in spec, f"Missing config field: {key}")
    require(spec["assets"] and len(set(spec["assets"])) == len(spec["assets"])
            and set(spec["assets"]) <= {"BTC", "ETH", "LINK"}, "Invalid assets")
    require(spec["seeds"] and len(set(spec["seeds"])) == len(spec["seeds"]), "Invalid seeds")

    def integer(value, minimum, maximum, key):
        require(type(value) is int and minimum <= value <= maximum, f"Invalid {key}")

    for seed in spec["seeds"]:
        integer(seed, 0, 2**32 - 1, "seed")
    integer(spec["workers"], 1, 16, "workers")
    g, e, f = (spec[name] for name in ("genetic_algorithm", "execution", "fitness"))
    for key in ("population", "generations", "parents", "selection", "tournament_size", "crossover",
                "mutation", "mutation_percent_genes", "keep_elitism"):
        require(key in g, f"Missing genetic_algorithm.{key}")
    integer(g["population"], 2, 8192, "population")
    integer(g["generations"], 1, 1000000, "generations")
    for key in ("parents", "tournament_size"):
        integer(g[key], 1, g["population"], key)
    integer(g["keep_elitism"], 0, g["population"] - 1, "keep_elitism")
    require(g["selection"] == "tournament" and g["crossover"] == "uniform" and g["mutation"] == "random"
            and not g.get("seed_with_previous_winners", False), "Unsupported or unfrozen GA method")
    require(0 < g["mutation_percent_genes"] <= 100, "Invalid mutation fraction")
    for key, maximum in (("cache_capacity", 8192), ("elite_capacity", 16), ("checkpoint_every", 1000000),
                         ("batch_size", g["population"])):
        require(key in e, f"Missing execution.{key}")
        integer(e[key], 1, maximum, key)
    for key in ("max_job_seconds", "memory_budget_bytes"):
        require(key in e and np.isfinite(e[key]) and e[key] > 0, f"Invalid execution.{key}")
    for key in ("minimum_completed_round_trips_across_training_folds", "infeasible_score"):
        require(key in f, f"Missing fitness.{key}")
    integer(f["minimum_completed_round_trips_across_training_folds"], 0, 2**31 - 1, "minimum trades")
    require(np.isfinite(f["infeasible_score"]) and f["infeasible_score"] < 0, "Invalid infeasible score")
    for key in ("fee_rate", "slippage_rate"):
        require(key in spec["costs"] and np.isfinite(spec["costs"][key]) and 0 <= spec["costs"][key] < 1,
                f"Invalid costs.{key}")
    require(bool(spec["training_folds"]), "Training folds required")
    previous = date(2021, 1, 1)
    for start, stop in spec["training_folds"]:
        a, b = date.fromisoformat(start), date.fromisoformat(stop)
        require(previous <= a < b <= date(2024, 1, 1), "Fitness must stay in nonoverlapping 2021-2023 folds")
        previous = b
    return spec


def training_bank(bank, spec):
    """Physically remove 2024+ bars from the bank presented to fitness/warmup."""
    stop = np.datetime64(max(b for _, b in spec["training_folds"]), "us").astype(np.int64)
    n = int(np.searchsorted(bank.dates, stop))
    require(n > 0 and bank.dates[n - 1] + 86400000000 >= stop, "Training stop outside prepared bank")
    for start, _ in spec["training_folds"]:
        require(np.datetime64(start, "us").astype(np.int64) >= bank.dates[0], "Training start outside bank")
    return FeatureBank(bank.frame.head(n), bank.dates[:n].copy(), bank.features[:, :n].copy(), bank.metadata)


class BoundedFitness:
    """Only scalar (score, feasible) LRU values; top-K records retain train metrics."""
    def __init__(self, codec, evaluator, spec, saved=None, progress=None):
        self.codec, self.evaluator, self.spec = codec, evaluator, spec
        self.capacity = spec["execution"]["cache_capacity"]
        self.top_k = spec["execution"]["elite_capacity"]
        self.progress = progress
        self.cache, self.elite = OrderedDict(), {}
        self.counts = dict(requests=0, cache_hits=0, evaluator_rows=0, failed_rows=0, evaluator_calls=0)
        if saved:
            require(len(saved["cache"]) <= self.capacity and len(saved["elite"]) <= self.top_k, "Oversized checkpoint")
            self.cache.update((tuple(key), (score, feasible)) for key, score, feasible in saved["cache"])
            self.elite.update((tuple(r["phenotype"]), r) for r in saved["elite"])
            self.counts = saved["counts"].copy()

    def snapshot(self):
        return dict(cache=[[list(k), score, feasible] for k, (score, feasible) in self.cache.items()],
                    elite=self.top(), counts=self.counts.copy())

    def top(self):
        return sorted(self.elite.values(), key=lambda r: (-r["score"], tuple(r["phenotype"])))

    def merge_elite(self, records):
        for record in records:
            key = tuple(record["phenotype"])
            self.elite[key] = record
        self.elite = {tuple(r["phenotype"]): r for r in self.top()[:self.top_k]}

    def evaluate(self, genes, cache=True):
        genes = np.asarray(genes)
        rules = self.codec.decode(genes)
        keys = list(rules.select(*RULE_SCHEMA).iter_rows())
        scores = np.empty(len(keys))
        pending = OrderedDict()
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
        items = list(pending.values())
        batch_size = self.spec["execution"]["batch_size"]
        for offset in range(0, len(items), batch_size):
            positions = items[offset:offset + batch_size]
            indexes = [p[0] for p in positions]
            batch = rules[indexes]
            if self.progress:
                self.progress(self, "invoked", len(batch))
            self.counts["evaluator_rows"] += len(batch)
            self.counts["evaluator_calls"] += 1
            try:
                metrics, _ = self.evaluator(batch)
                values, feasible, utilities = score_metrics(
                    metrics, self.spec["fitness"]["minimum_completed_round_trips_across_training_folds"],
                    self.spec["fitness"]["infeasible_score"])
                require(len(values) == len(batch), "Evaluator returned wrong row count")
                for j, ix in enumerate(indexes):
                    key = keys[ix]
                    canonical_genes = genes[ix].astype(np.int64).copy()
                    if canonical_genes[20] == 0:
                        canonical_genes[21:24] = 0
                    record = dict(phenotype=list(key), rule=dict(zip(RULE_SCHEMA, key)), genes=canonical_genes.tolist(),
                                  score=float(values[j]), feasible=bool(feasible[j]),
                                  fold_utilities=utilities[j].tolist(), training_metrics=np.asarray(metrics[j]).tolist())
                    self.merge_elite([record])
                    if cache:
                        self.cache[key] = (float(values[j]), bool(feasible[j]))
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.capacity:
                            self.cache.popitem(last=False)
                    scores[positions[j]] = values[j]
            except Exception:
                self.counts["failed_rows"] += len(batch)
                if self.progress:
                    self.progress(self, "failed", len(batch))
                raise
            if self.progress:
                self.progress(self, "completed", len(batch))
        return scores


def derived_seed(seed, generation, stream=0):
    return int(np.random.SeedSequence([seed, generation, stream, 20261025]).generate_state(1)[0])


def new_state(codec, spec, seed):
    population = codec.sample(np.random.default_rng(seed), spec["genetic_algorithm"]["population"])
    return dict(phase="ga", generation=0, random_step=0, initialized=False, population=population.tolist(),
                initial_population_sha256=hashlib.sha256(population.tobytes()).hexdigest(), active=None,
                replayed_evaluator_rows=dict(ga=0, random=0), uncertain_invocations=0, results={})


def finish_method(state, fitness):
    method = state["phase"]
    counts = fitness.counts.copy()
    counts["checkpoint_branch_evaluator_rows"] = counts["evaluator_rows"]
    counts["replayed_evaluator_rows"] = state["replayed_evaluator_rows"][method]
    counts["evaluator_rows"] += counts["replayed_evaluator_rows"]
    top = fitness.top()
    require(bool(top), "No scored training candidate")
    return dict(winner=top[0], top16=top, counts=counts)


def advance(state, fitness, codec, spec, seed):
    """One generation or one random batch. No live callbacks are serialized."""
    g = spec["genetic_algorithm"]
    if not state["initialized"]:
        initial = codec.sample(np.random.default_rng(seed), g["population"])
        fitness.evaluate(initial)
        state["initialized"] = True
        if state["phase"] == "random":
            fitness.cache.clear()
        state["active"] = fitness.snapshot()
        return
    if state["phase"] == "ga":
        def fitness_function(ga, solutions, indexes):
            return fitness.evaluate(np.asarray(solutions))

        ga = pygad.GA(
            num_generations=1, num_parents_mating=g["parents"], initial_population=np.array(state["population"]),
            fitness_func=fitness_function, fitness_batch_size=spec["execution"]["batch_size"], gene_type=int,
            gene_space=[list(range(int(s))) for s in codec.sizes], parent_selection_type=g["selection"],
            K_tournament=g["tournament_size"], crossover_type=g["crossover"], mutation_type=g["mutation"],
            mutation_by_replacement=True, mutation_percent_genes=g["mutation_percent_genes"],
            keep_elitism=g["keep_elitism"], keep_parents=None if g["keep_elitism"] else 0,
            save_solutions=False, save_best_solutions=False,
            random_seed=derived_seed(seed, state["generation"]), parallel_processing=None)
        ga.run()
        require(ga.run_completed and ga.generations_completed == 1, "Actual PyGAD transition incomplete")
        state["population"] = ga.population.astype(np.int64).tolist()
        state["generation"] += 1
        if state["generation"] == g["generations"]:
            state["results"]["ga"] = finish_method(state, fitness)
            state.update(phase="random", initialized=False, active=None)
            return
    else:
        remaining = state["results"]["ga"]["counts"]["evaluator_rows"] - (
            fitness.counts["evaluator_rows"] + state["replayed_evaluator_rows"]["random"])
        require(remaining >= 0, "Random budget exceeded GA actual evaluator-row budget")
        if remaining:
            count = min(spec["execution"]["batch_size"], remaining)
            rng = np.random.default_rng(derived_seed(seed, state["random_step"], 1))
            fitness.evaluate(codec.sample(rng, count), cache=False)
            state["random_step"] += 1
        if fitness.counts["evaluator_rows"] + state["replayed_evaluator_rows"]["random"] == \
                state["results"]["ga"]["counts"]["evaluator_rows"]:
            state["results"]["random"] = finish_method(state, fitness)
            state.update(phase="done", active=None)
            return
    state["active"] = fitness.snapshot()


def save_checkpoint(job_dir, identity, state):
    latest = Path(job_dir) / "checkpoint.latest.json"
    if latest.exists():
        old = json.loads(latest.read_text())
        read_envelope(latest, identity)  # Do not bury a corrupt latest behind a good previous.
        if old["payload_sha256"] == hashlib.sha256(encoded(state)).hexdigest():
            return
        atomic(Path(job_dir) / "checkpoint.previous.json", old)
    atomic(latest, envelope(identity, state))


def load_checkpoint(job_dir, identity):
    path = Path(job_dir) / "checkpoint.latest.json"
    if path.exists():
        return read_envelope(path, identity)
    require(not (Path(job_dir) / "checkpoint.previous.json").exists(), "Missing latest checkpoint; manual audit required")
    return None


def verify_pins(manifest):
    for path, expected in manifest["pins"].items():
        require(sha(path) == expected, f"Frozen source/spec/bank changed: {path}")
    require(pygad.__version__ == manifest["versions"]["pygad"] == "3.8.1", "PyGAD version drift")


def prepare(config, out):
    spec = validate_spec(yaml.safe_load(Path(config).read_text()))
    bank_dir = (ROOT / spec["bank_dir"]).resolve()
    prepared = bank_dir.parent / "prepared.json"
    reference = json.loads(prepared.read_text())
    files = [Path(__file__).resolve(), ROOT / "test/test_pygad_large.py", Path(config).resolve(), prepared,
             ROOT / "scripts/run_pygad_pilot.py", *[ROOT / "fast_trade" / name for name in
             ("ml/exotic_search.py", "ml/parameter_sweep.py", "finta.py")]]
    files.extend(sorted(Path(pygad.__file__).parent.rglob("*.py")))
    banks, catalog = {}, None
    for asset in spec["assets"]:
        path = bank_dir / f"{asset}.pickle"
        require(sha(path) == reference["bank_sha256"][asset], "Prepared bank hash mismatch")
        bank = training_bank(pickle.loads(path.read_bytes()), spec)
        metadata = bank.metadata.select("feature_id", "name", "transformer", "args", "frequency",
                                        "category", "component", "normalization")
        require(catalog is None or metadata.equals(catalog), "Cross-asset feature metadata identity mismatch")
        catalog = metadata
        banks[asset] = dict(path=str(path), sha256=sha(path), training_rows=len(bank.dates),
                            training_last=str(bank.frame["date"][-1]))
        files.append(path)
    manifest = dict(schema_version=1, prepared_utc=now(), spec=spec, banks=banks,
                    spec_sha256=hashlib.sha256(encoded(spec)).hexdigest(),
                    pins={str(f): sha(f) for f in files},
                    versions=dict(pygad=pygad.__version__, numpy=np.__version__, polars=pl.__version__),
                    algorithm="Explicit actual PyGAD one-generation transitions, derived_seed(seed,generation,stream0)."
                              "Initial population default_rng(seed); random batches derived_seed(seed,batch,stream1).",
                    retention="At most8192scalarLRU entries and16training elites per method; no candidate history."
                              "No save_solutions/save_best_solutions across generations.",
                    accounting="Evaluator rows count candidates passed to evaluate_folds once across all training folds;"
                               "fold-ledger rows are evaluator_rows*number_of_folds. No lifetime unique count."
                               "Random shares initial population, then disables cache to match actual row attempts."
                               "Rollback row attempts and uncertain invoked-but-unacknowledged calls are explicit.",
                    metrics="Audited exotic ledger close-marked DD; no claim of equality to router open/close-event DD.")
    require(pygad.__version__ == "3.8.1", "Installed PyGAD3.8.1 required")
    out.mkdir(parents=True, exist_ok=True)
    atomic(out / "prepared.json", manifest, replace=False)
    print(json.dumps(dict(status="prepared_without_scoring", prepared_sha256=sha(out / "prepared.json"),
                          jobs=len(spec["assets"]) * len(spec["seeds"]))))


def run_job(job_dir, identity, bank, spec, seed, stop=None, max_steps=None):
    """Pair worker; max_steps is a deterministic synthetic-test pause at a barrier."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final_path = job_dir / "final.json"
        if final_path.exists():
            return read_envelope(final_path, identity)
        codec = Codec(bank)
        state = load_checkpoint(job_dir, identity) or new_state(codec, spec, seed)
        progress_path = job_dir / "progress.json"
        fitness = BoundedFitness(codec, lambda rules: evaluate_folds(
            bank, rules, spec["training_folds"], {k: spec["costs"][k] for k in ("fee_rate", "slippage_rate")}),
            spec, state["active"])
        if progress_path.exists():
            prior = read_envelope(progress_path, identity)
            if prior["phase"] == state["phase"]:
                physical = prior["counts"]["evaluator_rows"] + prior["replayed_evaluator_rows"][state["phase"]]
                delta = physical - fitness.counts["evaluator_rows"]
                require(delta >= state["replayed_evaluator_rows"][state["phase"]],
                        "Progress/checkpoint counters conflict")
                state["replayed_evaluator_rows"][state["phase"]] = delta
                fitness.merge_elite(prior["elite"])
                if prior["event"] == "invoked":
                    state["uncertain_invocations"] += prior["rows"]
                log(job_dir / "progress.jsonl", dict(
                    event="resume", phase=state["phase"], checkpoint_generation=state["generation"],
                    replayed_rows=delta, uncertainty=state["uncertain_invocations"]))

        def monitor(current, event, rows):
            atomic(progress_path, envelope(identity, dict(phase=state["phase"], generation=state["generation"],
                   counts=current.counts, elite=current.top(), replayed_evaluator_rows=state["replayed_evaluator_rows"],
                   event=event, rows=rows)))

        fitness.progress = monitor
        began, cpu, steps, warmup = time.monotonic(), time.process_time(), 0, []
        try:
            if state["phase"] not in ("done", "failed"):
                rule = codec.decode(np.zeros((1, len(codec.sizes)), dtype=np.int64))
                first = spec["training_folds"][0][0]
                end = min(spec["training_folds"][0][1], (date.fromisoformat(first) + timedelta(days=7)).isoformat())
                for _ in range(2):
                    t = time.monotonic()
                    evaluate_rules(bank, rule, first, end, **{k: spec["costs"][k] for k in ("fee_rate", "slippage_rate")})
                    warmup.append(time.monotonic() - t)
                log(job_dir / "progress.jsonl", dict(event="warmup_outside_counts", seconds=warmup))
            while state["phase"] not in ("done", "failed"):
                if ((stop is not None and stop.is_set()) or
                        time.monotonic() - began >= spec["execution"]["max_job_seconds"]):
                    break
                previous = state["phase"]
                advance(state, fitness, codec, spec, seed)
                steps += 1
                changed = state["phase"] != previous
                if changed:
                    fitness = BoundedFitness(codec, fitness.evaluator, spec, state["active"], progress=monitor)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                require(rss <= spec["execution"]["memory_budget_bytes"] / spec["workers"],
                        "Per-worker memory budget exceeded")
                index = state["generation"] if state["phase"] == "ga" else state["random_step"]
                if changed or steps == 1 or index % spec["execution"]["checkpoint_every"] == 0:
                    save_checkpoint(job_dir, identity, state)
                    log(job_dir / "progress.jsonl", dict(
                        event="checkpoint", phase=state["phase"], generation=state["generation"],
                        random_step=state["random_step"], evaluator_rows=fitness.counts["evaluator_rows"], rss_bytes=rss))
                if max_steps is not None and steps >= max_steps:
                    break
            if state["phase"] not in ("done", "failed"):
                state["active"] = fitness.snapshot()
            save_checkpoint(job_dir, identity, state)
            if state["phase"] != "done":
                return dict(status="paused", generation=state["generation"], phase=state["phase"])
            result = dict(status="completed" if not state["uncertain_invocations"] else "completed_uncertain_rows",
                          asset=identity["asset"], seed=seed,
                          winners={k: v["winner"] for k, v in state["results"].items()},
                          top16={k: v["top16"] for k, v in state["results"].items()},
                          counts={k: v["counts"] for k, v in state["results"].items()},
                          initial_population_sha256=state["initial_population_sha256"],
                          actual_pygad_transitions=state["generation"],
                          uncertain_invoked_rows=state["uncertain_invocations"],
                          warmup_seconds=warmup, invocation_wall_seconds=time.monotonic() - began,
                          invocation_cpu_seconds=time.process_time() - cpu,
                          process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                          pygad_version=pygad.__version__,
                          random_cache="initial shared baseline cached; later draws uncached")
            require(result["counts"]["ga"]["evaluator_rows"] == result["counts"]["random"]["evaluator_rows"],
                    "Paired actual evaluator-row budgets differ")
            atomic(final_path, envelope(identity, result), replace=False)
            return result
        except Exception as exc:
            if final_path.exists():
                published = read_envelope(final_path, identity)
                if published["status"] in ("completed", "completed_uncertain_rows"):
                    log(job_dir / "progress.jsonl", dict(
                        event="completed_publication_warning", warning=str(exc), counts=published["counts"]))
                    return published
            failure_phase = state["phase"]
            completed_counts = {method: result["counts"] for method, result in state["results"].items()}
            if failure_phase != "done":
                state["active"] = fitness.snapshot()
            state["phase"] = "failed"
            state["failure_phase"] = failure_phase
            state["failure"] = f"{type(exc).__name__}: {exc}"
            save_checkpoint(job_dir, identity, state)
            failure = dict(status="failed", asset=identity["asset"], seed=seed, error=f"{type(exc).__name__}: {exc}",
                           counts=completed_counts if failure_phase == "done" else fitness.counts,
                           completed_method_counts=completed_counts, phase=failure_phase,
                           generation=state["generation"])
            log(job_dir / "progress.jsonl", failure)
            atomic(final_path, envelope(identity, failure), replace=False)
            raise


def initialize_worker(event):
    global STOP
    STOP = event
    signal.signal(signal.SIGTERM, lambda *_: event.set())
    signal.signal(signal.SIGINT, lambda *_: event.set())


def worker(job):
    out, asset, seed = job
    out = Path(out)
    manifest = json.loads((out / "prepared.json").read_text())
    verify_pins(manifest)
    if asset not in BANKS:
        BANKS[asset] = training_bank(pickle.loads(Path(manifest["banks"][asset]["path"]).read_bytes()), manifest["spec"])
    from threadpoolctl import threadpool_info
    require(pl.thread_pool_size() == 1 and all(p["num_threads"] == 1 for p in threadpool_info()),
            "Thread oversubscription")
    identity = dict(prepared_sha256=sha(out / "prepared.json"), asset=asset, seed=seed, checkpoint_schema=1)
    return run_job(out / "jobs" / f"{asset}_{seed}", identity, BANKS[asset], manifest["spec"], seed, stop=STOP)


def run(out, workers):
    manifest = json.loads((out / "prepared.json").read_text())
    verify_pins(manifest)
    require(type(workers) is int and 1 <= workers <= manifest["spec"]["workers"], "Invalid worker count")
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = out / "training_selected_winners.json"
        if selected.exists():
            value = json.loads(selected.read_text())
            require(value["prepared_sha256"] == sha(out / "prepared.json"), "Selection identity drift")
            print(json.dumps(dict(status="already_completed", selected_sha256=sha(selected))))
            return value
        ctx = mp.get_context("spawn")
        event = ctx.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: event.set())
        jobs = [(str(out), a, s) for a in manifest["spec"]["assets"] for s in manifest["spec"]["seeds"]]
        results, errors = [], []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=initialize_worker,
                                 initargs=(event,)) as pool:
            pending = {pool.submit(worker, job): job for job in jobs}
            for future in as_completed(pending):
                try:
                    result = future.result()
                    results.append(result)
                    log(out / "progress.jsonl", dict(
                        event="job_returned", asset=pending[future][1], seed=pending[future][2], status=result["status"]))
                except Exception as exc:
                    errors.append(dict(asset=pending[future][1], seed=pending[future][2], error=str(exc)))
                    log(out / "progress.jsonl", dict(event="job_failed", **errors[-1]))
        if errors or any(r["status"] != "completed" for r in results):
            value = dict(status="needs_resume_or_failure_review", errors=errors, completed_jobs=sum(
                r["status"] == "completed" for r in results), total_jobs=len(jobs))
            atomic(out / f"completion-{uuid.uuid4().hex}.json", value, replace=False)
            print(json.dumps(value))
            return value
        results.sort(key=lambda r: (manifest["spec"]["assets"].index(r["asset"]),
                                    manifest["spec"]["seeds"].index(r["seed"])))
        value = dict(schema_version=1, prepared_sha256=sha(out / "prepared.json"), frozen_utc=now(),
                     results=results, evaluation_performed=False)
        verify_pins(manifest)
        atomic(selected, value, replace=False)
        print(json.dumps(dict(status="training_selection_frozen", jobs=len(results), winners=2 * len(results),
                              selected_sha256=sha(selected))))
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.config, args.out.resolve())
    else:
        run(args.out.resolve(), args.workers)


if __name__ == "__main__":
    main()
