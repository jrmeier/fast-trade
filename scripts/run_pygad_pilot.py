#!/usr/bin/env python
"""Frozen PyGAD-vs-random diagnostic: prepare pins, then run exactly once."""

import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
import resource
import time

for _thread_variable in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np  # noqa: E402 -- thread limits precede numerical imports, including spawned workers
import polars as pl  # noqa: E402
import pygad  # noqa: E402
import yaml  # noqa: E402

from fast_trade.ml.exotic_search import CATEGORIES, RULE_SCHEMA, build_feature_bank, evaluate_rules  # noqa: E402


from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RISK_SPACES = {"stop_loss": [0., .03, .05, .08, .12, .2, .3], "take_profit": [0., .05, .1, .2, .4, .8, 1.6],
               "max_holding": [7, 14, 28, 56, 112, 224, 365, 730], "cooldown": [0, 1, 3, 7, 14, 30]}
SOURCES = {"BTC": [archive_root() / "benchmarks/exotic_decade_20261024/BTC-USD_daily.parquet",
                   archive_root() / "benchmarks/exotic_decade_20261024/BTC-USD_confirmation_daily.parquet"],
           "ETH": [archive_root() / "benchmarks/exotic_decade_20261024/asset_transfer/ETH-USD.parquet"],
           "LINK": [archive_root() / "benchmarks/regime_router_20261024/LINK-USD.parquet"]}
METHOD_NOTES = [
    "Equal unique decoded-strategy budgets do not imply equal CPU time or genotype visits.",
    "A disabled gate neutralizes three genes; canonical phenotype caching collapses those duplicates.",
    "Both searches share the exact initial population. Random adds independent draws from the same gene spaces.",
    "Winner is the best ever TRAIN fitness; ties use ascending decoded RULE_SCHEMA tuples, never later outcomes.",
    "Minimum six training round trips is a predeclared feasibility rule, not evidence of alpha.",
    "Cash reference is zero; negative/infeasible winners are retained and disclosed, not silently replaced.",
    "Warmup runs a fixed rule twice on seven training days, outside search caches/budgets; results are discarded.",
    "Cold timing is the first worker-process call and may load the existing Numba disk cache; no forced recompile.",
    "These prices were inspected in earlier research; eight optimizer seeds are not eight independent financial samples.",
    "No validation reranking, threshold tuning, candidate adoption, alpha claim, or execution follows this diagnostic.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Nonfinite number in a research artifact")
    return value


def write_json(path, value):
    with Path(path).open("x") as output:
        json.dump(plain(value), output, indent=2, allow_nan=False)


class Codec:
    """28 bounded integer genes; four entry categories, trend/momentum exits."""
    def __init__(self, bank):
        categories = bank.metadata["category"].to_numpy()
        self.groups = tuple(np.flatnonzero(categories == category) for category in CATEGORIES)
        require(all(len(group) for group in self.groups), "All four categories must be present")
        self.gates = np.flatnonzero(np.isin(categories, ["trend", "volatility"]))
        groups = (*self.groups, *self.groups[:2])
        self.sizes = np.array([size for group in groups for size in (len(group), 6, 7)]
                              + [4, 2, 2, len(self.gates), 2, 7] + [len(v) for v in RISK_SPACES.values()])

    def sample(self, rng, count):
        return rng.integers(0, self.sizes, size=(count, len(self.sizes)), dtype=np.int64)

    def decode(self, genes):
        genes = np.asarray(genes)
        require(genes.ndim == 2 and genes.shape[1] == len(self.sizes) and genes.dtype.kind in "iu",
                "Genes must be an integer matrix with 28 columns")
        require(((genes >= 0) & (genes < self.sizes)).all(), "Gene outside its fixed discrete space")
        genes, columns = genes.astype(np.int64), {}
        for prefix, groups, offset in (("e", self.groups, 0), ("x", self.groups[:2], 12)):
            features = np.column_stack([group[genes[:, offset + j * 3]] for j, group in enumerate(groups)])
            ops, levels = genes[:, offset + 1:offset + len(groups) * 3:3], genes[:, offset + 2:offset + len(groups) * 3:3]
            order = features.argsort(axis=1)
            features, ops, levels = [np.take_along_axis(a, order, axis=1) for a in (features, ops, levels)]
            for j in range(len(groups)):
                for field, array in (("feature", features), ("op", ops), ("level", levels)):
                    columns[f"{prefix}{j}_{field}"] = array[:, j]
        columns.update(entry_votes=genes[:, 18] + 1, exit_votes=genes[:, 19] + 1,
                       gate_feature=np.where(genes[:, 20] == 1, self.gates[genes[:, 21]], -1),
                       gate_op=np.where(genes[:, 20] == 1, genes[:, 22], 0),
                       gate_level=np.where(genes[:, 20] == 1, genes[:, 23], 0))
        for i, (name, space) in enumerate(RISK_SPACES.items()):
            columns[name] = np.asarray(space)[genes[:, 24 + i]]
        return pl.DataFrame(columns, schema=RULE_SCHEMA).with_columns(
            pl.int_range(0, pl.len(), dtype=pl.UInt64).alias("rule_id")).select("rule_id", *RULE_SCHEMA)


def aggregate_utility(utilities):
    utilities = np.asarray(utilities, float)
    require(np.isfinite(utilities).all(), "Nonfinite fold utility")
    return np.median(utilities, axis=1) - .25 * utilities.std(axis=1, ddof=0)


def score_metrics(metrics, minimum_trades=6, infeasible_score=-1000000):
    """Metrics [rule,fold,(equity,dd_pct,trades,bankrupt)]; invalid math raises."""
    metrics = np.asarray(metrics, float)
    require(metrics.ndim == 3 and metrics.shape[2] == 4 and metrics.shape[1] > 0
            and np.isfinite(metrics).all(), "Invalid/nonfinite fitness metrics")
    equity, dd, trades, bankrupt = (metrics[:, :, j] for j in range(4))
    require((dd >= 0).all() and (trades >= 0).all() and (trades == np.floor(trades)).all()
            and np.isin(bankrupt, [0, 1]).all(), "Invalid drawdown, trades, or bankruptcy flag")
    good = (equity > 0) & (bankrupt == 0)
    require((dd[good] <= 100 + 1e-8).all(), "Solvent drawdown exceeds 100 percent")
    utilities = np.empty(equity.shape, dtype=object)
    utilities[:] = None
    utilities[good] = np.log(equity[good]) - .5 * dd[good] / 100
    feasible = good.all(axis=1) & (trades.sum(axis=1) >= minimum_trades)
    scores = np.full(len(metrics), float(infeasible_score))
    scores[feasible] = aggregate_utility(utilities[feasible].astype(float))
    return scores, feasible, utilities


def evaluate_folds(bank, rules, folds, costs):
    arrays, details = [], [[] for _ in range(len(rules))]
    for start, stop in folds:
        result = evaluate_rules(bank, rules, start, stop, **costs)
        arrays.append(result.select("final_equity", "max_drawdown_pct", "completed_trades", "bankrupt").to_numpy())
        for i, row in enumerate(result.select("return_pct", "final_equity", "max_drawdown_pct", "completed_trades",
                                              "exposure_pct", "bankrupt").to_dicts()):
            details[i].append(dict(start=start, stop=stop, **row))
    return np.stack(arrays, axis=1).astype(float), details


class FitnessCache:
    def __init__(self, codec, evaluator, minimum_trades=6, infeasible_score=-1000000):
        self.codec, self.evaluator = codec, evaluator
        self.minimum_trades, self.infeasible_score = minimum_trades, infeasible_score
        self.records, self.requests, self.cache_hits = {}, 0, 0

    def evaluate(self, genes):
        rules = self.codec.decode(genes)
        keys = list(rules.select(*RULE_SCHEMA).iter_rows())
        new = {}
        for i, key in enumerate(keys):
            if key not in self.records and key not in new:
                new[key] = i
        self.requests += len(keys)
        self.cache_hits += len(keys) - len(new)
        if new:
            batch = rules[list(new.values())].with_columns(
                pl.Series("rule_id", np.arange(len(self.records), len(self.records) + len(new), dtype=np.uint64)))
            metrics, details = self.evaluator(batch)
            scores, feasible, utilities = score_metrics(metrics, self.minimum_trades, self.infeasible_score)
            require(len(scores) == len(new), "Fitness evaluator returned wrong population size")
            for j, (key, i) in enumerate(new.items()):
                self.records[key] = dict(rule={k: rules[k][i] for k in RULE_SCHEMA}, genes=np.asarray(genes[i]).tolist(),
                                         score=float(scores[j]), feasible=bool(feasible[j]),
                                         fold_utilities=utilities[j].tolist(), fold_metrics=details[j])
        return np.array([self.records[key]["score"] for key in keys])

    def winner(self):
        require(bool(self.records), "No evaluated phenotype")
        key = min(self.records, key=lambda k: (-self.records[k]["score"], k))
        record = self.records[key]
        return dict(record, phenotype_sha256=hashlib.sha256(json.dumps(key).encode()).hexdigest())


def run_search_pair(bank, spec, seed, log=None):
    """Actual PyGAD search, then equal-budget random; no later-period access."""
    codec = Codec(bank)
    config = spec["genetic_algorithm"]
    costs = {k: spec["costs"][k] for k in ("fee_rate", "slippage_rate")}

    def evaluator(rules):
        return evaluate_folds(bank, rules, spec["training_folds"], costs)

    caches = {name: FitnessCache(codec, evaluator, spec["fitness"]["minimum_completed_round_trips_across_training_folds"],
                                 spec["fitness"]["infeasible_score"]) for name in ("ga", "random")}
    initial = codec.sample(np.random.default_rng(seed), config["population"])
    visits, generations = [], []

    def fitness_function(ga, solutions, solution_indices):
        return caches["ga"].evaluate(np.asarray(solutions))

    def on_fitness(ga, fitness):
        visits.append(len(ga.population))

    def on_generation(ga):
        record = dict(seed=seed, generation=ga.generations_completed, unique=len(caches["ga"].records),
                      callback_requests=caches["ga"].requests, best_training_score=caches["ga"].winner()["score"])
        generations.append(record)
        if log:
            log(record)

    random.seed(seed)
    np.random.seed(seed)
    began, cpu = time.perf_counter(), time.process_time()
    ga = pygad.GA(num_generations=config["generations"], num_parents_mating=config["parents"],
                  initial_population=initial.copy(), fitness_func=fitness_function,
                  fitness_batch_size=config["population"], gene_type=int,
                  gene_space=[list(range(int(size))) for size in codec.sizes],
                  parent_selection_type=config["selection"], K_tournament=config["tournament_size"],
                  crossover_type=config["crossover"], mutation_type=config["mutation"], mutation_by_replacement=True,
                  mutation_percent_genes=config["mutation_percent_genes"], keep_elitism=config["keep_elitism"],
                  on_fitness=on_fitness, on_generation=on_generation, random_seed=seed, parallel_processing=None,
                  suppress_warnings=False)
    ga.run()
    ga_seconds, ga_cpu = time.perf_counter() - began, time.process_time() - cpu
    require(ga.run_completed and ga.generations_completed == config["generations"], "PyGAD did not complete")
    budget = len(caches["ga"].records)
    began, cpu = time.perf_counter(), time.process_time()
    caches["random"].evaluate(initial.copy())
    rng, draws = np.random.default_rng(seed ^ 0x5A17BEEF), len(initial)
    while len(caches["random"].records) < budget:
        count = min(config["population"], budget - len(caches["random"].records))
        caches["random"].evaluate(codec.sample(rng, count))
        draws += count
        require(draws <= 100 * budget + len(initial), "Random could not fill matched unique budget")
    random_seconds, random_cpu = time.perf_counter() - began, time.process_time() - cpu
    require(len(caches["random"].records) == budget, "Unmatched actual unique phenotype budgets")
    return dict(seed=seed, winners={name: cache.winner() for name, cache in caches.items()},
                unique_budget=budget, pygad_version=pygad.__version__, actual_ga_generations=ga.generations_completed,
                initial_population_sha256=hashlib.sha256(initial.tobytes()).hexdigest(), generations=generations,
                search_wall_seconds=dict(ga=ga_seconds, random=random_seconds),
                search_cpu_seconds=dict(ga=ga_cpu, random=random_cpu),
                counts={name: dict(unique=len(cache.records), callback_requests=cache.requests,
                                   cache_hits=cache.cache_hits)
                        for name, cache in caches.items()},
                ga_population_visits=sum(visits), ga_total_reuse=sum(visits) - budget), caches


def verify_pins(manifest):
    for path, expected in manifest["source_hashes"].items():
        require(sha(path) == expected, f"Frozen source/data changed: {path}")
    require(pygad.__version__ == manifest["versions"]["pygad"] == "3.8.1", "PyGAD version changed")


def prepare(config, out):
    spec = yaml.safe_load(Path(config).read_text())
    require(spec["workers"] == 8 and len(spec["seeds"]) == len(set(spec["seeds"])) == 8,
            "Expected eight independent pairs")
    require(spec["training_asset"] == "BTC" and spec["diagnostic_transfer_assets"] == list(SOURCES),
            "Asset protocol changed")
    require(spec["genetic_algorithm"]["population"] == 96 and spec["genetic_algorithm"]["generations"] == 40,
            "Expected frozen 96-population/40-generation pilot")
    for name, space in RISK_SPACES.items():
        require(spec["grammar"][name] == space, f"Frozen {name} gene space differs")
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), ROOT / "test/test_pygad_pilot.py", Path(config),
             *[ROOT / f"fast_trade/{p}" for p in ("finta.py", "ml/exotic_search.py", "ml/parameter_sweep.py")],
             *[p for files in SOURCES.values() for p in files]]
    manifest = dict(spec=spec, frozen_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    source_hashes={str(p.resolve()): sha(p) for p in paths},
                    versions=dict(pygad=pygad.__version__, numpy=np.__version__, polars=pl.__version__),
                    method_notes=METHOD_NOTES,
                    gene_encoding=("28 integer genes; e0..e3 categories; x0 trend/x1 momentum; votes; "
                                   "gate flag/feature/op/level; risk indices"),
                    tie_break="highest TRAIN fitness, then smallest decoded RULE_SCHEMA tuple")
    require(pygad.__version__ == "3.8.1", "Expected installed PyGAD 3.8.1")
    write_json(out / "experiment.json", manifest)  # Before any real strategy score/outcome.
    (out / "banks").mkdir()
    metadata_columns = ("feature_id", "name", "transformer", "args", "frequency", "category", "component",
                        "normalization")
    reference, audits, began = None, [], time.perf_counter()
    for symbol, files in SOURCES.items():
        frame = pl.concat([pl.read_parquet(p) for p in files])
        require((frame["volume"] > 0).all(), "Nonpositive-volume source day")
        bank = build_feature_bank(frame)
        require(frame["date"][-1].date().isoformat() == "2026-10-23", "Source must end on Oct23; no future rows")
        catalog = bank.metadata.select(metadata_columns)
        require(len(catalog) == 95 and (reference is None or reference.equals(catalog)),
                "Cross-asset feature identities differ")
        reference = catalog
        with (out / "banks" / f"{symbol}.pickle").open("xb") as output:
            pickle.dump(bank, output, protocol=5)
        bank.metadata.write_parquet(out / f"{symbol}_feature_metadata.parquet")
        audits.append(dict(asset=symbol, rows=len(frame), first=str(frame["date"][0]), last=str(frame["date"][-1]),
                           features=bank.features.shape[0], transformers=bank.metadata["transformer"].n_unique()))
    verify_pins(manifest)
    write_json(out / "prepared.json", dict(data_audit=audits, bank_build_seconds=time.perf_counter() - began,
                                           bank_sha256={s: sha(out / "banks" / f"{s}.pickle") for s in SOURCES}))
    print(json.dumps(dict(status="prepared_without_scoring", manifest_sha256=sha(out / "experiment.json"),
                          data_audit=audits)))


def worker(job):
    out, spec, seed = job
    out = Path(out)
    with (out / "banks/BTC.pickle").open("rb") as source:
        bank = pickle.load(source)
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    require(pl.thread_pool_size() == 1 and all(p["num_threads"] == 1 for p in pools), "Worker thread oversubscription")
    folder = out / f"seed_{seed}"
    folder.mkdir()
    codec = Codec(bank)
    warm_rule = codec.decode(np.zeros((1, len(codec.sizes)), dtype=int))
    start = spec["training_folds"][0][0]
    stop = (dt.datetime.fromisoformat(start) + dt.timedelta(days=7)).isoformat()
    costs = {k: spec["costs"][k] for k in ("fee_rate", "slippage_rate")}
    warm_times = []
    for _ in range(2):
        began = time.perf_counter()
        evaluate_rules(bank, warm_rule, start, stop, **costs)
        warm_times.append(time.perf_counter() - began)
    with (folder / "generations.jsonl").open("x") as progress:
        def log(record):
            progress.write(json.dumps(record) + "\n")
            progress.flush()
            if record["generation"] == 1 or record["generation"] % 10 == 0:
                print(json.dumps(record), flush=True)
        result, caches = run_search_pair(bank, spec, seed, log)
    for method, cache in caches.items():
        rows = []
        for key, value in cache.records.items():
            rows.append(dict(phenotype_sha256=hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                             training_score=value["score"], training_feasible=value["feasible"], **value["rule"]))
        pl.DataFrame(rows).write_parquet(folder / f"{method}_training_evaluations.parquet")
    result["resources"] = dict(cold_kernel_seconds=warm_times[0], warm_kernel_seconds=warm_times[1],
                               warmup_rule_window_evaluations=2,
                               peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                               polars_threads=pl.thread_pool_size(), threadpools=pools)
    write_json(folder / "training_pair.json", result)
    return result


def evaluate_selected(results, banks, spec):
    rows, rules, evaluations = [], [], []
    for pair in results:
        for method, winner in pair["winners"].items():
            identity = dict(seed=pair["seed"], search=method, phenotype_sha256=winner["phenotype_sha256"])
            rule = pl.DataFrame({"rule_id": [0], **{k: [v] for k, v in winner["rule"].items()}},
                                schema={"rule_id": pl.UInt64, **RULE_SCHEMA})
            row = dict(**identity, training_score=winner["score"], training_feasible=winner["feasible"],
                       training_beats_cash=winner["score"] > 0, unique_budget=pair["unique_budget"])
            rules.append(dict(**identity, rule=winner["rule"], genes=winner["genes"]))
            evaluation_jobs = [("BTC", "validation", spec["evaluation_folds"]),
                               *[(s, "transfer", [spec["diagnostic_transfer_window"]]) for s in SOURCES]]
            for scenario in ("base", "stress"):
                costs = dict(fee_rate=spec["costs"]["fee_rate" if scenario == "base" else "stress_fee_rate"],
                             slippage_rate=spec["costs"]["slippage_rate" if scenario == "base"
                                                         else "stress_slippage_rate"])
                for asset, phase, folds in evaluation_jobs:
                    metrics, detail = evaluate_folds(banks[asset], rule, folds, costs)
                    # Six-round-trip eligibility is TRAIN-only. Later no-trade utility is zero.
                    _, solvent, utility = score_metrics(metrics, minimum_trades=0)
                    aggregate = float(aggregate_utility(utility.astype(float))[0]) if solvent[0] else None
                    row[f"{phase}_{asset}_{scenario}_utility"] = aggregate
                    if phase == "transfer":
                        row[f"transfer_{asset}_{scenario}_final_equity"] = detail[0][0]["final_equity"]
                        row[f"transfer_{asset}_{scenario}_max_drawdown_pct"] = detail[0][0]["max_drawdown_pct"]
                    evaluations.append(dict(**identity, asset=asset, phase=phase, scenario=scenario,
                                            aggregate_utility=aggregate, solvent=bool(solvent[0]), folds=detail[0]))
            rows.append(row)
    return rows, rules, evaluations


def run(out):
    manifest = json.loads((out / "experiment.json").read_text())
    verify_pins(manifest)
    spec, prepared = manifest["spec"], json.loads((out / "prepared.json").read_text())
    for symbol, digest in prepared["bank_sha256"].items():
        require(sha(out / "banks" / f"{symbol}.pickle") == digest, "Prepared bank changed")
    write_json(out / "RUN_STARTED.json", dict(at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                              manifest_sha256=sha(out / "experiment.json")))
    began, child_before = time.perf_counter(), resource.getrusage(resource.RUSAGE_CHILDREN)
    with ProcessPoolExecutor(max_workers=spec["workers"], mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(worker, (str(out), spec, seed)) for seed in spec["seeds"]]
        results = [future.result() for future in as_completed(futures)]
    results.sort(key=lambda r: spec["seeds"].index(r["seed"]))
    search_seconds = time.perf_counter() - began
    write_json(out / "training_selected_winners.json", results)  # Freeze ALL 16 before ANY later-period scoring.
    selection_hash = sha(out / "training_selected_winners.json")
    verify_pins(manifest)
    banks = {}
    for asset in SOURCES:
        with (out / "banks" / f"{asset}.pickle").open("rb") as source:
            banks[asset] = pickle.load(source)
    eval_start = time.perf_counter()
    rows, rules, evaluations = evaluate_selected(results, banks, spec)
    require(sha(out / "training_selected_winners.json") == selection_hash, "Selection changed during diagnostics")
    pl.DataFrame(rows).write_csv(out / "winners.csv")
    with (out / "winner_rules.yml").open("x") as output:
        yaml.safe_dump(plain(dict(selection_sha256=selection_hash, feature_metadata="BTC_feature_metadata.parquet",
                                  winners=rules)), output)
    write_json(out / "later_period_metrics.json", evaluations)
    paired = []
    for pair in results:
        ga, random_row = [next(row for row in rows if row["seed"] == pair["seed"] and row["search"] == method)
                          for method in ("ga", "random")]
        left, right = ga["validation_BTC_base_utility"], random_row["validation_BTC_base_utility"]
        paired.append(dict(seed=pair["seed"], actual_unique_ga=pair["counts"]["ga"]["unique"],
                           actual_unique_random=pair["counts"]["random"]["unique"],
                           ga_training_score=ga["training_score"], random_training_score=random_row["training_score"],
                           ga_validation_utility=left, random_validation_utility=right,
                           paired_difference=None if left is None or right is None else left - right,
                           ga_validation_beats_cash=left is not None and left > 0,
                           random_validation_beats_cash=right is not None and right > 0))
    pl.DataFrame(paired).write_csv(out / "paired.csv")
    differences = [r["paired_difference"] for r in paired]
    child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = dict(status="completed_frozen_pilot", seed_pairs=len(results), winners=len(rows),
                   pygad_version=pygad.__version__, actual_generations=[r["actual_ga_generations"] for r in results],
                   unique_evaluations_per_method=sum(r["unique_budget"] for r in results),
                   budgets_equal=all(r["actual_unique_ga"] == r["actual_unique_random"] for r in paired),
                   training_selected_winners_sha256=selection_hash, experiment_sha256=sha(out / "experiment.json"),
                   primary_paired_utility_difference_mean=None if None in differences else float(np.mean(differences)),
                   paired=paired, cash_reference_utility=0.,
                   resource=dict(search_wall_seconds=search_seconds,
                                 diagnostics_wall_seconds=time.perf_counter() - eval_start,
                                 total_wall_seconds=time.perf_counter() - began,
                                 child_cpu_seconds=(child_after.ru_utime + child_after.ru_stime
                                                    - child_before.ru_utime - child_before.ru_stime),
                                 max_child_peak_rss_mib=child_after.ru_maxrss / 1024, configured_workers=spec["workers"]),
                   method_notes=METHOD_NOTES,
                   conclusion=("Optimizer diagnostic only. TRAIN fitness can overfit; later results are retrospective, "
                               "not independent alpha evidence. No candidate adoption."))
    verify_pins(manifest)
    write_json(out / "summary.json", summary)
    print(json.dumps(plain(summary), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "research/campaigns/pygad_pilot_example.yml")
    parser.add_argument("--out", type=Path, default=archive_root() / "reports/resource_research_20261024/pygad_pilot")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    prepare(args.config, args.out) if args.prepare else run(args.out)


if __name__ == "__main__":
    main()
