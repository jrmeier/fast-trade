import concurrent.futures
import copy
import datetime
import os
import random
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import multiprocessing as mp
import time

import numpy as np
from fast_trade.paths import archive_root
from fast_trade.ml.legacy_evolution.compat import get_kline
from fast_trade.ml.legacy_evolution.compat import run_backtest
from fast_trade.ml.legacy_evolution.evaluation import evaluate_candidate, initialize_worker, split_backtest
from fast_trade.ml.legacy_evolution.models import GeneDefinition, OptimizationConfig, OptimizationResult
from fast_trade.ml.legacy_evolution.reporter import CompositeReporter, ConsoleReporter, FileReporter, WebhookReporter
from fast_trade.ml.legacy_evolution.strategy_modifier import modify_strategy
from fast_trade.ml.legacy_evolution.utils import (
    atomic_write_json,
    deep_convert_to_numeric,
    sanitize_for_json,
)


# Helper functions for genetic algorithm
def _bounded_dates(start, end, lower, upper):
    """Keep generated windows nonempty even when both samples miss the allowed dates."""
    if lower and upper and lower >= upper:
        raise ValueError("Date gene requires increasing bounds")
    day = datetime.timedelta(days=1)
    if lower:
        start = max(start, lower)
    if upper:
        end = min(end, upper)
        if start >= upper:
            start = max(upper - day, lower) if lower else upper - day
    if end <= start:
        end = min(start + day, upper) if upper else start + day
    return start, end


def _rank_scaled_probs(fitness: List[float]) -> List[float]:
    order = sorted(range(len(fitness)), key=lambda i: fitness[i])
    ranks = [0] * len(fitness)
    for r, i in enumerate(order, 1):
        ranks[i] = r
    s = float(sum(ranks)) or 1.0
    return [r / s for r in ranks]


def _genome_key(sol: Dict[str, Any]) -> Tuple:
    """Create a stable, hashable key for a genome (solution)."""

    def freeze(value: Any):
        if isinstance(value, dict):
            return tuple(sorted((k, freeze(v)) for k, v in value.items()))
        if isinstance(value, list):
            return tuple(freeze(v) for v in value)
        if isinstance(value, tuple):
            return tuple(freeze(v) for v in value)
        if isinstance(value, datetime.datetime):
            return value.isoformat()
        return value

    return tuple(sorted((k, freeze(v)) for k, v in sol.items()))


def _mutate_categorical(current: Any, categories: List[Any]) -> Any:
    if not categories:
        return current
    alts = [c for c in categories if c != current]
    if not alts:
        return current
    return random.choice(alts)


# Constants
ARCHIVE_PATH = str(archive_root() / "ml")


class GeneticAlgorithm:
    """Enhanced genetic algorithm implementation with OOS, local search, and diversity."""

    EXTRA_DATAPOINTS_KEY = "__extra_datapoints"
    EXTRA_ENTER_KEY = "__extra_enter_conditions"
    EXTRA_EXIT_KEY = "__extra_exit_conditions"
    EXTRA_ANY_ENTER_KEY = "__extra_any_enter_conditions"
    EXTRA_ANY_EXIT_KEY = "__extra_any_exit_conditions"

    def __init__(
        self,
        base_strategy: Dict[str, Any],
        genes: List[GeneDefinition],
        config: OptimizationConfig,
        fitness: Dict[str, Any],
        run_id: str,
        api_url: Optional[str] = None,
        config_file: Dict[str, Any] = {},
    ):
        self.base_strategy = base_strategy
        self.genes = genes
        self.config = config
        self.population: List[Dict[str, Any]] = []
        self.fitness_scores: List[float] = []
        self.best_solution: Optional[Dict[str, Any]] = None
        self.best_fitness: float = float("-inf")
        self.generation_history: List[Dict[str, Any]] = []
        self.stagnation_counter: int = 0
        self.generations_without_improvement = 0
        self.started_at = datetime.datetime.now()
        self.fitness = fitness
        self.run_id = run_id
        self.api_url = api_url
        winners_dir = os.path.join(ARCHIVE_PATH, self.run_id)
        self.winners_dir = winners_dir
        self.config_file = config_file
        self.elites: List[Dict[str, Any]] = []
        os.makedirs(self.winners_dir, exist_ok=True)

        # Reporters
        reporters = [ConsoleReporter(), FileReporter(self.winners_dir, "payload.json")]
        if self.api_url:
            reporters.append(WebhookReporter(self.api_url))
        self.reporter = CompositeReporter(reporters)

        # Send job started webhook
        payload = self.create_payload(event="job_started", generation=0)
        self.update_progress(payload)

    def _to_int(self, value: Any, default: int = 0) -> int:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default

    def _select_value(self, rng: random.Random, values: List[Any], default: Any) -> Any:
        if values:
            return rng.choice(values)
        return default

    def _generate_extra_components(self, solution: Dict[str, Any]) -> None:
        """Populate deterministic extra datapoints and conditions based on genome."""
        predefined_sets = self.config_file.get("predefined_sets", {}) or {}
        # --- FIX a: deterministic RNG per individual ---
        struct_keys = ["num_datapoints", "num_enter", "num_exit", "num_any_enter", "num_any_exit"]
        struct_vals = tuple(solution.get(k, 0) for k in struct_keys)
        seed = int(hashlib.sha256(str(struct_vals).encode()).hexdigest()[:16], 16)
        rng = random.Random(seed)

        # Helper pools
        transformers = predefined_sets.get("transformers", ["sma", "ema", "zlema"])
        columns = predefined_sets.get("columns", ["close", "open", "low", "high", "volume"])
        operators = predefined_sets.get("operators", ["<", ">"])

        def generate_datapoints(count: int) -> List[Dict[str, Any]]:
            datapoints: List[Dict[str, Any]] = []
            for _ in range(max(count, 0)):
                transformer = rng.choice(transformers)
                period = rng.randint(1, 300)
                name = f"{transformer}_{period}"
                datapoints.append({"name": name, "transformer": transformer, "args": [period]})
            return datapoints

        def generate_conditions(count: int, datapoint_names: List[str]) -> List[List[Any]]:
            conditions: List[List[Any]] = []
            pool = list(columns) + list(datapoint_names)
            pool = pool or list(columns)
            for _ in range(max(count, 0)):
                if not pool:
                    break
                pos1 = rng.choice(pool)
                pos2_candidates = [c for c in pool if c != pos1]
                pos2 = rng.choice(pos2_candidates or pool)
                operator = rng.choice(operators)
                lookback = rng.randint(1, 10)
                conditions.append([pos1, operator, pos2, lookback])
            return conditions

        # --- FIX e: cap extras ≤ 3 ---
        num_datapoints = min(self._to_int(solution.get("num_datapoints"), 0), 3)
        extra_datapoints = generate_datapoints(num_datapoints)
        solution[self.EXTRA_DATAPOINTS_KEY] = extra_datapoints

        base_dp_names = [dp.get("name") for dp in self.base_strategy.get("datapoints", []) if dp.get("name")]
        all_dp_names = base_dp_names + [dp["name"] for dp in extra_datapoints]

        solution[self.EXTRA_ENTER_KEY] = generate_conditions(
            min(self._to_int(solution.get("num_enter"), 0), 3), all_dp_names
        )
        solution[self.EXTRA_EXIT_KEY] = generate_conditions(
            min(self._to_int(solution.get("num_exit"), 0), 3), all_dp_names
        )
        solution[self.EXTRA_ANY_ENTER_KEY] = generate_conditions(
            min(self._to_int(solution.get("num_any_enter"), 0), 3), all_dp_names
        )
        solution[self.EXTRA_ANY_EXIT_KEY] = generate_conditions(
            min(self._to_int(solution.get("num_any_exit"), 0), 3), all_dp_names
        )

    def _run_oos_backtest(self, strategy, df_full):
        return split_backtest(strategy, df_full)

    def _nested_get(self, d: Dict, path: str, default=0):
        for k in path.split("."):
            d = d.get(k, {})
        return d if d != {} else default

    def _diversity_bonus(self, ind: Dict, pop: List[Dict]) -> float:
        """Hamming-like distance to 5 nearest neighbors."""
        if len(pop) < 6:
            return 0
        dists = []
        for other in pop:
            if other is ind:
                continue
            d = sum(a != b for a, b in zip(ind.keys(), other.keys()))
            d += sum(
                abs(ind.get(k, 0) - other.get(k, 0))
                for k in set(ind) | set(other)
                if isinstance(ind.get(k), (int, float))
            )
            dists.append(d)
        dists.sort()
        return sum(dists[:5]) / 5.0

    def _evaluate_population(self, population):
        tasks = [(solution, self._diversity_bonus(solution, self.population)) for solution in population]
        if self._executor is None:
            return list(map(evaluate_candidate, tasks))
        return list(self._executor.map(evaluate_candidate, tasks, chunksize=1))

    def _local_search(self, solution, result):
        """Bounded parallel coordinate search, using the population objective."""
        numeric = [g for g in self.genes if g.type in ("int", "float")]
        remaining = self.config.local_search_evaluations
        scale = 0.2
        while numeric and remaining > 0 and scale >= 0.01:
            proposals = []
            for gene in numeric:
                for direction in (-1, 1):
                    candidate = copy.deepcopy(solution)
                    delta = (gene.max_value - gene.min_value) * scale
                    value = min(gene.max_value, max(gene.min_value, solution[gene.name] + direction * delta))
                    candidate[gene.name] = int(round(value)) if gene.type == "int" else value
                    if candidate[gene.name] != solution[gene.name]:
                        self._generate_extra_components(candidate)
                        proposals.append(candidate)
            if not proposals:
                break
            # Rotate coordinates so a partial batch does not always favor early genes.
            random.shuffle(proposals)
            proposals = proposals[:remaining]
            scores = self._evaluate_population(proposals)
            remaining -= len(proposals)
            index = max(range(len(scores)), key=lambda i: scores[i][0])
            if scores[index][0] > result[0]:
                solution, result = proposals[index], scores[index]
            else:
                scale *= 0.5
        return solution, result

    def create_payload(self, event: str = "job_started", generation: int = 0) -> Dict:
        if not hasattr(self, "best_solution") or self.best_solution is None:
            strat = self.base_strategy
            summary = {}
        else:
            best_solution_tuples = [(k, v) for k, v in self.best_solution.items()]
            best_solution_tuples.sort(key=lambda x: x[0])
            strat = modify_strategy(
                self.base_strategy.copy(),
                best_solution_tuples,
                self.config_file.get("predefined_sets") or {},
            )
            strat = deep_convert_to_numeric(strat)

            df = get_kline(
                symbol=strat["symbol"],
                exchange=strat["exchange"],
                start=strat["start_date"],
                end=strat["end_date"],
                freq=strat["freq"],
            )
            backtest_results = run_backtest(backtest=strat, df=df)
            summary = backtest_results["summary"]
            strat = backtest_results["backtest"]

        duration = None
        estimated_time_remaining = None
        if hasattr(self, "start_time"):
            duration = datetime.datetime.now() - self.start_time
            if generation > 0:
                est = (duration * self.config.num_generations) / generation - duration
                estimated_time_remaining = str(datetime.timedelta(seconds=est.total_seconds()))
            duration = str(duration)

        diversity = self.calculate_diversity() if hasattr(self, "population") and self.population else None
        best_fitness = getattr(self, "best_fitness", 0)
        stagnation_counter = getattr(self, "stagnation_counter", 0)
        percent_complete = generation / self.config.num_generations if generation > 0 else 0

        return {
            "event": event,
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "config": self.config_file,
            "fitness": self.fitness,
            "strategy": strat,
            "fitness_weights": self.fitness,
            "percent_complete": percent_complete,
            "genes": [gene.__dict__ for gene in self.genes],
            "status": (
                "running"
                if event in ["job_started", "job_update"]
                else "completed" if event == "job_completed" else "failed"
            ),
            "elites": self.elites,
            "error": None,
            "best_fitness": best_fitness or 0,
            "current_generation": generation,
            "total_generations": self.config.num_generations,
            "duration": duration,
            "estimated_time_remaining": estimated_time_remaining,
            "diversity": diversity,
            "stagnation_counter": stagnation_counter,
            "generation_history": self.generation_history,
            "summary": summary,
        }

    def update_progress(self, payload: Dict[str, Any]) -> None:
        merged = payload
        merged = sanitize_for_json(merged)
        try:
            self.reporter.report(merged)
        except Exception as e:
            print(f"Reporter pipeline error: {e}")

    def create_initial_population(self) -> List[Dict[str, Any]]:
        population: List[Dict[str, Any]] = []
        for _ in range(self.config.sol_per_pop):
            solution: Dict[str, Any] = {}
            for gene in self.genes:
                if gene.type == "categorical":
                    if gene.categories:
                        solution[gene.name] = random.choice(gene.categories)
                    else:
                        values = self.config_file.get("predefined_sets", {}).get(gene.values_ref, [])
                        solution[gene.name] = random.choice(values) if values else "default"
                elif gene.type == "int":
                    solution[gene.name] = random.randint(int(gene.min_value), int(gene.max_value))
                elif gene.type == "float":
                    solution[gene.name] = random.uniform(gene.min_value, gene.max_value)
                elif gene.type == "boolean":
                    solution[gene.name] = random.choice([True, False])
                elif gene.type == "date":
                    args = getattr(gene, "args", []) or []
                    try:
                        min_date_str, max_date_str, min_days, max_days = args
                    except Exception:
                        min_date_str, max_date_str, min_days, max_days = (None, None, 1, 14)
                    now = datetime.datetime.now()
                    min_bound = datetime.datetime.fromisoformat(min_date_str) if min_date_str else None
                    max_bound = datetime.datetime.fromisoformat(max_date_str) if max_date_str else None
                    days1 = random.randint(int(min_days), int(max_days))
                    days2 = random.randint(int(min_days), int(max_days))
                    start_date = now - datetime.timedelta(days=days1)
                    end_date = start_date + datetime.timedelta(days=days2)
                    solution[gene.name] = _bounded_dates(start_date, end_date, min_bound, max_bound)
            self._generate_extra_components(solution)
            population.append(solution)
        return population

    def calculate_diversity(self) -> float:
        if not self.population:
            return 1.0

        feature_vectors: List[List[float]] = []
        for solution in self.population:
            vector: List[float] = []
            for gene in self.genes:
                value = solution.get(gene.name)
                if gene.type == "categorical":
                    categories = gene.categories or self.config_file.get("predefined_sets", {}).get(gene.values_ref, [])
                    vector.append(float(categories.index(value)) if value in categories else 0.0)
                elif gene.type == "date":
                    try:
                        start, end = value
                        vector.extend([float(start.timestamp()), float(end.timestamp())])
                    except Exception:
                        vector.extend([0.0, 0.0])
                else:
                    vector.append(float(value) if value is not None else 0.0)
            feature_vectors.append(vector)

        distances: List[float] = []
        for i in range(len(feature_vectors)):
            for j in range(i + 1, len(feature_vectors)):
                dist = np.linalg.norm(np.array(feature_vectors[i]) - np.array(feature_vectors[j]))
                distances.append(float(dist))
        return float(np.mean(distances)) if distances else 0.0

    def select_parents(self) -> List[Dict[str, Any]]:
        parents: List[Dict[str, Any]] = []
        sel = getattr(self.config, "parent_selection_type", "tournament").lower()
        if sel == "roulette":
            probs = _rank_scaled_probs(self.fitness_scores)
            for _ in range(self.config.num_parents_mating):
                r = random.random()
                acc = 0.0
                pick = 0
                for i, p in enumerate(probs):
                    acc += p
                    if r <= acc:
                        pick = i
                        break
                parents.append(self.population[pick])
        else:
            for _ in range(self.config.num_parents_mating):
                tournament_size = min(self.config.K_tournament, len(self.population))
                tournament = random.sample(list(range(len(self.population))), tournament_size)
                winner_idx = max(tournament, key=lambda i: self.fitness_scores[i])
                parents.append(self.population[winner_idx])
        return parents

    def crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Dict[str, Any]:
        child: Dict[str, Any] = {}
        for gene in self.genes:
            child[gene.name] = parent1[gene.name] if random.random() < 0.5 else parent2[gene.name]
        self._generate_extra_components(child)
        return child

    def mutate(self, solution: Dict[str, Any]) -> Dict[str, Any]:
        mutated = solution.copy()
        p = float(self.config.mutation_percent_genes)
        for gene in self.genes:
            if random.random() < p:
                if gene.type == "categorical":
                    categories = gene.categories or self.config_file.get("predefined_sets", {}).get(gene.values_ref, [])
                    mutated[gene.name] = _mutate_categorical(mutated.get(gene.name), categories)
                elif gene.type == "int":
                    mutated[gene.name] = random.randint(int(gene.min_value), int(gene.max_value))
                elif gene.type == "float":
                    mutated[gene.name] = random.uniform(gene.min_value, gene.max_value)
                elif gene.type == "boolean":
                    mutated[gene.name] = not mutated[gene.name]
                elif gene.type == "date":
                    args = getattr(gene, "args", []) or []
                    try:
                        min_date_str, max_date_str, min_days, max_days = args
                    except Exception:
                        min_date_str, max_date_str, min_days, max_days = (None, None, 1, 14)
                    now = datetime.datetime.now()
                    min_bound = datetime.datetime.fromisoformat(min_date_str) if min_date_str else None
                    max_bound = datetime.datetime.fromisoformat(max_date_str) if max_date_str else None
                    days1 = random.randint(int(min_days), int(max_days))
                    days2 = random.randint(int(min_days), int(max_days))
                    start_date = now - datetime.timedelta(days=days1)
                    end_date = start_date + datetime.timedelta(days=days2)
                    mutated[gene.name] = _bounded_dates(start_date, end_date, min_bound, max_bound)
        self._generate_extra_components(mutated)
        return mutated

    def save_winners(
        self, generation: int, winners: List[Dict[str, Any]], fitness_scores: List[float], metrics: Dict[str, Any]
    ) -> None:
        sorted_winners = sorted(zip(winners, fitness_scores), key=lambda x: x[1], reverse=True)
        best_winner, best_score = sorted_winners[0]

        solution_tuples = [(k, v) for k, v in best_winner.items()]
        strategy = modify_strategy(
            self.base_strategy.copy(),
            solution_tuples,
            self.config_file.get("predefined_sets") or {},
        )

        winner_data = {
            "strategy": strategy,
            "fitness_score": float(best_score),
            "genes": best_winner,
            "summary": metrics,
            "generation": generation,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        sanitized_data = sanitize_for_json(winner_data)
        full_path = os.path.join(self.winners_dir, "current.json")
        atomic_write_json(full_path, sanitized_data)

        if best_score >= self.best_fitness:
            self.best_fitness = best_score
            self.best_solution = best_winner
            best_path = os.path.join(self.winners_dir, "best.json")
            atomic_write_json(best_path, sanitized_data)
            elite_path = os.path.join(self.winners_dir, "elite.json")
            atomic_write_json(elite_path, sanitized_data)

    def refresh_population(self) -> None:
        print("Refreshing population due to stagnation...")
        diversity = self.calculate_diversity()
        refresh_percent = (
            max(0.3, min(0.7, self.config.refresh_percent))
            if diversity > 0.7
            else min(0.9, max(0.5, self.config.refresh_percent))
        )
        elite_percent = 1.0 - refresh_percent
        pop_size = len(self.population)
        elite_count = max(1, min(int(pop_size * elite_percent), self.config.elitism * 2))
        elite_indices = np.argsort(self.fitness_scores)[-elite_count:]
        elites = [copy.deepcopy(self.population[i]) for i in elite_indices]

        new_solutions = []
        if diversity > 0.7:
            for i in range(min(elite_count, 3)):
                elite = elites[i] if i < len(elites) else elites[0]
                for _ in range(2):
                    variant = copy.deepcopy(elite)
                    for gene in self.genes:
                        if random.random() < self.config.mutation_percent_genes * 0.25:
                            if gene.type == "categorical":
                                categories = gene.categories or self.config_file.get("predefined_sets", {}).get(
                                    gene.values_ref, []
                                )
                                variant[gene.name] = random.choice(categories)
                            elif gene.type == "int":
                                current = variant[gene.name]
                                range_size = (gene.max_value - gene.min_value) * 0.2
                                min_val = max(gene.min_value, current - range_size)
                                max_val = min(gene.max_value, current + range_size)
                                variant[gene.name] = random.randint(int(min_val), int(max_val))
                            elif gene.type == "float":
                                current = variant[gene.name]
                                range_size = (gene.max_value - gene.min_value) * 0.2
                                min_val = max(gene.min_value, current - range_size)
                                max_val = min(gene.max_value, current + range_size)
                                variant[gene.name] = random.uniform(min_val, max_val)
                            elif gene.type == "boolean":
                                if random.random() < 0.25:
                                    variant[gene.name] = not variant[gene.name]
                            elif gene.type == "date":
                                try:
                                    start_date, end_date = variant[gene.name]
                                    shift_start = datetime.timedelta(days=random.randint(-3, 3))
                                    shift_end = datetime.timedelta(days=random.randint(-3, 3))
                                    new_start = start_date + shift_start
                                    new_end = end_date + shift_end
                                    args = getattr(gene, "args", []) or []
                                    try:
                                        min_date_str, max_date_str, _, _ = args
                                    except Exception:
                                        min_date_str, max_date_str = None, None
                                    min_bound = datetime.datetime.fromisoformat(min_date_str) if min_date_str else None
                                    max_bound = datetime.datetime.fromisoformat(max_date_str) if max_date_str else None
                                    variant[gene.name] = _bounded_dates(new_start, new_end, min_bound, max_bound)
                                except Exception:
                                    pass
                    self._generate_extra_components(variant)
                    new_solutions.append(variant)

        new_solutions = new_solutions[:pop_size - len(elites)]
        remaining_count = pop_size - len(elites) - len(new_solutions)
        new_random_solutions = self.create_initial_population()[:remaining_count] if remaining_count else []
        self.population = new_random_solutions + new_solutions + elites
        self.fitness_scores = []
        self.stagnation_counter = int(self.stagnation_counter * (1 - refresh_percent))
        print(
            f"Population refreshed: {len(new_random_solutions)} new random, "
            f"{len(new_solutions)} elite variants, {len(elites)} elites."
        )

    def run(self) -> OptimizationResult:
        self._executor = None
        try:
            self.population = self.create_initial_population()
            self.start_time = datetime.datetime.now()

            seed = self.config_file.get("seed_genes")
            if seed:
                self.population[0] = copy.deepcopy(seed)
            worker_args = (self.base_strategy, self.fitness, self.config_file.get("predefined_sets") or {})
            initialize_worker(*worker_args)
            if self.config.use_parallel and self.config.parallel_processing > 1:
                self._executor = concurrent.futures.ProcessPoolExecutor(
                    max_workers=self.config.parallel_processing, mp_context=mp.get_context("spawn"),
                    initializer=initialize_worker, initargs=worker_args,
                )

            for generation in range(self.config.num_generations):
                generation_start = time.monotonic()
                fitness_scores_results = self._evaluate_population(self.population)
                population_seconds = time.monotonic() - generation_start
                self.fitness_scores = [r[0] for r in fitness_scores_results]
                metrics = [r[1] for r in fitness_scores_results]
                best_idx = np.argmax(self.fitness_scores)

                local_start = time.monotonic()
                if self.fitness_scores[best_idx] > self.best_fitness:
                    refined, refined_result = self._local_search(
                        copy.deepcopy(self.population[best_idx]), fitness_scores_results[best_idx],
                    )
                    self.population[best_idx] = refined
                    self.fitness_scores[best_idx], metrics[best_idx] = refined_result
                    self.best_solution = copy.deepcopy(refined)
                    self.best_fitness = refined_result[0]
                    self.stagnation_counter = 0
                    self.generations_without_improvement = 0
                else:
                    self.stagnation_counter += 1
                    self.generations_without_improvement += 1
                local_seconds = time.monotonic() - local_start
                print(f"Generation {generation + 1}: population={population_seconds:.2f}s "
                      f"local_search={local_seconds:.2f}s workers={self.config.parallel_processing}", flush=True)

                self.save_winners(generation, self.population, self.fitness_scores, metrics[best_idx])
                self.generation_history.append(
                    {
                        "generation": generation,
                        "population_seconds": population_seconds,
                        "local_search_seconds": local_seconds,
                        "best_fitness": self.best_fitness,
                        "avg_fitness": float(np.mean(self.fitness_scores)),
                        "diversity": self.calculate_diversity(),
                        "stagnation_counter": self.stagnation_counter,
                        "generations_without_improvement": self.generations_without_improvement,
                        "feasible_candidates": sum(m.get('feasible') is True for m in metrics),
                    }
                )

                if (self.config.early_stopping_patience > 0
                        and self.generations_without_improvement >= self.config.early_stopping_patience):
                    print(f"Early stopping at generation {generation}")
                    break

                if self.stagnation_counter >= self.config.stagnation_threshold:
                    self.refresh_population()
                    continue

                diversity = self.calculate_diversity()
                new_population: List[Dict[str, Any]] = []
                elite_indices = np.argsort(self.fitness_scores)[-self.config.elitism:]
                new_population.extend([self.population[i] for i in elite_indices])
                self.elites = [copy.deepcopy(self.population[i]) for i in elite_indices]

                seen = set(_genome_key(ind) for ind in new_population)
                target = self.config.sol_per_pop
                immigrant_quota = max(1, int(0.1 * target))

                while len(new_population) < target - immigrant_quota:
                    parents = self.select_parents()
                    child = self.crossover(parents[0], parents[1])
                    child = self.mutate(child)
                    key = _genome_key(child)
                    tries = 0
                    while key in seen and tries < 5:
                        child = self.mutate(child)
                        key = _genome_key(child)
                        tries += 1
                    if key in seen:
                        rand = self.create_initial_population()[0]
                        key = _genome_key(rand)
                        if key not in seen:
                            child = rand
                    new_population.append(child)
                    seen.add(key)

                for _ in range(immigrant_quota):
                    rand = self.create_initial_population()[0]
                    key = _genome_key(rand)
                    if key not in seen:
                        new_population.append(rand)
                        seen.add(key)
                    else:
                        tries = 0
                        cand = self.mutate(rand)
                        k2 = _genome_key(cand)
                        while k2 in seen and tries < 5:
                            cand = self.mutate(cand)
                            k2 = _genome_key(cand)
                            tries += 1
                        new_population.append(cand)
                        seen.add(k2)

                self.population = new_population
                payload = self.create_payload(event="job_update", generation=generation)
                self.update_progress(payload)

            if self.best_solution is None:
                raise ValueError("No valid solution found during optimization")

            best_solution_tuples = [(k, v) for k, v in self.best_solution.items()]
            best_solution_tuples.sort(key=lambda x: x[0])

            result = OptimizationResult(
                mapped_genes=best_solution_tuples,
                fitness=self.best_fitness,
                best_strategy=modify_strategy(
                    self.base_strategy.copy(),
                    best_solution_tuples,
                    self.config_file.get("predefined_sets") or {},
                ),
                started_at=self.started_at,
                completed_at=datetime.datetime.now(),
                generation_history=self.generation_history,
            )

            if self.api_url:
                try:
                    payload = self.create_payload(event="job_completed", generation=self.config.num_generations)
                    payload["percent_complete"] = 1
                    payload["estimated_time_remaining"] = "0"
                    self.update_progress(payload)
                except Exception as e:
                    print(f"Error sending job completed webhook: {e}")

            return result

        except Exception as e:
            if self.api_url:
                try:
                    payload = self.create_payload(
                        event="job_failed", generation=generation if "generation" in locals() else 0
                    )
                    payload["error"] = str(e)
                    payload["estimated_time_remaining"] = None
                    self.update_progress(payload)
                except Exception as webhook_error:
                    print(f"Error sending job failed webhook: {webhook_error}")
            raise e
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
