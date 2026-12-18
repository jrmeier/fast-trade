import json
import random
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_trade.ml.legacy_evolution import genetic_algorithm as ga
from fast_trade.ml.legacy_evolution.models import GeneDefinition, OptimizationConfig


@pytest.fixture
def optimizer(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "ARCHIVE_PATH", str(tmp_path))
    rng = random.Random(42)
    rng.Random = random.Random
    monkeypatch.setattr(ga, "random", rng)
    monkeypatch.setattr(ga, "initialize_worker", Mock())
    config = OptimizationConfig(
        sol_per_pop=3, elitism=1, num_parents_mating=2, local_search_evaluations=0,
    )
    return ga.GeneticAlgorithm(
        {}, [GeneDefinition("freq", "categorical", values_ref="intervals")],
        config, {}, "run", config_file={"predefined_sets": {"intervals": ["1h", "4h"]}},
    )


def test_rank_selection_and_crossover(optimizer, monkeypatch):
    first = {"freq": "1h", "num_enter": 0}
    second = {"freq": "4h", "num_enter": 2}
    optimizer.population = [first, second]
    optimizer.fitness_scores = [-100, -2]
    assert optimizer.select_parents() == [second, second]

    optimizer.config.parent_selection_type = "roulette"
    monkeypatch.setattr(ga.random, "random", iter([0.32, 0.34, 0.1, 0.9]).__next__)
    assert optimizer.select_parents() == [first, second]
    optimizer.genes.append(GeneDefinition("num_enter", "int"))
    child = optimizer.crossover(first, second)
    assert child["freq"] == "1h"
    assert len(child[optimizer.EXTRA_ENTER_KEY]) == child["num_enter"] == 2


@pytest.fixture
def mixed(optimizer, monkeypatch):
    optimizer.genes.extend([
        GeneDefinition("period", "int", [1, 11]),
        GeneDefinition("weight", "float", [0, 1]),
        GeneDefinition("enabled", "boolean"),
        GeneDefinition("window", "date", ["2025-01-09", "2025-01-10", 3, 5]),
        GeneDefinition("fallback", "date"),
    ])
    optimizer.config.mutation_percent_genes = 1
    monkeypatch.setattr(ga.random, "random", lambda: 0)
    monkeypatch.setattr(ga.random, "uniform", lambda low, high: high)
    return optimizer


def test_mutation_clamps_dates_and_repairs_empty_ranges(mixed, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls):
            return cls(2025, 1, 11)

    monkeypatch.setattr(ga, "datetime", SimpleNamespace(datetime=Clock, timedelta=timedelta))
    monkeypatch.setattr(ga.random, "randint", lambda low, high: high)
    original = {"freq": "1h", "period": 4, "weight": 0.5, "enabled": False}
    child = mixed.mutate(original)
    assert child["freq"] == "4h"
    assert (child["period"], child["weight"], child["enabled"]) == (11, 1, True)
    assert child["window"] == (datetime(2025, 1, 9), datetime(2025, 1, 10))
    assert child["fallback"] == (Clock.now() - timedelta(days=14), Clock.now())
    assert "window" not in original and original["enabled"] is False

    draws = iter([4, 5, 3, 1, 1])
    monkeypatch.setattr(ga.random, "randint", lambda low, high: next(draws))
    assert mixed.mutate(original)["window"] == (datetime(2025, 1, 9), datetime(2025, 1, 10))


def test_refresh_creates_nearby_variants_and_preserves_elite(mixed, monkeypatch):
    mixed.genes.append(GeneDefinition("invalid", "date"))
    start = datetime(2025, 1, 9)
    window = (start, start + timedelta(days=1))
    elite = dict(freq="4h", period=5, weight=0.5, enabled=True, window=window, fallback=window, invalid=None)
    mixed.population = [dict(elite, period=1), elite, dict(elite, period=10)]
    mixed.fitness_scores = [1, 5, 2]
    mixed.stagnation_counter = 8
    shifts = iter([-3, 3, 3, -3] * 2)
    monkeypatch.setattr(ga.random, "randint", lambda low, high: next(shifts) if low < 0 else high)
    monkeypatch.setattr(mixed, "create_initial_population", lambda: [elite.copy() for _ in range(3)])
    mixed.refresh_population()
    first, second, saved = mixed.population
    assert saved == elite and saved is not elite
    for variant in (first, second):
        assert variant["freq"] == "1h"
        assert (variant["period"], variant["weight"], variant["enabled"]) == (7, 0.7, False)
        assert variant["window"] == window
        assert variant["fallback"] == (start + timedelta(days=3), start + timedelta(days=4))
        assert variant["invalid"] is None
    assert mixed.fitness_scores == []
    assert mixed.stagnation_counter == 4


@pytest.mark.parametrize("periods", [(1, 10), (1, 1)])
def test_refresh_keeps_small_population_size(optimizer, periods):
    optimizer.genes = [GeneDefinition("period", "int")]
    optimizer.config.sol_per_pop = 2
    optimizer.population = [{"period": p} for p in periods]
    optimizer.fitness_scores = [0, 1]
    optimizer.refresh_population()
    assert len(optimizer.population) == 2
    assert optimizer.population[-1] == {"period": periods[1]}


def test_winner_files_track_generation_and_all_time_best(optimizer, tmp_path):
    winners = [{"freq": "1h"}, {"freq": "4h"}]
    optimizer.save_winners(0, winners, [1, 5], {"feasible": True})
    optimizer.save_winners(1, winners, [3, 2], {"feasible": False})
    directory = tmp_path / "run"
    current = json.loads((directory / "current.json").read_text())
    best = json.loads((directory / "best.json").read_text())
    assert best == json.loads((directory / "elite.json").read_text())
    assert best["strategy"]["freq"] == "4h"
    assert best["genes"] == optimizer.best_solution == winners[1]
    assert best["fitness_score"] == optimizer.best_fitness == 5
    assert current["generation"] == 1 and current["genes"] == winners[0]
    assert current["summary"] == {"feasible": False}


@pytest.fixture
def job(optimizer, monkeypatch):
    # Enable final status events after construction, without installing a webhook.
    optimizer.api_url = "offline"
    monkeypatch.setattr(optimizer, "create_payload", lambda **fields: fields)
    monkeypatch.setattr(optimizer, "update_progress", Mock())
    optimizer.config.num_generations = 5
    return optimizer


def test_seed_duplicate_retries_refresh_and_early_stop(job, monkeypatch):
    seed = {"freq": "4h"}
    job.config_file["seed_genes"] = seed
    job.config.stagnation_threshold = 1
    job.config.early_stopping_patience = 2
    initial = [{"freq": "1h"} for _ in range(3)]
    populations = Mock(side_effect=[initial, [{"freq": "1h"}], [seed.copy()]])
    monkeypatch.setattr(job, "create_initial_population", populations)
    mutate = Mock(side_effect=[seed.copy() for _ in range(7)] + [{"freq": "5Min"}])
    monkeypatch.setattr(job, "mutate", mutate)
    refresh = Mock()
    monkeypatch.setattr(job, "refresh_population", refresh)
    evaluated = []

    def evaluate(population):
        evaluated.append([item["freq"] for item in population])
        return [(5, {"feasible": True}), (1, {}), (3, {"feasible": False})]

    monkeypatch.setattr(job, "_evaluate_population", evaluate)
    result = job.run()
    assert initial[0] is not seed
    assert evaluated == [["4h", "1h", "1h"], ["4h", "1h", "5Min"], ["4h", "1h", "5Min"]]
    assert mutate.call_count == 8
    refresh.assert_called_once_with()
    assert result.mapped_genes == [("freq", "4h")]
    assert result.best_strategy["freq"] == "4h" and result.fitness == 5
    assert [row["generations_without_improvement"] for row in result.generation_history] == [0, 1, 2]
    assert all(row["avg_fitness"] == 3 and row["feasible_candidates"] == 1 for row in result.generation_history)
    update, completed = [call.args[0] for call in job.update_progress.call_args_list]
    assert update == {"event": "job_update", "generation": 0}
    assert completed["event"] == "job_completed" and completed["percent_complete"] == 1
    assert completed["estimated_time_remaining"] == "0"


def test_unique_immigrant_and_completion_error(job, monkeypatch, capsys):
    job.config.num_generations = 1
    job.config.sol_per_pop = 2
    populations = [[{"freq": "1h"}, {"freq": "4h"}], [{"freq": "5Min"}]]
    monkeypatch.setattr(job, "create_initial_population", Mock(side_effect=populations))
    monkeypatch.setattr(job, "_evaluate_population", lambda pop: [(1, {}), (2, {})])
    job.update_progress.side_effect = [None, RuntimeError("offline")]
    assert job.run().fitness == 2
    assert job.population == [{"freq": "4h"}, {"freq": "5Min"}]
    assert "Error sending job completed webhook: offline" in capsys.readouterr().out


def test_empty_run_reports_original_error_and_closes_pool(job, monkeypatch, capsys):
    job.config.num_generations = 0
    job.config.use_parallel = True
    pool = Mock()
    monkeypatch.setattr(ga.concurrent.futures, "ProcessPoolExecutor", pool)
    job.update_progress.side_effect = RuntimeError("offline")
    with pytest.raises(ValueError, match="No valid solution") as error:
        job.run()
    job.update_progress.assert_called_once_with({
        "event": "job_failed", "generation": 0, "error": str(error.value), "estimated_time_remaining": None,
    })
    assert "Error sending job failed webhook: offline" in capsys.readouterr().out
    pool.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)


def test_date_windows_respect_past_upper_bound():
    last = datetime(2020, 1, 15)
    late = datetime(2021, 1, 1)
    assert ga._bounded_dates(late, late, None, last) == (last - timedelta(days=1), last)
    with pytest.raises(ValueError, match="bounds"):
        ga._bounded_dates(late, late, last, last)
