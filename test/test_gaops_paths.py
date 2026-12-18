"""Deterministic tests for legacy genome generation, scoring and reporting."""

import json
import random
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_trade.ml.legacy_evolution import genetic_algorithm as ga
from fast_trade.ml.legacy_evolution.models import GeneDefinition, OptimizationConfig


class FixedClock(datetime):
    @classmethod
    def now(cls):
        return cls(2025, 1, 10)


@pytest.fixture
def optimizer(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "ARCHIVE_PATH", str(tmp_path))
    monkeypatch.setattr(ga, "datetime", SimpleNamespace(datetime=FixedClock, timedelta=timedelta))
    return ga.GeneticAlgorithm({}, [], OptimizationConfig(num_generations=4, sol_per_pop=2), {}, "trial", config_file={})


def test_selection_helpers():
    assert ga._rank_scaled_probs([]) == []
    assert ga._rank_scaled_probs([8, -10, 0]) == pytest.approx([3 / 6, 1 / 6, 2 / 6])
    assert ga._mutate_categorical("a", []) == "a"
    assert ga._mutate_categorical("a", ["a"]) == "a"
    assert ga._mutate_categorical("a", ["a", "b"]) == "b"


def test_genome_key_normalizes_nested_sequences_and_dates():
    date = datetime(2024, 1, 1)
    key = ga._genome_key({"z": [{"b": (date,), "a": 3}], "x": 1})
    equivalent = ga._genome_key({"x": 1, "z": ({"a": 3, "b": [date.isoformat()]},)})
    assert {key: 10}[equivalent] == 10


def test_lookup_defaults(optimizer):
    rng = random.Random(0)
    assert optimizer._select_value(rng, ["close"], "open") == "close"
    assert optimizer._select_value(rng, [], "open") == "open"
    assert optimizer._nested_get({"oos": {"score": 0}}, "oos.score", -1) == 0
    assert optimizer._nested_get({}, "oos.score", -1) == -1


def test_extra_components_are_repeatable_and_capped(optimizer):
    optimizer.base_strategy = {"datapoints": [{"name": "base"}]}
    optimizer.config_file = {"predefined_sets": {"columns": ["low"], "transformers": ["ema"], "operators": [">"]}}
    counts = dict(num_datapoints="5.0", num_enter=4, num_exit=2, num_any_enter=1, num_any_exit=6)
    first, second = counts.copy(), counts.copy()
    optimizer._generate_extra_components(first)
    optimizer._generate_extra_components(second)
    assert first == second
    points = first[optimizer.EXTRA_DATAPOINTS_KEY]
    assert len(points) == 3
    for point in points:
        period, = point["args"]
        assert 1 <= period <= 300
        assert point["transformer"] == "ema"
        assert point["name"] == f"ema_{period}"
    pool = {"low", "base"} | {point["name"] for point in points}
    for key, count in [(optimizer.EXTRA_ENTER_KEY, 3), (optimizer.EXTRA_EXIT_KEY, 2),
                       (optimizer.EXTRA_ANY_ENTER_KEY, 1), (optimizer.EXTRA_ANY_EXIT_KEY, 3)]:
        assert len(first[key]) == count
        for left, op, right, lookback in first[key]:
            assert left != right and {left, right} <= pool
            assert op == ">" and 1 <= lookback <= 10


def test_no_conditions_without_operands(optimizer):
    optimizer.config_file = {"predefined_sets": {"columns": []}}
    solution = {"num_enter": 2, "num_datapoints": "invalid"}
    optimizer._generate_extra_components(solution)
    assert solution[optimizer.EXTRA_DATAPOINTS_KEY] == solution[optimizer.EXTRA_ENTER_KEY] == []


def test_initial_population_samples_gene_domains_and_clamps_dates(optimizer, monkeypatch):
    rng = random.Random(21)
    for method in ("randint", "choice", "uniform"):
        monkeypatch.setattr(ga.random, method, getattr(rng, method))
    optimizer.config_file = {"predefined_sets": {"columns": ["low", "open"]}}
    optimizer.genes = [
        GeneDefinition("average", "categorical", categories=["ema"]),
        GeneDefinition("column", "categorical", values_ref="columns"),
        GeneDefinition("missing", "categorical", values_ref="unknown"),
        GeneDefinition("period", "int", [2, 9]),
        GeneDefinition("weight", "float", [0.1, 0.5]),
        GeneDefinition("enabled", "boolean"),
        GeneDefinition("bounded", "date", ["2025-01-07", "2025-01-08", 5, 5]),
        GeneDefinition("zero", "date", [None, None, 0, 0]),
        GeneDefinition("fallback", "date"),
    ]
    population = optimizer.create_initial_population()
    assert len(population) == 2
    for item in population:
        assert item["average"] == "ema" and item["column"] in ("low", "open")
        assert item["missing"] == "default"
        assert isinstance(item["period"], int) and 2 <= item["period"] <= 9
        assert 0.1 <= item["weight"] <= 0.5
        assert isinstance(item["enabled"], bool)
        assert item["bounded"] == (datetime(2025, 1, 7), datetime(2025, 1, 8))
        assert item["zero"] == (datetime(2025, 1, 10), datetime(2025, 1, 11))
        start, end = item["fallback"]
        assert 1 <= (FixedClock.now() - start).days <= 14
        assert 1 <= (end - start).days <= 14
        assert item[optimizer.EXTRA_ENTER_KEY] == []


def test_pairwise_diversity_includes_categories_dates_and_missing_values(optimizer):
    assert optimizer.calculate_diversity() == 1
    optimizer.genes = [GeneDefinition("kind", "categorical", categories=["a", "b"]),
                       GeneDefinition("window", "date"), GeneDefinition("x", "int")]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    optimizer.population = [{"kind": "b", "window": (epoch, epoch + timedelta(seconds=2)), "x": 2}]
    assert optimizer.calculate_diversity() == 0
    optimizer.population.extend([{}, {}])
    # Two distances of sqrt(1 + 4 + 4), and one identical pair.
    assert optimizer.calculate_diversity() == 2


def test_evaluation_uses_five_nearest_population_neighbors(optimizer, monkeypatch):
    population = [{"x": x} for x in (0, 1, 2, 3, 4, 5, 100)]
    optimizer.population = population
    assert optimizer._diversity_bonus(population[0], population[:5]) == 0
    monkeypatch.setattr(ga, "evaluate_candidate", lambda task: (task[0]["x"], task[1]))
    optimizer._executor = None
    candidates = [population[0], population[1]]
    expected = [(0, 3), (1, 11 / 5)]
    assert optimizer._evaluate_population(candidates) == expected
    optimizer._executor = Mock()
    optimizer._executor.map.side_effect = lambda fn, tasks, chunksize: map(fn, tasks)
    assert optimizer._evaluate_population(candidates) == expected


def test_local_search_stops_when_integer_steps_round_away(optimizer):
    optimizer.genes = [GeneDefinition("x", "int", [0, 1])]
    optimizer._evaluate_population = Mock()
    assert optimizer._local_search({"x": 1}, (3, {})) == ({"x": 1}, (3, {}))
    optimizer._evaluate_population.assert_not_called()


def test_oos_forwards_strategy_and_frame(optimizer, monkeypatch):
    split = Mock(return_value=({"score": 1}, {"score": 2}))
    monkeypatch.setattr(ga, "split_backtest", split)
    frame = object()
    assert optimizer._run_oos_backtest({"period": 2}, frame) == split.return_value
    split.assert_called_once_with({"period": 2}, frame)


def test_startup_reports_sanitized_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "ARCHIVE_PATH", str(tmp_path))
    webhook = Mock()
    monkeypatch.setattr(ga, "WebhookReporter", webhook)
    ga.GeneticAlgorithm({"symbol": "TEST"}, [], OptimizationConfig(), {}, "run", api_url="mock")
    payload = json.loads((tmp_path / "run" / "payload.json").read_text())
    webhook.assert_called_once_with("mock")
    webhook.return_value.report.assert_called_once_with(payload)
    assert payload["event"] == "job_started" and payload["status"] == "running"
    assert payload["strategy"] == {"symbol": "TEST"} and payload["summary"] == {}
    assert payload["best_fitness"] is None and payload["percent_complete"] == 0


def test_update_backtests_sorted_winner_and_estimates_remaining_time(optimizer, monkeypatch):
    optimizer.best_solution = {"z": 1, "a": 2}
    optimizer.start_time = FixedClock.now() - timedelta(seconds=10)
    strategy = dict(symbol="TEST", exchange="local", start_date="start", end_date="end", freq="1h", period="3")
    modify = Mock(return_value=strategy)
    load = Mock()
    run = Mock(return_value={"summary": {"score": 5}, "backtest": {"period": 3}})
    monkeypatch.setattr(ga, "modify_strategy", modify)
    monkeypatch.setattr(ga, "get_kline", load)
    monkeypatch.setattr(ga, "run_backtest", run)
    payload = optimizer.create_payload("job_update", 1)
    modify.assert_called_once_with({}, [("a", 2), ("z", 1)], {})
    load.assert_called_once_with(symbol="TEST", exchange="local", start="start", end="end", freq="1h")
    run.assert_called_once_with(backtest=dict(strategy, period=3), df=load.return_value)
    assert payload["summary"] == {"score": 5} and payload["strategy"] == {"period": 3}
    assert payload["percent_complete"] == 0.25
    assert payload["duration"] == "0:00:10"
    assert payload["estimated_time_remaining"] == "0:00:30"


def test_reporter_failure_is_nonfatal(optimizer, capsys):
    optimizer.reporter = Mock()
    optimizer.reporter.report.side_effect = OSError("disk full")
    optimizer.update_progress({"score": float("nan")})
    optimizer.reporter.report.assert_called_once_with({"score": None})
    assert "Reporter pipeline error: disk full" in capsys.readouterr().out
