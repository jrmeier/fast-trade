"""Small actual-PyGAD campaigns and bounded state/accounting regressions."""

import copy
from datetime import datetime, timedelta
import fcntl
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import yaml

from fast_trade.ml.exotic_search import build_feature_bank

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_pygad_large.py"
specification = importlib.util.spec_from_file_location("pygad_large", SCRIPT)
large = importlib.util.module_from_spec(specification)
specification.loader.exec_module(large)


@pytest.fixture(scope="module")
def bank():
    n = 1500
    t = np.arange(n)
    close = 100 * np.exp(.0002 * t + .05 * np.sin(t / 7))
    return build_feature_bank(pl.DataFrame({
        "date": [datetime(2020, 1, 1) + timedelta(days=i) for i in range(n)],
        "open": close, "high": close * 1.01, "low": close * .99, "close": close,
        "volume": 1000 + 50 * np.sin(t / 3)}))


@pytest.fixture
def config():
    spec = yaml.safe_load((SCRIPT.parent.parent / "research/campaigns/pygad_large_example.yml").read_text())
    spec.update(assets=["BTC"], seeds=[17], workers=1,
                training_folds=[["2021-01-01", "2021-01-15"], ["2021-01-15", "2021-02-01"]])
    spec["genetic_algorithm"].update(population=12, generations=3, parents=4, tournament_size=3, keep_elitism=2)
    spec["execution"].update(cache_capacity=8, elite_capacity=4, checkpoint_every=2, batch_size=4,
                             max_job_seconds=120, memory_budget_bytes=10000000000)
    spec["fitness"]["minimum_completed_round_trips_across_training_folds"] = 0
    return spec


def identity(seed=17):
    return dict(prepared_sha256="synthetic-pinned-spec", asset="BTC", seed=seed, checkpoint_schema=1)


def evaluator(rules):
    # Stable causal-independent arithmetic fixture, with ties and actual infeasible paths.
    value = rules["e0_feature"].to_numpy() % 5
    metrics = np.tile([1., 5., 2., 0.], (len(rules), 2, 1))
    metrics[:, :, 0] += value[:, None] * .03
    return metrics, None


def lightweight(monkeypatch):
    monkeypatch.setattr(large, "evaluate_folds", lambda bank, rules, folds, costs: evaluator(rules))
    monkeypatch.setattr(large, "evaluate_rules", lambda *args, **kwargs: None)


def test_bounded_scalar_lru_top_and_neutral_gene_equivalence(bank, config):
    codec = large.Codec(bank)
    cache = large.BoundedFitness(codec, evaluator, config)
    neutral = np.zeros((3, 28), dtype=np.int64)
    neutral[1, 21:24] = [1, 1, 1]
    neutral[2, 24] = 1
    first = cache.evaluate(neutral)
    assert first[0] == first[1]
    assert cache.counts["evaluator_rows"] == 2 and cache.counts["cache_hits"] == 1
    np.testing.assert_array_equal(first, cache.evaluate(neutral))
    assert cache.counts["evaluator_rows"] == 2
    rng = np.random.default_rng(123)
    for _ in range(25):
        cache.evaluate(codec.sample(rng, 12))
        assert len(cache.cache) <= 8 and len(cache.elite) <= 4
        assert all(len(value) == 2 and isinstance(value[0], float) and isinstance(value[1], bool)
                   for value in cache.cache.values())
    snapshot = cache.snapshot()
    restored = large.BoundedFitness(codec, evaluator, config, snapshot)
    assert restored.snapshot() == snapshot
    assert list(restored.cache) == list(cache.cache)
    assert cache.top() == sorted(cache.top(), key=lambda r: (-r["score"], tuple(r["phenotype"])))


def test_evicted_repeated_candidates_count_again_and_uncached_random_duplicates(bank, config):
    small = copy.deepcopy(config); small["execution"]["cache_capacity"] = 1
    codec = large.Codec(bank)
    cache = large.BoundedFitness(codec, evaluator, small)
    a = np.zeros((1, 28), int); b = a.copy(); b[0, 24] = 1
    for genes in (a, b, a): cache.evaluate(genes)
    assert cache.counts["evaluator_rows"] == 3 and len(cache.cache) == 1
    cache.evaluate(np.repeat(a, 4, axis=0), cache=False)
    assert cache.counts["evaluator_rows"] == 7


def test_precall_progress_failure_never_counts_an_evaluator_call(bank, config):
    called = []

    def fail(*args): raise OSError("intent was not persisted")

    cache = large.BoundedFitness(large.Codec(bank), lambda rules: called.append(len(rules)) or evaluator(rules),
                                 config, progress=fail)
    with pytest.raises(OSError):
        cache.evaluate(cache.codec.sample(np.random.default_rng(1), 12))
    assert called == []
    assert cache.counts["evaluator_rows"] == cache.counts["evaluator_calls"] == cache.counts["failed_rows"] == 0
    assert not cache.cache and not cache.elite


def test_evaluator_failure_counts_actual_rows_and_fails_closed(bank, config, tmp_path, monkeypatch):
    codec = large.Codec(bank)
    passed = []

    def fail(rules):
        passed.append(len(rules))
        raise FloatingPointError("invalid synthetic fitness")

    cache = large.BoundedFitness(codec, fail, config)
    with pytest.raises(FloatingPointError):
        cache.evaluate(codec.sample(np.random.default_rng(1), 12))
    assert cache.counts["evaluator_rows"] == cache.counts["failed_rows"] == sum(passed) == 4
    lightweight(monkeypatch)
    monkeypatch.setattr(large, "evaluate_folds", lambda *args: fail(args[1]))
    with pytest.raises(FloatingPointError):
        large.run_job(tmp_path, identity(), bank, config, 17)
    failed = large.read_envelope(tmp_path / "final.json", identity())
    assert failed["status"] == "failed" and failed["counts"]["failed_rows"] == 4
    assert large.run_job(tmp_path, identity(), bank, config, 17) == failed


def test_actual_pygad_and_clean_resume_match_every_state_and_selection(bank, config, tmp_path, monkeypatch):
    lightweight(monkeypatch)
    real = large.pygad.GA
    transitions = []

    class Actual(real):
        def __init__(self, **kwargs):
            transitions.append(kwargs["random_seed"])
            assert kwargs["num_generations"] == 1 and kwargs["save_solutions"] is False
            assert kwargs["save_best_solutions"] is False and kwargs["parallel_processing"] is None
            super().__init__(**kwargs)

    monkeypatch.setattr(large.pygad, "GA", Actual)
    a, b = tmp_path / "full", tmp_path / "resume"
    full = large.run_job(a, identity(), bank, config, 17)
    paused = large.run_job(b, identity(), bank, config, 17, max_steps=2)
    assert paused["status"] == "paused" and paused["generation"] == 1
    resumed = large.run_job(b, identity(), bank, config, 17)
    assert len(transitions) == 6 and full["actual_pygad_transitions"] == 3
    assert full["winners"] == resumed["winners"] and full["counts"] == resumed["counts"]
    assert full["top16"] == resumed["top16"]
    x, y = (large.load_checkpoint(folder, identity()) for folder in (a, b))
    assert x == y
    assert full["counts"]["ga"]["evaluator_rows"] == full["counts"]["random"]["evaluator_rows"]
    assert full["initial_population_sha256"] == resumed["initial_population_sha256"]
    before = (a / "final.json").read_bytes()
    monkeypatch.setattr(large, "evaluate_folds", lambda *args: pytest.fail("Already-completed result must not evaluate"))
    assert large.run_job(a, identity(), bank, config, 17) == full
    assert (a / "final.json").read_bytes() == before


def test_shared_duplicate_initial_population_still_has_exact_paired_budget(bank, config, tmp_path, monkeypatch):
    lightweight(monkeypatch)
    original = large.Codec.sample

    def initial(self, rng, count):
        return np.zeros((count, 28), dtype=np.int64) if count == config["genetic_algorithm"]["population"] else \
            original(self, rng, count)

    monkeypatch.setattr(large.Codec, "sample", initial)
    result = large.run_job(tmp_path, identity(), bank, config, 17)
    assert result["counts"]["ga"]["evaluator_rows"] == result["counts"]["random"]["evaluator_rows"]
    assert result["counts"]["ga"]["cache_hits"] > 0


def test_postpublication_warning_preserves_completed_result_and_checkpoint(bank, config, tmp_path, monkeypatch):
    lightweight(monkeypatch)
    original = large.atomic

    def warning(path, value, **kwargs):
        original(path, value, **kwargs)
        if Path(path).name == "final.json": raise OSError("injected after final publication")

    monkeypatch.setattr(large, "atomic", warning)
    result = large.run_job(tmp_path, identity(), bank, config, 17)
    assert result["status"] == "completed"
    assert large.load_checkpoint(tmp_path, identity())["phase"] == "done"
    assert large.read_envelope(tmp_path / "final.json", identity()) == result
    assert "completed_publication_warning" in (tmp_path / "progress.jsonl").read_text()
    assert large.run_job(tmp_path, identity(), bank, config, 17) == result


def test_prepublication_failure_preserves_completed_method_counts_and_phase(bank, config, tmp_path, monkeypatch):
    lightweight(monkeypatch)
    original = large.atomic
    evaluated_rows, attempts = [], []

    def evaluated(b, rules, folds, costs):
        evaluated_rows.append(len(rules))
        return evaluator(rules)

    def fail_once(path, value, **kwargs):
        if Path(path).name == "final.json" and not attempts:
            attempts.append(True)
            raise OSError("injected before completed final publication")
        original(path, value, **kwargs)

    monkeypatch.setattr(large, "evaluate_folds", evaluated)
    monkeypatch.setattr(large, "atomic", fail_once)
    with pytest.raises(OSError, match="before completed final"):
        large.run_job(tmp_path, identity(), bank, config, 17)
    failed = large.read_envelope(tmp_path / "final.json", identity())
    state = large.load_checkpoint(tmp_path, identity())
    completed = {method: result["counts"] for method, result in state["results"].items()}
    assert failed["status"] == "failed" and failed["phase"] == state["failure_phase"] == "done"
    assert set(state["results"]) == {"ga", "random"} and state["active"] is None
    assert failed["counts"] == failed["completed_method_counts"] == completed
    assert sum(counts["evaluator_rows"] for counts in completed.values()) == sum(evaluated_rows) > 0
    assert completed["ga"]["evaluator_rows"] == completed["random"]["evaluator_rows"]
    assert all(result["winner"] and result["top16"] for result in state["results"].values())
    receipt = json.loads((tmp_path / "progress.jsonl").read_text().splitlines()[-1])
    assert receipt["counts"] == completed and receipt["phase"] == "done"
    before = sum(evaluated_rows)
    assert large.run_job(tmp_path, identity(), bank, config, 17) == failed
    assert sum(evaluated_rows) == before


def test_checkpoint_rollback_counts_replayed_work_and_preserves_top_archive(bank, config, tmp_path, monkeypatch):
    lightweight(monkeypatch)
    large.run_job(tmp_path, identity(), bank, config, 17, max_steps=2)
    prior = (tmp_path / "checkpoint.previous.json").read_bytes()
    (tmp_path / "checkpoint.latest.json").write_bytes(prior)
    result = large.run_job(tmp_path, identity(), bank, config, 17)
    assert result["counts"]["ga"]["replayed_evaluator_rows"] > 0
    assert result["counts"]["ga"]["evaluator_rows"] == result["counts"]["random"]["evaluator_rows"]
    assert "replayed_rows" in (tmp_path / "progress.jsonl").read_text()


def test_checkpoint_corruption_identity_and_process_lock_refusal(bank, config, tmp_path):
    state = large.new_state(large.Codec(bank), config, 17)
    large.save_checkpoint(tmp_path, identity(), state)
    state["generation"] = 1
    large.save_checkpoint(tmp_path, identity(), state)
    assert (tmp_path / "checkpoint.previous.json").exists()
    with pytest.raises(ValueError, match="identity drift"):
        large.load_checkpoint(tmp_path, identity(19))
    (tmp_path / "checkpoint.latest.json").write_text('{"broken":')
    with pytest.raises(json.JSONDecodeError): large.load_checkpoint(tmp_path, identity())
    lockdir = tmp_path / "locked"; lockdir.mkdir()
    with (lockdir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError): large.run_job(lockdir, identity(), bank, config, 17)


def test_no_heldout_fitness_and_spec_guards(bank, config, tmp_path, monkeypatch):
    source = large.training_bank(bank, config)
    assert source.dates[-1] < np.datetime64("2024-01-01", "us").astype(int)
    seen = []
    original = large.evaluate_folds

    def guarded(b, rules, folds, costs):
        assert b.dates[-1] < np.datetime64("2024-01-01", "us").astype(int)
        assert all(stop <= "2024-01-01" for _, stop in folds)
        seen.append(len(rules))
        return original(b, rules, folds, costs)

    monkeypatch.setattr(large, "evaluate_folds", guarded)
    result = large.run_job(tmp_path, identity(), source, config, 17)
    assert result["status"] == "completed"
    assert sum(seen) == sum(result["counts"][m]["evaluator_rows"] for m in ("ga", "random"))
    for path in [("execution", "cache_capacity"), ("genetic_algorithm", "population"), ("fitness", "infeasible_score")]:
        changed = copy.deepcopy(config); del changed[path[0]][path[1]]
        with pytest.raises(ValueError, match="Missing"): large.validate_spec(changed)
    bad = copy.deepcopy(config); bad["training_folds"] = [["2024-01-01", "2025-01-01"]]
    with pytest.raises(ValueError, match="2021-2023"): large.validate_spec(bad)


def test_source_drift_and_spawn_cli_selection_binding(bank, config, tmp_path):
    folder = tmp_path / "pilot"; banks = folder / "banks"; banks.mkdir(parents=True)
    path = banks / "BTC.pickle"; path.write_bytes(pickle.dumps(bank))
    (folder / "prepared.json").write_text(json.dumps({"bank_sha256": {"BTC": large.sha(path)}}))
    config["bank_dir"] = str(banks)
    config_path = tmp_path / "config.yml"; config_path.write_text(yaml.safe_dump(config))
    out = tmp_path / "run"
    for args in (["prepare", "--config", str(config_path), "--out", str(out)],
                 ["run", "--out", str(out), "--workers", "1"]):
        process = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=45)
        assert process.returncode == 0, process.stdout + process.stderr
    selected = json.loads((out / "training_selected_winners.json").read_text())
    assert len(selected["results"]) == 1 and selected["evaluation_performed"] is False
    pair = selected["results"][0]
    assert set(pair["winners"]) == {"ga", "random"}
    assert all(set(large.RULE_SCHEMA) == set(w["rule"]) for w in pair["winners"].values())
    before = (out / "training_selected_winners.json").read_bytes()
    process = subprocess.run([sys.executable, str(SCRIPT), "run", "--out", str(out), "--workers", "1"],
                             capture_output=True, text=True, timeout=10)
    assert process.returncode == 0 and "already_completed" in process.stdout
    assert (out / "training_selected_winners.json").read_bytes() == before
    manifest = json.loads((out / "prepared.json").read_text())
    config_path.write_text("changed")
    with pytest.raises(ValueError, match="Frozen source/spec/bank changed"): large.verify_pins(manifest)
