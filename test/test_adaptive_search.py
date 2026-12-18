"""Synthetic-only search, inner-selection isolation and durable accounting tests."""

import copy
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import threading

import numpy as np
import pytest

from fast_trade.ml.adaptive_portfolio import PortfolioPanel

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_adaptive_search.py"
specification = importlib.util.spec_from_file_location("adaptive_search", SCRIPT)
search = importlib.util.module_from_spec(specification)
specification.loader.exec_module(search)


@pytest.fixture
def panel():
    n, a = 80, 2
    t = np.arange(n)[:, None]
    opens = 100 * np.exp(.001 * t + .02 * np.sin(t / 5 + np.arange(a)))
    closes = opens * (1 + .002 * np.cos(t / 4))
    targets = np.ones((n, a, 50), dtype=np.uint8); targets[:, :, 0] = 0
    features = np.zeros((n, a, 4)); features[:, :, 0] = .4; features[:, :, 2] = .05
    return PortfolioPanel(np.datetime64("2021-01-01") + np.arange(n), opens, closes, targets,
                          features, ("ONE", "TWO"), np.full((n, a), .3))


@pytest.fixture
def config():
    return dict(training_folds=[[10, 20], [20, 30], [30, 40], [40, 50], [50, 60]], inner_bounds=[60, 80],
                costs=dict(fee=.006, slip=.0002), workers=1,
                genetic_algorithm=dict(population=12, generations=3, parents=4, selection="tournament",
                                       tournament_size=3, crossover="uniform", mutation="random",
                                       mutation_percent_genes=20, keep_elitism=2),
                execution=dict(cache_capacity=8, elite_capacity=4, checkpoint_every=2, batch_size=4,
                               max_job_seconds=60, memory_budget_bytes=10000000000))


def fake_metrics(panel, genes, folds, fee, slip):
    cash = np.asarray(genes)[:, 32] == 0
    inner = folds == [[60, 80]]
    eq = np.where(cash, 1., .95 if inner else 1.1 + np.asarray(genes)[:, 0] * .01)
    metrics = np.zeros((len(genes), len(folds), 4))
    metrics[:, :, 0] = eq[:, None]
    metrics[:, :, 1] = np.where(cash, 0., 1.)[:, None]
    metrics[:, :, 2] = np.where(cash, 0., .3)[:, None]
    return metrics


def stub(monkeypatch):
    monkeypatch.setattr(search.core, "evaluate_training", fake_metrics)


def test_bounded_canonical_cash_cache_and_no_min_trade_filter(panel, config):
    codec = search.Codec()
    fit = search.BoundedFitness(codec, lambda genes: fake_metrics(panel, genes, config["training_folds"], .006, .0002), config)
    genes = np.zeros((3, 40), dtype=np.int64); genes[1, :32] = 1; genes[2, 32] = 1
    scores = fit.evaluate(genes)
    assert scores[0] == scores[1] == 0 and scores[2] > 0
    assert fit.counts["evaluator_rows"] == 2 and fit.counts["cache_hits"] == 1
    rng = np.random.default_rng(23)
    for _ in range(15):
        fit.evaluate(codec.sample(rng, 12))
        assert len(fit.cache) <= 8 and len(fit.elite) <= 4
        assert all(len(v) == 2 and isinstance(v[0], float) for v in fit.cache.values())
    assert all(r["feasible"] for r in fit.top())  # zero transactions are permitted


def test_raw_cash_latent_genes_survive_sampling_but_share_canonical_cache(panel, config):
    codec = search.Codec()
    raw = codec.sample(np.random.default_rng(123), 100)
    expected = np.random.default_rng(123).integers(0, codec.sizes, size=(100, 40), dtype=np.int64)
    np.testing.assert_array_equal(raw, expected)
    cash = raw[raw[:, 32] == 0]
    assert len(cash) > 1 and np.any(cash[:, :32] != 0)
    np.testing.assert_array_equal(search.core.canonical_genes(cash), np.zeros_like(cash))
    passed = []

    def evaluator(genes):
        passed.append(genes.copy())
        return fake_metrics(panel, genes, config["training_folds"], .006, .0002)

    fit = search.BoundedFitness(codec, evaluator, config)
    scores = fit.evaluate(cash)
    assert np.all(scores == 0) and fit.counts["evaluator_rows"] == 1
    np.testing.assert_array_equal(passed[0], np.zeros((1, 40), dtype=np.int64))
    fit.evaluate(cash[::-1])
    assert fit.counts["evaluator_rows"] == 1 and fit.top()[0]["genes"] == [0] * 40
    for rng, count in [(None, 1), (np.random.default_rng(1), -1), (np.random.default_rng(1), True)]:
        with pytest.raises(ValueError): codec.sample(rng, count)


def test_ga_and_random_share_the_exact_raw_initial_population(panel, config, tmp_path, monkeypatch):
    stub(monkeypatch)
    samples = []
    original = search.Codec.sample

    def observed(self, rng, count):
        genes = original(self, rng, count)
        if count == config["genetic_algorithm"]["population"]:
            samples.append(genes.copy())
        return genes

    monkeypatch.setattr(search.Codec, "sample", observed)
    result = search.run_pair(tmp_path, {"shared_raw_initial": True}, panel, config, 17)
    assert len(samples) == 3  # checkpoint population, GA initial scoring, random initial scoring
    np.testing.assert_array_equal(samples[0], samples[1])
    np.testing.assert_array_equal(samples[0], samples[2])
    expected = np.random.default_rng(17).integers(0, search.Codec.sizes, size=(12, 40), dtype=np.int64)
    np.testing.assert_array_equal(samples[0], expected)
    assert search.load_checkpoint(tmp_path, result["identity"])["initial_population_sha256"] == \
        hashlib.sha256(expected.tobytes()).hexdigest()


def test_fitness_is_physically_truncated_inner_held_back_and_cash_wins(panel, config, tmp_path, monkeypatch):
    calls = []

    def guarded(p, genes, folds, fee, slip):
        calls.append((len(p.dates), copy.deepcopy(folds), len(genes)))
        if folds == config["training_folds"]:
            assert len(p.dates) == 60 and p.annual_vol.shape == (60, 2)
            assert p.opens.base is None and p.annual_vol.base is None
        elif folds == [config["inner_bounds"]]:
            assert len(p.dates) == 80
        return fake_metrics(p, genes, folds, fee, slip)

    monkeypatch.setattr(search.core, "evaluate_training", guarded)
    result = search.run_pair(tmp_path, {"test": "isolation"}, panel, config, 17)
    assert result["status"] == "completed" and result["generations"] == 3
    for method in ("ga", "random"):
        m = result["methods"][method]
        assert m["inner_selected"]["genes"] == [0] * 40 and m["inner_selected"]["inner_utility"] == 0
        assert len(m["top16"]) <= 4 and len(m["inner_candidates"]) <= 5
        assert m["inner_counts"]["evaluator_calls"] == 1 and m["inner_counts"]["failed_rows"] == 0
    assert sum(n for _, f, n in calls if f == config["training_folds"]) == sum(
        m["fitness_counts"]["evaluator_rows"] for m in result["methods"].values())
    assert sum(n for _, f, n in calls if f == [config["inner_bounds"]]) == sum(
        m["inner_counts"]["evaluator_rows"] for m in result["methods"].values())
    assert result["counts"]["ga"]["fitness"]["evaluator_rows"] == result["counts"]["random"]["fitness"]["evaluator_rows"]


@pytest.mark.parametrize("pause", [2, 7])
def test_actual_pygad_exact_pause_resume_ga_and_random(panel, config, tmp_path, monkeypatch, pause):
    stub(monkeypatch)
    full = search.run_pair(tmp_path / "full", {"job": 1}, panel, config, 17)
    paused = search.run_pair(tmp_path / "resumed", {"job": 1}, panel, config, 17, max_steps=pause)
    assert paused["status"] == "paused"
    resumed = search.run_pair(tmp_path / "resumed", {"job": 1}, panel, config, 17)
    assert full["methods"] == resumed["methods"] and full["counts"] == resumed["counts"]
    assert full["winners"] == resumed["winners"]
    assert search.load_checkpoint(tmp_path / "full", full["identity"]) == search.load_checkpoint(
        tmp_path / "resumed", resumed["identity"])
    before = (tmp_path / "resumed/final.json").read_bytes()
    monkeypatch.setattr(search.core, "evaluate_training", lambda *args: pytest.fail("No repeated completed evaluation"))
    assert search.run_pair(tmp_path / "resumed", {"job": 1}, panel, config, 17) == resumed
    assert (tmp_path / "resumed/final.json").read_bytes() == before


def test_explicit_cash_is_seventeenth_inner_candidate_and_receipt_reused(panel, config, tmp_path, monkeypatch):
    stub(monkeypatch)
    config["execution"]["elite_capacity"] = 16
    candidates = []
    for i in range(16):
        genes = [0] * 40; genes[32] = i // 6 + 1; genes[0] = i % 6
        candidates.append(dict(genes=genes, phenotype=genes, score=1., feasible=True))
    state = dict(results={"ga": {"top16": candidates}}, inner_counts={"ga": dict(evaluator_rows=0, evaluator_calls=0, failed_rows=0)})
    result = search.select_inner(tmp_path, {"inner": 1}, state, panel, config, "ga", lambda *args: None)
    assert len(result["candidates"]) == result["counts"]["evaluator_rows"] == 17
    assert result["selected"]["genes"] == [0] * 40 and result["explicit_cash_added"]
    monkeypatch.setattr(search.core, "evaluate_training", lambda *args: pytest.fail("Inner receipt must be reused"))
    assert search.select_inner(tmp_path, {"inner": 1}, state, panel, config, "ga", lambda *args: None) == result


def test_preinvoke_persistence_and_evaluator_failure_counters(panel, config, tmp_path, monkeypatch):
    calls = []

    def persist(*args): raise OSError("pre-call intent failure")

    fit = search.BoundedFitness(search.Codec(), lambda g: calls.append(len(g)), config, progress=persist)
    with pytest.raises(OSError): fit.evaluate(search.Codec().sample(np.random.default_rng(1), 12))
    assert fit.counts["evaluator_rows"] == fit.counts["evaluator_calls"] == 0 and calls == []

    def broken(p, genes, folds, fee, slip):
        if folds == config["training_folds"]:
            calls.append(len(genes)); raise ValueError("numerical fitness failure")
        return fake_metrics(p, genes, folds, fee, slip)

    monkeypatch.setattr(search.core, "evaluate_training", broken)
    with pytest.raises(ValueError, match="numerical"):
        search.run_pair(tmp_path, {"failure": 1}, panel, config, 17)
    raw = json.loads((tmp_path / "final.json").read_text())
    failure = raw["payload"]
    assert failure["active_fitness_counts"]["evaluator_rows"] == sum(calls) > 0
    assert failure["active_fitness_counts"]["failed_rows"] == sum(calls)


@pytest.mark.parametrize("after", [False, True])
def test_final_publication_faults_preserve_completed_counts(panel, config, tmp_path, monkeypatch, after):
    stub(monkeypatch)
    original, triggered = search.atomic, []

    def fault(path, value, **kwargs):
        if Path(path).name == "final.json" and not triggered:
            triggered.append(True)
            if after: original(path, value, **kwargs)
            raise OSError("final publication injected failure")
        original(path, value, **kwargs)

    monkeypatch.setattr(search, "atomic", fault)
    if after:
        result = search.run_pair(tmp_path, {"pub": 1}, panel, config, 17)
        assert result["status"] == "completed"
        state = search.load_checkpoint(tmp_path, result["identity"])
        assert state["phase"] == "done"
    else:
        with pytest.raises(OSError): search.run_pair(tmp_path, {"pub": 1}, panel, config, 17)
        receipt = json.loads((tmp_path / "final.json").read_text())
        result = receipt["payload"]
        assert result["phase"] == "done" and result["failure_stage"] == "final_publication"
        assert all(c["evaluator_rows"] > 0 for c in result["completed_method_counts"].values())
        assert all(c["evaluator_rows"] > 0 for c in result["inner_counts"].values())
        state = search.load_checkpoint(tmp_path, receipt["identity"])
        assert set(state["results"]) == {"ga", "random"}


def test_unknown_inner_call_refuses_duplicate_scoring(panel, config, tmp_path, monkeypatch):
    stub(monkeypatch)
    paused = search.run_pair(tmp_path, {"uncertain": 1}, panel, config, 17, max_steps=4)
    assert paused["phase"] == "ga_inner"
    identity = paused["identity"]
    search.atomic(tmp_path / "progress.json", search.envelope(identity, dict(
        phase="ga_inner", event="inner_invoked", rows=5)))
    with pytest.raises(RuntimeError, match="refusing"):
        search.run_pair(tmp_path, {"uncertain": 1}, panel, config, 17)
    failed = search.read_envelope(tmp_path / "final.json", identity)
    assert failed["uncertain_inner_rows"]["ga"] == 5 and failed["inner_counts"]["ga"]["evaluator_rows"] == 0


def test_pin_bounds_checkpoint_and_lock_guards(panel, config, tmp_path, monkeypatch):
    stub(monkeypatch)
    bad = copy.deepcopy(config); bad["inner_bounds"][1] -= 1
    with pytest.raises(ValueError, match="panel must end"):
        search.run_pair(tmp_path / "bad", {}, panel, bad, 17)
    pin = tmp_path / "input"; pin.write_text("frozen")
    identity = {"pins": {str(pin): search.sha(pin)}}
    search.run_pair(tmp_path / "pins", identity, panel, config, 17, max_steps=2)
    pin.write_text("changed")
    with pytest.raises(ValueError, match="Pinned"):
        search.run_pair(tmp_path / "pins", identity, panel, config, 17)
    search.run_pair(tmp_path / "corrupt", {}, panel, config, 17, max_steps=2)
    (tmp_path / "corrupt/checkpoint.latest.json").write_text("broken")
    with pytest.raises(json.JSONDecodeError): search.run_pair(tmp_path / "corrupt", {}, panel, config, 17)
    (tmp_path / "locked").mkdir()
    with (tmp_path / "locked/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError): search.run_pair(tmp_path / "locked", {}, panel, config, 17)


def test_cooperative_stop_and_handlers_restored(panel, config, tmp_path, monkeypatch):
    stub(monkeypatch)
    event = threading.Event(); event.set()
    result = search.run_pair(tmp_path, {}, panel, config, 17, stop=event)
    assert result["status"] == "paused" and result["generation"] == 0
    original = signal.getsignal(signal.SIGTERM)
    with search.cooperative_stop(None) as stop:
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert stop.is_set()
    assert signal.getsignal(signal.SIGTERM) == original


def test_real_core_small_pair_and_metric_validation(panel, config, tmp_path):
    config["genetic_algorithm"].update(population=6, parents=3, generations=1)
    config["execution"]["batch_size"] = 3
    result = search.run_pair(tmp_path, {"real_synthetic_core": True}, panel, config, 23)
    assert result["status"] == "completed" and result["generations"] == 1
    for method in result["methods"].values():
        assert np.isfinite(method["inner_selected"]["inner_utility"])
        assert any(r["genes"] == [0] * 40 for r in method["inner_candidates"])
    for index, value in [(0, 0.), (1, -1.), (2, -1.), (3, .5)]:
        bad = np.array([[[1., 0., 0., 0.]]]); bad[0, 0, index] = value
        with pytest.raises(ValueError): search.utilities(bad, 1, 1)
