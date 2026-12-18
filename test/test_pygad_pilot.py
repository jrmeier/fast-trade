"""Small deterministic synthetic pilot; runs installed PyGAD, never real outcomes."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from fast_trade.ml.exotic_search import _categories, _parse_rules, build_feature_bank


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_pygad_pilot.py"
spec = importlib.util.spec_from_file_location("pygad_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


@pytest.fixture(scope="module")
def bank():
    from datetime import datetime, timedelta
    n = 900
    t = np.arange(n)
    close = 100 * np.exp(.0004 * t + .08 * np.sin(t / 7))
    opening = np.r_[close[0], close[:-1]]
    return build_feature_bank(pl.DataFrame({
        "date": [datetime(2015, 1, 1) + timedelta(days=i) for i in range(n)], "open": opening,
        "high": np.maximum(opening, close) * 1.02, "low": np.minimum(opening, close) * .98,
        "close": close, "volume": 1000 + 100 * np.sin(t / 3)}))


@pytest.fixture
def config(bank):
    cfg = yaml.safe_load((SCRIPT.parent.parent / "research/campaigns/pygad_pilot_example.yml").read_text())
    dates = bank.frame["date"].to_list()
    cfg["training_folds"] = [[str(dates[a]), str(dates[b])] for a, b in [(600, 620), (620, 640), (640, 660)]]
    cfg["evaluation_folds"] = [[str(dates[a]), str(dates[b])] for a, b in [(660, 680), (680, 700)]]
    cfg["diagnostic_transfer_window"] = [str(dates[700]), str(dates[720])]
    cfg["genetic_algorithm"].update(population=12, generations=3, parents=4, tournament_size=3, keep_elitism=2)
    cfg["fitness"]["minimum_completed_round_trips_across_training_folds"] = 0
    return cfg


def test_integer_decode_valid_canonical_fixed_categories_and_risks(bank):
    codec = pilot.Codec(bank)
    genes = codec.sample(np.random.default_rng(38), 100)
    rules = codec.decode(genes)
    terms, votes, risk = _parse_rules(bank, rules, _categories(bank))
    cats = bank.metadata["category"].to_numpy()
    assert genes.shape == (100, 28)
    for row in terms:
        assert set(cats[row[:4, 0]]) == set(pilot.CATEGORIES)
        assert set(cats[row[4:6, 0]]) == {"trend", "momentum"}
        assert (np.diff(row[:4, 0]) > 0).all() and (np.diff(row[4:6, 0]) > 0).all()
        if row[6, 0] == -1:
            np.testing.assert_array_equal(row[6], [-1, 0, 0])
    assert set(votes[:, 0]) == {1, 2, 3, 4}
    assert (risk[:, 2] >= 7).all()
    assert rules.equals(codec.decode(genes.copy()))
    for bad in [genes.astype(float), genes[:, :27], np.full_like(genes, -1), genes + codec.sizes]:
        with pytest.raises(ValueError):
            codec.decode(bad)


def test_cache_deduplicates_neutral_genes_and_counts_actual_phenotypes(bank):
    codec = pilot.Codec(bank)
    genes = np.zeros((3, 28), dtype=int)
    genes[1, 21:24] = [1, 1, 1]  # ignored because gate flag=0
    genes[2, 24] = 1  # a distinct stop-loss phenotype
    batches = []

    def evaluator(rules):
        batches.append(len(rules))
        metrics = np.tile([1.1, 5., 2., 0.], (len(rules), 3, 1))
        return metrics, [[{}] * 3 for _ in range(len(rules))]

    cache = pilot.FitnessCache(codec, evaluator)
    first = cache.evaluate(genes)
    assert len(cache.records) == 2 and cache.requests == 3 and cache.cache_hits == 1
    np.testing.assert_array_equal(first, cache.evaluate(genes))
    assert batches == [2] and cache.requests == 6 and cache.cache_hits == 4
    assert cache.winner()["rule"]["stop_loss"] == 0  # deterministic canonical tie break


def test_training_scorer_logs_fractional_dd_feasibility_and_later_cash():
    metrics = np.tile([1., 0., 2., 0.], (3, 3, 1))
    metrics[0, :, 0], metrics[0, :, 1] = [1.1, 1.2, .9], [10, 20, 5]
    metrics[1, :, 2] = 0
    metrics[2, 0, [0, 3]] = [0, 1]
    with np.errstate(all="raise"):
        scores, feasible, utility = pilot.score_metrics(metrics)
    expected = np.log([1.1, 1.2, .9]) - .5 * np.array([.1, .2, .05])
    assert scores[0] == pytest.approx(np.median(expected) - .25 * np.std(expected))
    np.testing.assert_array_equal(feasible, [True, False, False])
    assert scores[1] == scores[2] == -1000000 and utility[2, 0] is None
    later, valid, _ = pilot.score_metrics(metrics[1:2], minimum_trades=0)
    assert valid[0] and later[0] == 0
    for value in [np.nan, np.inf]:
        invalid = metrics.copy()
        invalid[0, 0, 0] = value
        with pytest.raises(ValueError, match="nonfinite"):
            pilot.score_metrics(invalid)
    invalid = metrics.copy()
    invalid[0, 0, 2] = .5
    with pytest.raises(ValueError, match="trades"):
        pilot.score_metrics(invalid)


def test_actual_pygad_runs_repeatably_and_random_has_same_unique_budget(bank, config):
    first, caches = pilot.run_search_pair(bank, config, 1103)
    second, _ = pilot.run_search_pair(bank, copy.deepcopy(config), 1103)
    assert first["pygad_version"] == "3.8.1" and first["actual_ga_generations"] == 3
    assert len(first["generations"]) == 3
    assert first["unique_budget"] > config["genetic_algorithm"]["population"]
    assert len(caches["ga"].records) == len(caches["random"].records) == first["unique_budget"]
    assert first["initial_population_sha256"] == second["initial_population_sha256"]
    assert first["winners"] == second["winners"] and first["counts"] == second["counts"]
    codec = pilot.Codec(bank)
    initial = codec.decode(codec.sample(np.random.default_rng(1103), 12))
    initial_keys = set(initial.select(*pilot.RULE_SCHEMA).iter_rows())
    assert initial_keys <= caches["ga"].records.keys() and initial_keys <= caches["random"].records.keys()


def test_later_metrics_keep_both_winners_even_sparse_and_stress_never_reselects(bank, config):
    result, _ = pilot.run_search_pair(bank, config, 2207)
    before = copy.deepcopy(result["winners"])
    rows, rules, evaluations = pilot.evaluate_selected([result], dict.fromkeys(pilot.SOURCES, bank), config)
    assert len(rows) == len(rules) == 2 and len(evaluations) == 16
    assert result["winners"] == before
    for method, winner in before.items():
        snapshots = [r for r in evaluations if r["search"] == method]
        assert {r["scenario"] for r in snapshots} == {"base", "stress"}
        assert {r["phenotype_sha256"] for r in snapshots} == {winner["phenotype_sha256"]}
        assert all(np.isfinite(fold["final_equity"]) for r in snapshots for fold in r["folds"])


def test_fail_closed_artifact_and_source_pins(tmp_path):
    with pytest.raises(ValueError, match="Nonfinite"):
        pilot.write_json(tmp_path / "bad.json", {"fitness": np.nan})
    path = tmp_path / "source.py"
    path.write_text("original")
    manifest = dict(source_hashes={str(path): pilot.sha(path)}, versions={"pygad": "3.8.1"})
    pilot.verify_pins(manifest)
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        pilot.verify_pins(manifest)


def test_synthetic_worker_writes_real_ga_evidence_and_separate_warm_timing(bank, config, tmp_path):
    import json
    import pickle
    import subprocess
    import sys
    (tmp_path / "banks").mkdir()
    with (tmp_path / "banks/BTC.pickle").open("wb") as output:
        pickle.dump(bank, output)
    config_path = tmp_path / "synthetic_config.json"
    config_path.write_text(json.dumps(config))
    # A fresh interpreter tests real pre-import Polars/BLAS limits, as spawn does.
    code = """import importlib.util,json,sys
spec=importlib.util.spec_from_file_location('pilot_worker_test',sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result=module.worker((sys.argv[2],json.load(open(sys.argv[3])),3313))
print(json.dumps(result))
"""
    completed = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(tmp_path), str(config_path)],
                               capture_output=True, text=True, check=True)
    result = json.loads(completed.stdout.splitlines()[-1])
    assert result["actual_ga_generations"] == 3 and result["resources"]["warmup_rule_window_evaluations"] == 2
    assert result["resources"]["cold_kernel_seconds"] >= 0 and result["resources"]["warm_kernel_seconds"] >= 0
    progress = (tmp_path / "seed_3313/generations.jsonl").read_text().splitlines()
    assert len(progress) == 3 and json.loads(progress[-1])["generation"] == 3
    assert (tmp_path / "seed_3313/training_pair.json").is_file()
    for method in ("ga", "random"):
        frame = pl.read_parquet(tmp_path / f"seed_3313/{method}_training_evaluations.parquet")
        assert len(frame) == result["unique_budget"]
