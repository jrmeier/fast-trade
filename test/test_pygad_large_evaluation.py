"""Independent physical accounting checks for the large-run evaluation."""
import importlib.util
import copy
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from fast_trade.ml.exotic_search import build_feature_bank, evaluate_rules
from scripts.run_pygad_pilot import Codec
from scripts.run_pygad_large import envelope


PATH = Path(__file__).resolve().parents[1] / "scripts/evaluate_pygad_large.py"
SPEC = importlib.util.spec_from_file_location("large_evaluation", PATH)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


@pytest.fixture(scope="module")
def bank():
    t = np.arange(1000)
    close = 100 * np.exp(.0003 * t + .15 * np.sin(t / 11) + .04 * np.cos(t / 3))
    opening = np.r_[close[0], close[:-1]] * (1 + .015 * np.sin(t / 5))
    return build_feature_bank(pl.DataFrame({
        "date": [datetime(2020, 1, 1) + timedelta(days=int(i)) for i in t], "open": opening,
        "high": np.maximum(opening, close) * 1.02, "low": np.minimum(opening, close) * .98,
        "close": close, "volume": np.full(len(t), 1000.)}))


@pytest.mark.parametrize("fee,slip", [(.006, .0002), (.008, .0005)])
def test_selected_physical_cash_coin_parity_with_real_signal_logic(bank, fee, slip):
    codec = Codec(bank)
    rules = codec.decode(codec.sample(np.random.default_rng(20261025), 64))
    window = ["2021-01-01", "2022-01-01"]
    expected = evaluate_rules(bank, rules, *window, fee_rate=fee, slippage_rate=slip)
    assert expected["completed_trades"].sum() > 0
    for i in range(len(rules)):
        actual = evaluation.selected_metrics(bank, rules.slice(i, 1), window, fee, slip)
        assert actual["final_equity"] == pytest.approx(expected["final_equity"][i], abs=2e-10)
        assert actual["close_drawdown_pct"] <= actual["open_close_drawdown_pct"] + 1e-9


def test_cash_and_hold_accounting_and_grid(bank):
    window = ["2021-01-01", "2022-01-01"]
    cash = evaluation.control_metrics(bank, "cash", window, .006, .0002)
    assert cash["final_equity"] == 1 and cash["close_drawdown_pct"] == 0 and cash["utility"] == 0
    hold = evaluation.control_metrics(bank, "buy_hold", window, .006, .0002)
    a, b = evaluation.bounds(bank, *window)
    expected = bank.frame["close"][b - 1] * (1 - .0002) * (1 - .006)
    expected /= bank.frame["open"][a + 1] * (1 + .0002) * (1 + .006)
    assert hold["final_equity"] == pytest.approx(expected)
    assert hold["buy_transactions"] == hold["sell_transactions"] == 1
    assert hold["close_drawdown_pct"] <= hold["open_close_drawdown_pct"] + 1e-9


def test_exact_window_bounds_are_required(bank):
    with pytest.raises(AssertionError):
        evaluation.bounds(bank, "2021-01-01T12:00", "2022-01-01")
    with pytest.raises(AssertionError):
        evaluation.bounds(bank, "2019-01-01", "2022-01-01")


def test_boundary_jump_is_not_captured_by_controls_and_terminal_fees_apply():
    from types import SimpleNamespace
    dates = [datetime(2020, 9, 1) + timedelta(days=i) for i in range(160)]
    start = dates.index(datetime(2021, 1, 1))
    close = np.full(len(dates), 100.)
    close[start:] = 200.
    opening = np.r_[100., close[:-1]]
    frame = pl.DataFrame({"date": dates, "open": opening, "close": close,
                          "high": np.maximum(opening, close), "low": np.minimum(opening, close),
                          "volume": np.full(len(dates), 1000.)})
    toy = SimpleNamespace(frame=frame, dates=frame["date"].cast(pl.Int64).to_numpy())
    for name in ("buy_hold", "sma_100"):
        actual = evaluation.control_metrics(toy, name, ["2021-01-01", "2021-01-05"], .006, 0.)
        # Entry at200 on Jan2; exit at200 on Jan4. No capture of Jan1's doubling.
        assert actual["final_equity"] == pytest.approx((1 - .006) / (1 + .006))
        assert actual["buy_transactions"] == actual["sell_transactions"] == 1
    monthly = evaluation.control_metrics(toy, "monthly_50", ["2021-01-01", "2021-01-05"], 0., 0.)
    assert monthly["final_equity"] == 1 and monthly["buy_transactions"] == monthly["sell_transactions"] == 1


def test_close_grid_omits_open_gap_but_includes_terminal_fee():
    assert evaluation.max_dd([1., 1., .99]) == pytest.approx(.01)
    assert evaluation.max_dd([1., .5, 1., .99]) == pytest.approx(.5)


@pytest.fixture
def selection(tmp_path, bank):
    spec = yaml.safe_load((PATH.parents[1] / "research/campaigns/pygad_large_example.yml").read_text())
    spec.update(assets=["BTC"], seeds=[1103])
    spec["genetic_algorithm"].update(generations=1, population=16)
    evaluation.save(tmp_path / "prepared.json", {"spec": spec})
    identity = dict(prepared_sha256=evaluation.sha(tmp_path / "prepared.json"), asset="BTC", seed=1103,
                    checkpoint_schema=1)
    codec = Codec(bank)
    initial = codec.sample(np.random.default_rng(1103), 16)
    rule = codec.decode(initial[:1]).select(*evaluation.RULE_SCHEMA).row(0, named=True)
    metrics = np.array([[[1.1, 10., 10., 0.]] * 3])
    scores, feasible, utilities = evaluation.score_metrics(metrics, 12, -1000000)
    winner = dict(rule=rule, phenotype=list(rule.values()), genes=initial[0].tolist(),
                  training_metrics=metrics[0].tolist(), score=float(scores[0]), feasible=bool(feasible[0]),
                  fold_utilities=utilities[0].tolist())
    counts = dict(evaluator_rows=16, checkpoint_branch_evaluator_rows=16, replayed_evaluator_rows=0, failed_rows=0)
    result = dict(status="completed", asset="BTC", seed=1103, actual_pygad_transitions=1, uncertain_invoked_rows=0,
                  initial_population_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                  winners={m: copy.deepcopy(winner) for m in ("ga", "random")},
                  top16={m: [copy.deepcopy(winner)] for m in ("ga", "random")},
                  counts={m: counts.copy() for m in ("ga", "random")})
    frozen = dict(prepared_sha256=identity["prepared_sha256"], evaluation_performed=False, results=[result])

    def write(result_value, frozen_value):
        job = tmp_path / "jobs/BTC_1103/final.json"
        job.parent.mkdir(parents=True, exist_ok=True)
        job.write_text(json.dumps(envelope(identity, result_value)))
        (tmp_path / "training_selected_winners.json").write_text(json.dumps(frozen_value))

    write(result, frozen)
    return tmp_path, spec, {"BTC": bank}, result, frozen, write


def test_evaluation_loads_only_exact_frozen_winners(selection):
    out, spec, banks, result, frozen, write = selection
    records = evaluation.frozen_winners(out, spec, banks)
    assert len(records) == 2
    assert records[0]["rule"] == result["winners"]["ga"]["rule"]
    altered = copy.deepcopy(frozen)
    altered["results"][0]["winners"]["ga"]["score"] += 1
    write(result, altered)
    with pytest.raises(AssertionError, match="differs from frozen job"):
        evaluation.frozen_winners(out, spec, banks)


@pytest.mark.parametrize("fault", ["missing_job", "incomplete", "unequal_budget", "uncertain", "wrong_score"])
def test_invalid_frozen_selection_cannot_reach_later_evaluation(selection, fault):
    out, spec, banks, result, frozen, write = selection
    if fault == "missing_job":
        frozen["results"] = []
    elif fault == "incomplete":
        result["status"] = "paused"
    elif fault == "unequal_budget":
        result["counts"]["random"]["evaluator_rows"] += 1
    elif fault == "uncertain":
        result["uncertain_invoked_rows"] = 1
    else:
        result["winners"]["ga"]["score"] += 1
        result["top16"]["ga"][0]["score"] += 1
    write(result, frozen)
    with pytest.raises(AssertionError):
        evaluation.frozen_winners(out, spec, banks)
