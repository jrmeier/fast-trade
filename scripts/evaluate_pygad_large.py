"""Frozen-candidate retrospective diagnostics; no selection from later prices."""
import os
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys

for variable in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402 -- thread limits precede numerical imports
import polars as pl  # noqa: E402
import yaml  # noqa: E402

from fast_trade.ml.exotic_search import (  # noqa: E402
    DAY, RULE_SCHEMA, _categories, _compile_signals, _parse_rules, evaluate_rules,
)
from scripts.run_router_simple_controls import replay as replay_control  # noqa: E402
from scripts.run_pygad_pilot import Codec, score_metrics  # noqa: E402
from scripts.run_pygad_large import read_envelope, verify_pins  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def bounds(bank, start, stop):
    indices = np.searchsorted(bank.dates, np.array([start, stop], dtype="datetime64[us]").astype(np.int64))
    a, b = map(int, indices)
    assert 1 <= a < b <= len(bank.dates)
    assert bank.dates[a] == np.datetime64(start, "us").astype(np.int64)
    assert bank.dates[b - 1] + DAY == np.datetime64(stop, "us").astype(np.int64)
    return a, b


def max_dd(values):
    values = np.r_[1., np.asarray(values).ravel()]
    return float(np.max(1 - values / np.maximum.accumulate(values)))


def physical_replay(bank, rule, start, stop, fee, slip):
    """Independent cash/coin accounting for selected rules, with two marking grids."""
    a, b = bounds(bank, start, stop)
    terms, votes, risks = _parse_rules(bank, rule, _categories(bank))
    signal = _compile_signals(bank.features, terms, votes, a, b)[0]
    stop_loss, take_profit, max_hold, cooldown = risks[0]
    opens, closes = bank.frame["open"].to_numpy()[a:b], bank.frame["close"].to_numpy()[a:b]
    fillable = bank.frame["open_fillable"].to_numpy()[a:b]
    cash, quantity, entry = 1., 0., 0.
    pending, held, eligible, trades, exposure = 0, 0, 0, 0, 0
    marked, close_marks = [], []
    for i, (opening, closing) in enumerate(zip(opens, closes)):
        before = cash + quantity * opening
        if pending and fillable[i]:
            if quantity:
                cash += quantity * opening * (1 - slip) * (1 - fee)
                quantity, pending, trades, eligible = 0., 0, trades + 1, i + int(cooldown)
            else:
                entry = opening * (1 + slip)
                quantity = cash / (entry * (1 + fee))
                cash -= quantity * entry * (1 + fee)
                pending, held = 0, 0
        after = cash + quantity * opening
        if quantity:
            held += 1
            exposure += 1
        closing_nav = cash + quantity * closing
        marked.extend((before, after, closing_nav))
        close_marks.append(closing_nav)
        assert cash >= -1e-10 and quantity >= 0 and min(before, after, closing_nav) > 0
        if pending:
            continue
        if quantity:
            move = closing / entry - 1
            if ((stop_loss > 0 and move <= -stop_loss) or (take_profit > 0 and move >= take_profit)
                    or held >= max_hold or signal[i] < -.5):
                pending = 2
        elif i >= eligible and signal[i] > .5:
            pending = 1
    if quantity:
        cash += quantity * closes[-1] * (1 - slip) * (1 - fee)
        trades += 1
    close_marks.append(cash)
    marked.append(cash)
    return {"final_equity": float(cash), "return_pct": float(100 * (cash - 1)),
            "close_drawdown_pct": max_dd(close_marks) * 100,
            "open_close_drawdown_pct": max_dd(marked) * 100,
            "completed_round_trips": int(trades), "exposure_pct": exposure / (b - a) * 100}


def selected_metrics(bank, rule, window, fee, slip):
    compiled = evaluate_rules(bank, rule, *window, fee_rate=fee, slippage_rate=slip).row(0, named=True)
    independent = physical_replay(bank, rule, *window, fee, slip)
    assert not compiled["bankrupt"]
    for left, right in (("final_equity", "final_equity"), ("return_pct", "return_pct"),
                        ("max_drawdown_pct", "close_drawdown_pct"), ("completed_trades", "completed_round_trips"),
                        ("exposure_pct", "exposure_pct")):
        assert np.isclose(compiled[left], independent[right], atol=2e-9, rtol=1e-10), (left, compiled, independent)
    independent["utility"] = float(np.log(independent["final_equity"]) - .5 * independent["close_drawdown_pct"] / 100)
    return independent


def control_metrics(bank, name, window, fee, slip):
    kind, parameter = {"cash": ("initial", 0.), "buy_hold": ("initial", 1.),
                       "sma_100": ("sma", 100), "monthly_50": ("monthly", .5)}[name]
    a, b = bounds(bank, *window)
    # Match the candidate's empty pending order at the first window open.
    # Full bank history remains available for the first eligible SMA signal.
    assert a + 1 < b
    metrics, points = replay_control(bank.frame.select("date", "open", "high", "low", "close", "volume"),
                                     kind, parameter, a + 1, b, fee, slip)
    close_dd = max_dd(np.r_[points[:, 2], points[-1, 3]])
    return {"final_equity": float(metrics[0]), "return_pct": float(100 * (metrics[0] - 1)),
            "close_drawdown_pct": 100 * close_dd, "open_close_drawdown_pct": 100 * float(metrics[1]),
            "completed_round_trips": None, "exposure_pct": None,
            "utility": float(np.log(metrics[0]) - .5 * close_dd),
            "buy_transactions": int(metrics[2]), "sell_transactions": int(metrics[3])}


def frozen_winners(out, spec, banks):
    """Bind every replayed rule to the complete training selection and job receipt."""
    out = Path(out)
    prepared = json.loads((out / "prepared.json").read_text())
    assert prepared["spec"] == spec, "Evaluation and training plans differ"
    selection = json.loads((out / "training_selected_winners.json").read_text())
    assert selection["prepared_sha256"] == sha(out / "prepared.json")
    assert selection["evaluation_performed"] is False
    expected = {(asset, seed) for asset in spec["assets"] for seed in spec["seeds"]}
    assert len(selection["results"]) == len(expected), "Missing or duplicate training jobs"
    assert {(r["asset"], r["seed"]) for r in selection["results"]} == expected
    records = []
    for result in selection["results"]:
        asset, seed = result["asset"], result["seed"]
        identity = dict(prepared_sha256=selection["prepared_sha256"], asset=asset, seed=seed, checkpoint_schema=1)
        final = read_envelope(out / "jobs" / f"{asset}_{seed}" / "final.json", identity)
        assert result == final, "Selection differs from frozen job result"
        assert result["status"] == "completed", "Incomplete training pair"
        assert result["actual_pygad_transitions"] == spec["genetic_algorithm"]["generations"]
        assert result["uncertain_invoked_rows"] == 0, "Uncertain evaluation budget needs review before evaluation"
        assert set(result["winners"]) == {"ga", "random"}
        assert 0 < result["counts"]["ga"]["evaluator_rows"] == result["counts"]["random"]["evaluator_rows"]
        codec = Codec(banks[asset])
        initial = codec.sample(np.random.default_rng(seed), spec["genetic_algorithm"]["population"])
        assert result["initial_population_sha256"] == hashlib.sha256(initial.tobytes()).hexdigest()
        for method in ("ga", "random"):
            counts = result["counts"][method]
            assert counts["failed_rows"] == 0
            assert counts["evaluator_rows"] == (counts["checkpoint_branch_evaluator_rows"]
                                                + counts["replayed_evaluator_rows"])
            winner, elite = result["winners"][method], result["top16"][method]
            assert 1 <= len(elite) <= spec["execution"]["elite_capacity"]
            assert elite == sorted(elite, key=lambda r: (-r["score"], tuple(r["phenotype"])))
            assert winner == elite[0], "Winner is not the frozen best training candidate"
            assert winner["phenotype"] == [winner["rule"][key] for key in RULE_SCHEMA]
            genes = np.asarray([winner["genes"]], dtype=np.int64)
            decoded = codec.decode(genes).select(*RULE_SCHEMA).row(0, named=True)
            assert winner["rule"] == decoded, "Genes and frozen rule differ"
            metrics = np.asarray([winner["training_metrics"]])
            assert metrics.shape == (1, len(spec["training_folds"]), 4)
            scores, feasible, utilities = score_metrics(
                metrics, spec["fitness"]["minimum_completed_round_trips_across_training_folds"],
                spec["fitness"]["infeasible_score"])
            assert float(scores[0]) == winner["score"] and bool(feasible[0]) == winner["feasible"]
            assert utilities[0].tolist() == winner["fold_utilities"]
            records.append(dict(asset=asset, seed=seed, method=method, rule=winner["rule"],
                                training_score=winner["score"], training_feasible=winner["feasible"]))
    return records


def evaluate(out):
    """Evaluate only the fully frozen training-selected rules, without reranking."""
    out = Path(out)
    spec = yaml.safe_load((out / "evaluation_plan.yml").read_text())
    pin = json.loads((out / "evaluation_plan_receipt.json").read_text())
    assert pin["plan_sha256"] == sha(out / "evaluation_plan.yml")
    assert pin["script_sha256"] == sha(__file__)
    for path, expected_hash in pin["source_sha256"].items():
        assert sha(path) == expected_hash, f"Evaluation dependency changed: {path}"
    verify_pins(json.loads((out / "prepared.json").read_text()))
    assert not (out / "evaluation_started.json").exists()
    selection = out / "training_selected_winners.json"
    selection_hash = sha(selection)
    banks = {}
    for asset in spec["assets"]:
        path = ROOT / spec["bank_dir"] / f"{asset}.pickle"
        assert sha(path) == pin["banks"][asset]
        banks[asset] = pickle.loads(path.read_bytes())
    winner_records = frozen_winners(out, spec, banks)
    save(out / "evaluation_started.json", {"at_utc": datetime.now(timezone.utc).isoformat(),
                                           "selection_sha256": selection_hash, "plan_sha256": pin["plan_sha256"]})
    rows, baselines = [], []
    for scenario, fee, slip in (("base", spec["costs"]["fee_rate"], spec["costs"]["slippage_rate"]),
                                ("stress", spec["costs"]["stress_fee_rate"], spec["costs"]["stress_slippage_rate"])):
        for phase, window in spec["evaluation_windows"].items():
            for asset, bank in banks.items():
                for name in spec["comparison"]["baselines"]:
                    baselines.append(dict(asset=asset, policy=name, phase=phase, scenario=scenario,
                                          start=window[0], stop=window[1],
                                          **control_metrics(bank, name, window, fee, slip)))
            for winner in winner_records:
                rule = pl.DataFrame({"rule_id": [0], **{k: [winner["rule"][k]] for k in RULE_SCHEMA}},
                                    schema={"rule_id": pl.UInt64, **RULE_SCHEMA})
                # The same frozen winner is evaluated on all assets; no transfer refitting.
                for target, bank in banks.items():
                    rows.append(dict(training_asset=winner["asset"], target_asset=target, seed=winner["seed"],
                                     method=winner["method"], training_score=winner["training_score"],
                                     training_feasible=winner["training_feasible"], phase=phase, scenario=scenario,
                                     start=window[0], stop=window[1], **selected_metrics(bank, rule, window, fee, slip)))
    assert sha(selection) == selection_hash
    frame = pl.DataFrame(rows)
    frame.write_parquet(out / "later_results.parquet")
    frame.write_csv(out / "later_results.csv")
    controls = pl.DataFrame(baselines)
    controls.write_csv(out / "baselines.csv")
    primary = frame.filter((pl.col("training_asset") == pl.col("target_asset"))
                           & (pl.col("phase") == "primary_2024") & (pl.col("scenario") == "base"))
    pairs, aggregates = [], []
    for asset in spec["assets"]:
        asset_pairs = []
        for seed in spec["seeds"]:
            subset = primary.filter((pl.col("training_asset") == asset) & (pl.col("seed") == seed))
            records = {r["method"]: r for r in subset.to_dicts()}
            record = dict(asset=asset, seed=seed, ga_utility=records["ga"]["utility"],
                          random_utility=records["random"]["utility"],
                          difference=records["ga"]["utility"] - records["random"]["utility"])
            pairs.append(record)
            asset_pairs.append(record)
        aggregates.append(dict(
            asset=asset, mean_paired_utility_difference=float(np.mean([p["difference"] for p in asset_pairs])),
            ga_beats_random_seeds=sum(p["difference"] > 0 for p in asset_pairs), total_seeds=len(asset_pairs)))
    pl.DataFrame(pairs).write_csv(out / "primary_pairs.csv")
    summary = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "selection_sha256": selection_hash,
               "financial_rows": len(rows), "baseline_rows": len(baselines), "primary": aggregates,
               "independent_physical_accounting_parity": True,
               "all_frozen_winners_retained": True, "later_period_selection": False,
               "limitations": ["All prices previously inspected; retrospective development only.",
                               "Eight optimizer seeds are not independent financial samples.",
                               "Primary DD/utility uses close marks and terminal fees; open/close DD also reported.",
                               "Candidates and controls start in cash; first possible fill is second window open.",
                               "No intraday high/low fills, real exchange fills, or live-trading promotion."]}
    save(out / "evaluation_summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.out)
