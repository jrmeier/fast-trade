"""Behavior of the legacy optimizer's adapters, genes and reporting paths."""

import json
from datetime import date, datetime
from unittest.mock import Mock

import polars as pl
import pytest

from fast_trade.ml.legacy_evolution import compat, optimize_strategy, reporter, utils
from fast_trade.ml.legacy_evolution import strategy_modifier as modifier
from fast_trade.ml.legacy_evolution.evaluation import score_candidate
from fast_trade.ml.legacy_evolution.models import OptimizationConfig


def test_nested_arithmetic_and_unknown_operator():
    frame = pl.DataFrame({"close": [10, 4], "open": [7, 6]})
    assert compat.expression(frame, [["close", "sub", "open"], "div", 2]).to_list() == [1.5, -1]
    with pytest.raises(ValueError, match="Unsupported legacy arithmetic: pow"):
        compat.expression(frame, ["close", "pow", 2])


def metrics(**changes):
    return {
        "equity_final": 125,
        "num_trades": 5,
        "buy_and_hold_perc": 10,
        "drawdown_metrics": {"max_drawdown_pct": -10},
        "sharpe_ratio": 2,
        **changes,
    }


def test_score_accumulates_rejections_across_splits():
    result = {"is": {}, "oos": metrics(num_trades=2, buy_and_hold_perc=30)}
    fitness = {"weights": {}, "constraints": {"beat_buy_and_hold": True}}
    score, details = score_candidate(result, fitness, 100)
    assert score == -1_000_000 - 1000 - 3 - 6
    assert details == {
        "feasible": False,
        "rejections": [
            "is: nonfinite or missing metrics",
            "oos: insufficient trades",
            "oos: does not beat buy-and-hold",
        ],
    }


def test_score_rejects_nonfinite_weighted_metric():
    result = {"is": metrics(), "oos": metrics(sharpe_ratio=float("nan"))}
    assert score_candidate(result, {"weights": {"sharpe_ratio": 1}}, 100) == (
        -1_100_000, {"feasible": False, "rejections": ["oos: nonfinite sharpe_ratio"]}
    )


def test_score_penalizes_lost_equity_and_excess_drawdown():
    result = {"is": metrics(), "oos": metrics(equity_final=0, drawdown_metrics={"max_drawdown_pct": -80})}
    score, details = score_candidate(result, {"weights": {}}, 100)
    assert score == -1_000_250
    assert details["rejections"] == ["oos: equity below minimum", "oos: drawdown exceeds limit"]


def test_score_averages_weighted_returns_from_equity():
    result = {"is": metrics(return_perc=999), "oos": metrics(equity_final=150)}
    fitness = {"weights": {"return_perc": 2, "market_adjusted_return": 1, "drawdown_metrics.max_drawdown_pct": -1}}
    assert score_candidate(result, fitness, 100) == (92.5, {"feasible": True, "rejections": []})


@pytest.mark.parametrize("raw, expected", [(None, 0.1), ("5", 0.05), (-2, 0), (120, 1), (0.75, 0.75)])
def test_mutation_probability(raw, expected):
    assert OptimizationConfig(mutation_percent_genes=raw).mutation_percent_genes == expected


def test_optimizer_resolves_gene_definitions_and_forwards_options(monkeypatch):
    algorithm = Mock()
    monkeypatch.setattr(optimize_strategy, "GeneticAlgorithm", algorithm)
    config_file = {"predefined_sets": {"prices": ["open", "close"]}}
    genes = [{"name": "price", "type": "categorical", "values_ref": "prices"}, {"name": "period", "args": [2, 9]}]
    base = {"symbol": "TEST"}
    result = optimize_strategy.optimize_strategy(base, genes, run_id="run", config_file=config_file, api_url="mock")
    args, kwargs = algorithm.call_args
    strategy, (price, period), config = args
    assert strategy == base
    assert config == OptimizationConfig()
    assert price.categories == ["open", "close"]
    assert (period.type, period.min_value, period.max_value) == ("int", 2, 9)
    assert kwargs == dict(fitness=config.fitness, run_id="run", config_file=config_file, api_url="mock")
    algorithm.return_value.run.assert_called_once_with()
    assert result is algorithm.return_value.run.return_value


def test_solution_wrapper_converts_strategy_and_weights_nested_metrics(monkeypatch):
    source = Mock(return_value=pl.DataFrame())
    summary = {"quality": {"ratio": 3}, "cost": 2}
    backtest = Mock(return_value={"summary": summary})
    monkeypatch.setattr(utils, "get_kline", source)
    monkeypatch.setattr(compat, "run_backtest", backtest)
    base = dict(symbol="TEST", exchange="local", start_date="2025-01-01", end_date="2025-01-02",
                base_balance="500", enter=[["close", ">", "#threshold"]])
    weights = {"quality.ratio": 4, "cost": -1, "missing": 7}
    assert utils.evaluate_solution_wrapper({"threshold": "2.5"}, base, weights, {}) == (10, summary)
    source.assert_called_once_with(symbol="TEST", exchange="local", start="2025-01-01", end="2025-01-02", freq="1h")
    strategy = backtest.call_args.kwargs["backtest"]
    assert strategy["base_balance"] == 500
    assert strategy["enter"] == [["close", ">", 2.5]]
    assert backtest.call_args.kwargs["df"] is source.return_value
    assert base["enter"][0][2] == "#threshold"


def test_console_report(capsys):
    reporter.ConsoleReporter().report({"score": 3})
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == lines[-1] == "-" * 50
    assert json.loads("".join(lines[1:-1])) == {"score": 3}


def test_composite_continues_after_failures_and_sanitizes_payload(tmp_path, monkeypatch, capsys):
    post = Mock(side_effect=TimeoutError("offline"))
    monkeypatch.setattr(reporter.requests, "post", post)
    broken = Mock()
    broken.report.side_effect = ValueError("invalid")
    reports = reporter.CompositeReporter([
        reporter.Reporter(), broken, reporter.WebhookReporter("mock", 3), reporter.FileReporter(str(tmp_path / "reports"))
    ])
    payload = {"dates": (date(2025, 1, 1), datetime(2025, 1, 2)), "scores": [1.5, float("nan"), float("inf")]}
    reports.report(payload)
    expected = {"dates": ["2025-01-01", "2025-01-02T00:00:00"], "scores": [1.5, None, None]}
    post.assert_called_once_with("mock", json=expected, timeout=3)
    assert json.loads((tmp_path / "reports/payload.json").read_text()) == expected
    assert capsys.readouterr().out.splitlines() == ["Reporter error: invalid", "Error sending payload to api: offline"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_atomic_write_preserves_previous_file_and_original_error(tmp_path, monkeypatch, cleanup_fails):
    path = tmp_path / "result.json"
    path.write_text("{}")
    if cleanup_fails:
        monkeypatch.setattr(utils.os, "remove", Mock(side_effect=PermissionError))
    with pytest.raises(TypeError, match="JSON serializable"):
        utils.atomic_write_json(str(path), {"value": object()})
    assert path.read_text() == "{}"
    assert len(list(tmp_path.glob(".tmp_*"))) == int(cleanup_fails)


def test_condition_genes_resolve_columns_datapoints_and_clamp_operator():
    sets = {"columns": ["close", "open"], "operators": ["<", ">"]}
    genes = {"price": "close", "signal": "average", "op": "<", "index": "99", "period": "3.0", "limit": "4"}
    rules = [
        ["#price", "#op", "#price", "#period"],
        ["#signal", "#index", "#price"],
        ["#price", ">", "#signal"],
        ["close", ">", "#limit"],
    ]
    assert modifier.process_conditions(rules, genes, sets, "enter") == [
        ["close", "<", "open", 3],
        ["average", ">", "close"],
        ["close", ">", "average"],
        ["close", ">", 4],
    ]
    assert rules[0] == ["#price", "#op", "#price", "#period"]


def test_invalid_condition_genes_preserve_tokens_but_reject_bad_lookback():
    genes = {"lhs": 5, "op": "unknown", "limit": "²", "period": "bad"}
    rules = [["#lhs", "#op", "#missing"], ["close", ">", "#limit"]]
    assert modifier.process_conditions(rules, genes, {}, "exit") == [
        ["#lhs", "#op", "#missing"], ["close", ">", "²"]
    ]
    with pytest.raises(ValueError, match="Invalid gene name: period"):
        modifier.process_conditions([["close", ">", 5, "#period"]], genes, {}, "exit")


def test_strategy_genes_resolve_dates_arguments_and_copy_extensions():
    groups = ("enter", "exit", "any_enter", "any_exit")
    base = {key: [["close", ">", 1]] for key in groups}
    base["datapoints"] = [{"transformer": "#average", "args": ["#period", "#column", "#unknown", 1]}]
    genes = {
        "start_end_date": (date(2025, 1, 1), date(2025, 2, 1)),
        "freq": "4h", "average": "ema", "period": "12", "column": "open",
        "__extra_datapoints": [{"transformer": "sma", "args": [2]}],
        **{f"__extra_{key}_conditions": [["open", "<", 3]] for key in groups},
    }
    result = modifier.modify_strategy(base, list(genes.items()), {})
    assert (result["freq"], result["start_date"], result["end_date"]) == ("4h", "2025-01-01", "2025-02-01")
    assert result["datapoints"] == [
        {"transformer": "ema", "args": [12, "open", "#unknown", 1]}, {"transformer": "sma", "args": [2]}
    ]
    assert result["datapoints"][1]["args"] is not genes["__extra_datapoints"][0]["args"]
    for key in groups:
        assert result[key] == [["close", ">", 1], ["open", "<", 3]]
        assert result[key][1] is not genes[f"__extra_{key}_conditions"][0]


def test_transformer_assignment_retries_after_type_error():
    class RetryDatapoint(dict):
        def copy(self):
            return RetryDatapoint(self)

        def __setitem__(self, key, value):
            if not hasattr(self, "retried"):
                self.retried = True
                raise TypeError("first assignment failed")
            super().__setitem__(key, value)

    base = {"datapoints": [RetryDatapoint(transformer="average")]}
    result = modifier.modify_strategy(base, [("average", "ema")], {})
    assert result["datapoints"] == [{"transformer": "ema"}]


def test_random_genes_use_referenced_values_and_date_offsets(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2025, 1, 10)
    monkeypatch.setattr(modifier, "datetime", clock)
    monkeypatch.setattr(modifier, "random", Mock(choice=lambda values: values[0], randint=lambda low, high: low))
    genes = [
        {"name": "freq", "type": "categorical", "values_ref": "frequencies"},
        {"name": "period", "type": "int", "args": [5, 9]},
        {"name": "window", "type": "date", "args": [None, None, 3, 8]},
    ]
    assert modifier.get_random_gene_values(genes, {"frequencies": ["1h"]}) == [
        ("freq", "1h"), ("period", 5), ("window", (datetime(2025, 1, 7), datetime(2025, 1, 10)))
    ]


def test_recursive_placeholders_preserve_unmatched_values():
    data = {"args": ["#period", "#ratio", "#name", "#missing", 1, "literal"]}
    replacements = {"period": "8", "ratio": "-0.5", "name": "close"}
    assert modifier.replace_placeholders(data, replacements) == {"args": [8, -0.5, "close", "#missing", 1, "literal"]}
