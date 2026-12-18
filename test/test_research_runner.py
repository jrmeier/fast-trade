import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import yaml

from fast_trade import mcp_server
from fast_trade.cli import app
from fast_trade.research.config import load
from fast_trade.research.runner import execute, reproduce
from fast_trade.research.storage import Store


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_PATH", str(tmp_path))
    close = np.arange(100., 301.)
    pl.DataFrame(dict(date=[datetime(2020, 1, 1) + timedelta(days=i) for i in range(len(close))],
                      open=close, high=close + 1, low=close - 1, close=close, volume=close)).write_parquet(
                          tmp_path / "A.parquet")
    path = tmp_path / "test.yml"
    data = dict(name="demo", hypothesis="Test momentum", assets={"A": "A.parquet"},
                rule=dict(family="momentum", lookback=5, trend=10, horizon=5), min_trades=1,
                training_days=100, evaluation_days=51, grid=dict(horizon=[3, 5, 7]))
    path.write_text(yaml.safe_dump(data))
    return path


def test_cli_suite(experiment, cli_runner):
    def invoke(*args):
        result = cli_runner.invoke(app, ["research", *map(str, args)])
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    fixed = invoke("run", experiment)
    assert fixed["trades"] == 20
    assert invoke("study", experiment)["events"][0]["conditional"]["n"] == 192
    assert invoke("scan", experiment)["opportunities"][0]["history"]["horizon"] == 5
    found = invoke("discover", experiment, "--trials", 2)
    assert found["trials"] == 4
    assert invoke("reproduce", found["id"])["mean_return_pct"] == found["mean_return_pct"]
    assert invoke("show", 1)["config"]["hypothesis"] == "Test momentum"
    assert len(invoke("show", 4, "--table", "trials")) == 4
    assert len(invoke("show", 4, "--table", "sensitivity")) == 2
    assert len(invoke("list")) == 5
    assert len(invoke("search", "--family", "momentum", "--asset", "A")) == 5
    assert not invoke("search", "--family", "rotation")
    assert not invoke("search", "--asset", "B")
    assert not invoke("compare", 1, 4)["warnings"]
    assert len(invoke("leaderboard")) == 3
    assert not invoke("failures")
    assert invoke("reproduce", fixed["id"])["trades"] == 20
    assert invoke("refresh", experiment)["skipped"]
    assert not invoke("refresh", experiment, "--mode", "discover")["skipped"]
    assert cli_runner.invoke(app, ["research", "refresh", str(experiment), "--mode", "bad"]).exit_code == 2
    assert cli_runner.invoke(app, ["research", "show", "999"]).exit_code == 2
    assert cli_runner.invoke(app, ["research", "leaderboard", "--metric", "bad"]).exit_code == 2


def test_failures_and_input_drift(tmp_path, experiment):
    cfg = load(experiment)
    store = Store(tmp_path)
    result = execute(store, cfg, "run")
    data = tmp_path / "A.parquet"
    pl.read_parquet(data).slice(1).write_parquet(data)
    with pytest.raises(ValueError, match="changed data"):
        reproduce(store, result["id"])
    with pytest.raises(ValueError, match="Need at least"):
        execute(store, dict(cfg, training_days=500), "run")
    assert len(store.list(status="failed")) == 1
    with pytest.raises(ValueError, match="completed"):
        reproduce(store, 2)
    pl.read_parquet(data).reverse().write_parquet(data)
    with pytest.raises(ValueError, match="calendar"):
        execute(store, cfg, "study")


def test_fold_selection_is_causal(experiment, tmp_path):
    cfg = load(experiment)
    store = Store(tmp_path)
    execute(store, cfg, "discover")
    path = tmp_path / "A.parquet"
    raw = pl.read_parquet(path)
    raw.with_columns(pl.when(pl.int_range(pl.len()) >= 100).then(pl.col(k) * 2).otherwise(pl.col(k)).alias(k)
                     for k in ("open", "high", "low", "close")).write_parquet(path)
    execute(store, cfg, "discover")
    assert store.table(1, "trials").head(3).equals(store.table(2, "trials").head(3))
    assert store.table(1, "folds")["horizon"][0] == store.table(2, "folds")["horizon"][0]
    result = execute(store, dict(cfg, min_trades=1000), "discover")
    assert result["trades"] == 0 and result["mean_return_pct"] == 0


@pytest.mark.parametrize("patch", [
    dict(bad_key=True), dict(assets=[]), dict(name=""), dict(rule=[]), dict(rule=dict(family="mystery")),
    dict(rule=dict(confirm="bad")), dict(rule=dict(stop_loss=1)), dict(rule=dict(threshold=float("nan"))),
    dict(rule=dict(horizon=0)), dict(grid=dict(lookback=[])), dict(seed=-1), dict(fee=1), dict(horizons=[0]),
    dict(training_days=0), dict(method="bad"),
])
def test_invalid_config(experiment, patch):
    data = yaml.safe_load(experiment.read_text())
    experiment.write_text(yaml.safe_dump({**data, **patch}))
    with pytest.raises(ValueError):
        load(experiment)


def test_mcp_research_commands(monkeypatch):
    monkeypatch.setattr(mcp_server, "_run_ft_cli", lambda *args: args)
    for name, args in dict(run=["x"], scan=["x"], study=["x"], discover=["x", 3], show=[1], compare=[1, 2],
                           list=[], reproduce=[1], failures=[], search=[], leaderboard=[], refresh=["x"]).items():
        assert getattr(mcp_server, "research_" + name)(*args)[:2] == ("research", name)


def test_constant_growth_has_no_sharpe():
    from fast_trade.research.portfolio import _sharpe
    assert _sharpe(100 * 1.01 ** np.arange(91), 100) == 0


def test_audit_warnings_and_failure_guards(experiment, tmp_path, monkeypatch, cli_runner):
    from fast_trade.research import runner
    store = Store(tmp_path / "research")
    cfg = load(experiment)
    cfg["rule"]["confirm"] = "momentum"
    one = execute(store, cfg, "run")
    two = execute(store, dict(cfg, fee=0, evaluation_days=41), "run")
    assert len(two["warnings"]) >= 2
    comparison = cli_runner.invoke(app, ["research", "compare", str(one["id"]), str(two["id"])])
    assert "Different fee" in comparison.stdout
    with pytest.raises(ValueError, match="Unknown mode"):
        execute(store, cfg, "bad")
    with pytest.raises(ValueError, match="Reproduction differs"):
        execute(store, dict(cfg, fee=0), "run", parent=one["id"])
    with monkeypatch.context() as patch:
        digests = iter([{"data": "before"}, {"data": "after"}])
        patch.setattr(runner, "fingerprints", lambda cfg: next(digests))
        with pytest.raises(ValueError, match="Inputs changed"):
            execute(store, cfg, "run")
    path = tmp_path / "A.parquet"
    raw = pl.read_parquet(path)
    raw.slice(1).write_parquet(path)
    third = execute(store, cfg, "run")
    comparison = cli_runner.invoke(app, ["research", "compare", "1", str(third["id"])])
    assert "fingerprints" in comparison.stdout
    for invalid, expected in [(raw.head(3), "Insufficient"), (raw.drop("open"), "Missing daily"),
                              (raw.with_columns(pl.col("date").cast(pl.String)), "Require Date")]:
        invalid.write_parquet(path)
        with pytest.raises(ValueError, match=expected):
            execute(store, cfg, "run")
