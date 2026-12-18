"""JSON interface for local experiments."""

import json
from pathlib import Path
from typing import Optional

import polars as pl
import typer
import yaml

from fast_trade.paths import archive_root
from .config import load
from .runner import execute, refresh, reproduce
from .storage import Store


app = typer.Typer(help="Study, evaluate and replay daily swing hypotheses.", no_args_is_help=True)


def _store():
    return Store(archive_root() / "research")


def _emit(func, *args):
    try:
        typer.echo(json.dumps(func(*args), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, yaml.YAMLError, pl.exceptions.PolarsError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _start(mode, path, trials=None):
    cfg = load(path)
    if trials is not None:
        cfg["trials"] = trials
    return execute(_store(), cfg, mode)


@app.command()
def run(config: Path):
    """Evaluate the fixed rule in chronological folds."""
    _emit(_start, "run", config)


@app.command()
def study(config: Path):
    """Measure forward returns and paired block intervals."""
    _emit(_start, "study", config)


@app.command()
def discover(config: Path, trials: Optional[int] = typer.Option(None, min=1)):
    """Select rules on rolling training windows and evaluate on later dates."""
    _emit(_start, "discover", config, trials)


@app.command()
def scan(config: Path):
    """Rank latest archive signals without placing orders."""
    _emit(_start, "scan", config)


@app.command("reproduce")
def replay(run_id: int):
    """Verify inputs, rerun and check all stored results."""
    _emit(reproduce, _store(), run_id)


@app.command("refresh")
def refresh_run(config: Path, mode: str = "scan"):
    """Run once if the configuration, data or implementation changed."""
    _emit(lambda: refresh(_store(), load(config), mode))


def _brief(row):
    return dict(id=row["id"], status=row["status"], name=row["config"]["name"], mode=row["config"]["mode"],
                created=row["config"]["created"], error=row["error"])


@app.command("list")
def list_runs():
    """List saved experiments newest first."""
    _emit(lambda: [_brief(r) for r in _store().list()])


@app.command()
def failures():
    """List failed executions with their error messages."""
    _emit(lambda: [_brief(r) for r in _store().list(status="failed")])


@app.command()
def search(query: str = "", asset: str = "", family: str = ""):
    """Search names, hypotheses and parameters with optional asset and family filters."""
    def matches():
        for row in _store().list(query):
            cfg = row["config"]
            if asset and asset not in cfg["assets"]:
                continue
            families = [cfg["rule"]["family"]]
            if cfg["mode"] == "discover":
                families = cfg["grid"].get("family", families)
            if family and family not in families:
                continue
            yield _brief(row)
    _emit(lambda: list(matches()))


@app.command()
def show(run_id: int, table: str = "", limit: int = typer.Option(100, min=1)):
    """Inspect metadata or verified rows of folds, trials, trades or equity."""
    store = _store()
    if table:
        _emit(lambda: store.table(run_id, table).head(limit).to_dicts())
    else:
        _emit(store.show, run_id)


def _compare(left, right):
    a, b = (_store().show(i) for i in (left, right))
    warnings = []
    for key in ("assets", "fee", "slippage", "capital", "training_days", "evaluation_days"):
        if a["config"][key] != b["config"][key]:
            warnings.append(f"Different {key}")
    if a["fingerprints"] != b["fingerprints"]:
        warnings.append("Different input or implementation fingerprints")
    return dict(warnings=warnings, runs=[{**_brief(r), "summary": r["summary"]} for r in (a, b)])


@app.command()
def compare(left: int, right: int):
    """Compare run summaries and flag incompatible assumptions."""
    _emit(_compare, left, right)


@app.command()
def leaderboard(metric: str = "excess_return"):
    """Rank historical fold means. Check comparability with compare."""
    key = {"excess_return": "mean_excess_pct", "sharpe": "mean_sharpe", "return": "mean_return_pct"}.get(metric)
    if not key:
        raise typer.BadParameter("Use excess_return, sharpe or return")
    rows = [{**_brief(r), key: r["summary"][key]} for r in _store().list(status="completed") if key in r["summary"]]
    _emit(lambda: sorted(rows, key=lambda r: r[key], reverse=True))
