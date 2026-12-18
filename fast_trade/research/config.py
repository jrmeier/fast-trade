"""Validated experiment definitions and immutable input fingerprints."""

import hashlib
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from fast_trade.paths import resolve_path
from fast_trade.ml.weekly_portfolio import build_panel


DEFAULTS = dict(family="pullback", lookback=14, trend=100, threshold=30, horizon=7, stop_loss=0.0, confirm="none")
FAMILIES = {"pullback", "breakout", "reversion", "momentum", "compression", "rotation", "cross_asset", "ridge"}
OPTIONS = dict(training_days=730, evaluation_days=90, fee=0.006, slippage=0.0002, capital=5000,
               seed=42, trials=100, method="grid", min_trades=5, horizons=[3, 5, 7, 14])


def positive_int(value):
    return type(value) is int and value > 0


def validate(rule):
    if not isinstance(rule["confirm"], str) or rule["confirm"] not in (FAMILIES - {"ridge"}) | {"none"}:
        raise ValueError("Invalid confirmation family")
    if type(rule["stop_loss"]) not in (int, float) or not 0 <= rule["stop_loss"] < 1:
        raise ValueError("Invalid stop_loss fraction")
    if rule.keys() != DEFAULTS.keys() or not isinstance(rule["family"], str) or rule["family"] not in FAMILIES:
        raise ValueError(f"Expected {list(DEFAULTS)} and a supported family")
    if not all(positive_int(rule[k]) for k in ("trend", "lookback", "horizon")) or rule["lookback"] < 2:
        raise ValueError("Require positive integer days and lookback >= 2")
    if type(rule["threshold"]) not in (int, float) or not 0 <= rule["threshold"] <= 100:
        raise ValueError("Invalid threshold")


def load(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    allowed = {"name", "hypothesis", "assets", "rule", "grid", *OPTIONS}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError(f"Expected YAML mapping with keys from {sorted(allowed)}")
    if not all(isinstance(raw.get(k), str) and raw[k].strip() for k in ("name", "hypothesis")):
        raise ValueError("Specify name and hypothesis")
    assets = raw.get("assets")
    if not isinstance(assets, dict) or not assets or not all(
            isinstance(a, str) and a and isinstance(f, str) and f.endswith(".parquet") for a, f in assets.items()):
        raise ValueError("assets must map symbols to daily .parquet files")
    cfg = {**OPTIONS, **raw}
    cfg["assets"] = {a: str(resolve_path(f, path.parent).resolve()) for a, f in sorted(assets.items())}
    if not isinstance(raw.get("rule", {}), dict) or not isinstance(raw.get("grid", {}), dict):
        raise ValueError("rule and grid must be mappings")
    rule = cfg["rule"] = {**DEFAULTS, **raw.get("rule", {})}
    validate(rule)
    grid = cfg["grid"] = raw.get("grid", {})
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError("Grid parameters require nonempty lists")
        for value in values:
            validate({**rule, key: value})
    for key in ("training_days", "evaluation_days", "trials", "min_trades"):
        if not positive_int(cfg[key]):
            raise ValueError(f"Invalid {key}")
    if (type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32 or cfg["method"] not in
            ("grid", "random", "genetic", "bayesian") or cfg["evaluation_days"] < 3):
        raise ValueError("Invalid seed, search method or evaluation window")
    if not isinstance(cfg["horizons"], list) or not cfg["horizons"] or not all(map(positive_int, cfg["horizons"])):
        raise ValueError("Use a nonempty list of positive study horizons")
    for k in ("fee", "slippage", "capital"):
        x = cfg[k]
        if type(x) not in (int, float) or not math.isfinite(x) or not (x > 0 if k == "capital" else 0 <= x < 1):
            raise ValueError(f"Invalid {k}")
    return cfg


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(cfg):
    base = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for path in sorted(base.rglob("*.py")):
        sha.update(str(path.relative_to(base)).encode())
        sha.update(digest(path).encode())
    revision = None
    if (base.parent / ".git").exists():
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=base, capture_output=True, text=True).stdout.strip()
    return dict(source=sha.hexdigest(), revision=revision, python=sys.version.split()[0], numpy=np.__version__,
                polars=pl.__version__, sklearn=version("scikit-learn"), scipy=version("scipy"),
                data={a: digest(f) for a, f in cfg["assets"].items()})


def read_panel(cfg):
    frames = {}
    for asset, path in sorted(cfg["assets"].items()):
        with Path(path).open("rb") as stream:
            frame = pl.read_parquet(stream)
        if not {"date", "open", "high", "low", "close", "volume"} <= set(frame.columns):
            raise ValueError(f"Missing daily OHLCV columns for {asset}")
        dtype = frame.schema["date"]
        if dtype != pl.Date and not isinstance(dtype, pl.Datetime):
            raise ValueError("Require Date or Datetime")
        frames[asset] = frame.select(pl.col("date").cast(pl.Datetime("us")),
                                     pl.col("open", "high", "low", "close", "volume").cast(pl.Float64))
    days = build_panel(frames).dates
    if len(days) <= max(cfg["rule"]["lookback"], cfg["rule"]["trend"]):
        raise ValueError("Insufficient common history for signal warmup")
    return {a: f.filter(pl.col("date").is_between(days[0].item(), days[-1].item())) for a, f in frames.items()}
