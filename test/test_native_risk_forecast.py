"""Synthetic-only causal alignment and matched rolling-forecast checks."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/run_native_risk_forecast.py"
spec = importlib.util.spec_from_file_location("native_risk", SOURCE)
risk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(risk)


def hourly(hours=850):
    pieces = []
    for j, asset in enumerate(risk.ASSETS):
        h = np.arange(hours)
        t = h.astype(np.int64) * risk.HOUR
        mark = (100 + j) * np.exp(.0002 * h + .01 * np.sin(h / (7 + j)))
        pieces.append(pl.DataFrame({"decision_ms": t, "symbol": asset, "context_available": True,
                                    "mark_px": mark, "oracle_px": mark / (1 + .0001 * np.cos(h)),
                                    "funding_estimate_hourly": .00001 * np.sin(h / 8),
                                    "open_interest": 1000 * np.exp(.0003 * h + .01 * np.cos(h / 9)),
                                    "premium": .0002 * np.sin(h / 4), "event_ms": t - 1000}))
    return pl.concat(pieces)


def row(table, hour, asset="BTC"):
    return table.filter((pl.col("symbol") == asset) & (pl.col("decision_ms") == hour * risk.HOUR)).row(0, named=True)


def test_exact_lag_and_feature_formulas():
    source = hourly(110)
    table = risk.features(source)
    x = source.filter(pl.col("symbol") == "BTC")
    r = row(table, 100)
    mark, oi, funding = (x[col].to_numpy() for col in ("mark_px", "open_interest", "funding_estimate_hourly"))
    for h in (1, 6, 24):
        expected = np.log(mark[99] / mark[99 - h])
        assert r[f"return_{h}"] == pytest.approx(expected)
        assert r[f"abs_return_{h}"] == pytest.approx(abs(expected))
        assert r[f"funding_change_{h}"] == pytest.approx(funding[99] - funding[99 - h])
        assert r[f"log_oi_change_{h}"] == pytest.approx(np.log(oi[99] / oi[99 - h]))
    for h in (6, 24, 72):
        assert r[f"vol_{h}"] == pytest.approx(np.std(np.diff(np.log(mark))[99 - h:99], ddof=1))
    assert r["basis"] == pytest.approx(mark[99] / x["oracle_px"][99] - 1)
    assert r["premium"] == x["premium"][99]
    assert r["funding_level"] == funding[99]
    assert r["target"] == pytest.approx(np.log1p(10000 * abs(np.log(mark[101] / mark[100]))))
    assert r["feature_cutoff_ms"] == 99 * risk.HOUR
    assert not row(table, 72)["matched_features_valid"]
    assert row(table, 73)["matched_features_valid"]
    assert not row(table, 109)["target_valid"]
    assert not any(n in risk.PRICE + risk.NATIVE for n in ("mark_px", "open_interest", "symbol"))


def test_future_perturbation_invariance():
    source = hourly()
    cutoff = 33 * 24 * risk.HOUR
    changed = source.with_columns([
        pl.when(pl.col("decision_ms") >= cutoff).then(pl.col(name) * 2).otherwise(pl.col(name)).alias(name)
        for name in ("mark_px", "oracle_px", "open_interest", "funding_estimate_hourly", "premium")])
    a, b = risk.features(source), risk.features(changed)
    cols = ["decision_ms", "symbol", *risk.PRICE, *risk.NATIVE]
    assert a.filter(pl.col("decision_ms") <= cutoff).select(cols).equals(
        b.filter(pl.col("decision_ms") <= cutoff).select(cols))
    # The label ending at cutoff changes; no preceding label or matured training label does.
    assert a.filter(pl.col("target_maturity_ms") < cutoff).equals(
        b.filter(pl.col("target_maturity_ms") < cutoff))
    day = 32 * risk.DAY
    assert risk.train_rows(a, day).equals(risk.train_rows(b, day))


@pytest.mark.parametrize("kind", ["missing_row", "unavailable", "nonpositive", "nan"])
def test_gaps_never_bridge_or_impute(kind):
    source = hourly(200)
    mask = (pl.col("symbol") == "BTC") & (pl.col("decision_ms") == 90 * risk.HOUR)
    if kind == "missing_row":
        source = source.filter(~mask)
    elif kind == "unavailable":
        source = source.with_columns(pl.when(mask).then(False).otherwise(pl.col("context_available"))
                                     .alias("context_available"))
    else:
        source = source.with_columns(pl.when(mask).then(0. if kind == "nonpositive" else float("nan"))
                                     .otherwise(pl.col("mark_px")).alias("mark_px"))
    table = risk.features(source)
    assert not row(table, 89)["target_valid"]
    assert not row(table, 91)["price_valid"]
    assert not row(table, 110)["price_valid"]
    assert row(table, 164)["price_valid"]
    if kind == "missing_row":
        assert row(table, 91)["gap_before_hours"] == 1


def test_shared_eligibility_keeps_price_complete_but_native_missing():
    source = hourly(110).with_columns(pl.when(pl.col("decision_ms") == 99 * risk.HOUR)
                                     .then(None).otherwise(pl.col("premium")).alias("premium"))
    table = risk.features(source)
    r = row(table, 100)
    assert r["price_valid"] and not r["native_valid"] and not r["matched_features_valid"]
    models = dict.fromkeys(risk.MODELS, 1.)
    models.update({n: None for n in risk.MODELS if n != "training_mean"})
    predicted = risk.forecast_day(table, 4 * risk.DAY, models)
    x = row(predicted, 100)
    assert all(x[n + "_status"] == "excluded_features" and x[n] is None for n in risk.MODELS)


@pytest.fixture(scope="module")
def fitted():
    table = risk.features(hourly())
    day = 32 * risk.DAY
    models, info = risk.fit_day(table, day)
    return table, day, models, info


def test_maturity_train_only_scaling_fixed_models_and_repeatability(fitted):
    table, day, models, info = fitted
    train = risk.train_rows(table, day)
    assert train["decision_ms"].min() == day - 28 * risk.DAY
    assert train["decision_ms"].max() == day - risk.HOUR
    assert info["max_label_maturity_ms"] == day
    assert risk.first_day(table) == 32 * risk.DAY
    assert info["min_samples_leaf"] == max(10, math.ceil(.05 * train.height))
    for name in risk.MODELS[:-1]:
        cols = risk.PRICE + risk.NATIVE if name.startswith("native") else risk.PRICE
        assert info["models"][name]["status"] == "fitted"
        np.testing.assert_allclose(models[name][0].mean_, train.select(cols).to_numpy().mean(axis=0))
        assert info["models"][name]["features"] == list(cols)
    tree = models["price_trees"][1]
    assert tree.n_estimators == 256 and tree.max_depth == 5 and tree.random_state == risk.SEED
    assert models["price_ridge"][1].alpha == 100
    assert models["training_mean"] == pytest.approx(train["target"].mean())
    repeated, _ = risk.fit_day(table, day)
    a, b = risk.forecast_day(table, day, models), risk.forecast_day(table, day, repeated)
    for name in risk.MODELS:
        np.testing.assert_allclose(a[name], b[name], atol=1e-12)


def test_failures_preserved_and_nonfinite_not_scored(fitted, monkeypatch):
    table, day, _, _ = fitted

    def bad_fit(*args, **kwargs):
        raise FloatingPointError("synthetic invalid math")

    monkeypatch.setattr(risk, "ExtraTreesRegressor", bad_fit)
    models, info = risk.fit_day(table, day)
    assert info["models"]["price_trees"]["status"] == "failed"
    assert "synthetic invalid math" in info["models"]["native_trees"]["reason"]
    result = risk.forecast_day(table, day, models)
    assert result["price_trees_status"].unique().to_list() == ["failed_fit"]
    results, _, _ = risk.score(result)
    assert results["trees"]["status"] == "no_scored_pairs"

    class Broken:
        def predict(self, x):
            raise ValueError("synthetic")

    class Nonfinite:
        def predict(self, x):
            return np.full(len(x), np.inf)

    models["price_trees"], models["native_trees"] = Broken(), Nonfinite()
    result = risk.forecast_day(table, day, models)
    assert result["price_trees_status"][0].startswith("failed_predict:ValueError")
    assert result["native_trees_status"][0] == "failed_nonfinite_prediction"
    assert result["native_trees"].null_count() == result.height


def test_daily_pair_metrics_and_block_bootstrap(fitted):
    table, day, models, _ = fitted
    predicted = pl.concat([risk.forecast_day(table, day + i * risk.DAY, models) for i in range(3)])
    results, daily, asset = risk.score(predicted)
    for family in ("trees", "ridge"):
        part = predicted.filter(pl.col("target_valid"))
        expected = np.mean((part[f"price_{family}"].to_numpy() - part["target"].to_numpy()) ** 2 -
                           (part[f"native_{family}"].to_numpy() - part["target"].to_numpy()) ** 2)
        assert results[family]["mse_improvement"] == pytest.approx(expected)
        assert results[family]["bootstrap"]["draws"] == 10000
    assert daily.height == 6 and asset.height == 18
    a = risk.block_interval(np.arange(6) * risk.DAY, np.arange(6))
    assert a == risk.block_interval(np.arange(6) * risk.DAY, np.arange(6))
    assert a["valid_blocks"] == 4
    assert risk.block_interval(np.array([0, 1, 3]) * risk.DAY, [1, 2, 3])["ci95"] is None
    assert risk.block_interval(np.arange(4) * risk.DAY, [1, np.nan, 3, 4])["ci95"] is None


def test_source_era_sensitivity_reuses_all_fixed_forecasts(fitted):
    table, day, models, _ = fitted
    predicted = pl.concat([risk.forecast_day(table, day + i * risk.DAY, models) for i in range(3)])
    cutoff = day + risk.DAY + 8 * risk.HOUR
    reports, daily, _ = risk.era_sensitivity(predicted, cutoff)
    assert reports["legacy_before_cutover"]["forecast_rows"] == 32 * 3
    assert reports["native_at_or_after_cutover"]["forecast_rows"] == 40 * 3
    assert reports["cutover_utc_day"]["forecast_rows"] == 24 * 3
    assert reports["native_with_73h_feature_history"]["status"] == "no_forecasts"
    assert daily["era_slice"].n_unique() == 4


@pytest.mark.parametrize("kind", ["empty", "asset", "duplicate", "fractional_time", "null_time", "time_type",
                                  "field_type", "flag_type", "future_clock"])
def test_input_guards(kind):
    source = hourly(100)
    if kind == "empty":
        source = source.head(0)
    elif kind == "asset":
        source = source.filter(pl.col("symbol") != "LINK")
    elif kind == "duplicate":
        source = pl.concat([source, source.head(1)])
    elif kind == "fractional_time":
        source = source.with_columns(pl.col("decision_ms") + 1)
    elif kind == "null_time":
        source = source.with_columns(pl.lit(None, dtype=pl.Int64).alias("decision_ms"))
    elif kind == "time_type":
        source = source.with_columns(pl.col("decision_ms").cast(pl.Float64))
    elif kind == "field_type":
        source = source.with_columns(pl.col("mark_px").cast(pl.String))
    elif kind == "flag_type":
        source = source.with_columns(pl.col("context_available").cast(pl.Int64))
    else:
        source = source.with_columns((pl.col("decision_ms") + 1).alias("event_ms"))
    with pytest.raises(ValueError):
        risk.features(source)


def test_insufficient_history_guards():
    table = risk.features(hourly(50))
    with pytest.raises(ValueError, match="No usable"):
        risk.first_day(table)
    with pytest.raises(ValueError, match="Insufficient"):
        risk.fit_day(table, 10 * risk.DAY)


def test_frozen_end_to_end_synthetic_run(tmp_path):
    qualification = tmp_path / "qualification"
    qualification.mkdir(parents=True)
    history = hourly(48)
    cutover = 24 * risk.HOUR
    history.filter(pl.col("decision_ms") < cutover).write_parquet(
        qualification / "hourly_retrospective_hyperliquid_funding_history.parquet")
    history.filter(pl.col("decision_ms") >= cutover).write_parquet(
        qualification / "hourly_retrospective_native_market_context.parquet")
    source = tmp_path / "qualified_hourly.parquet"
    hourly(33 * 24 + 1).write_parquet(source)
    out = tmp_path / "out"
    risk.freeze(source, out, qualification)
    plan = json.loads((out / "plan.json").read_text())
    assert plan["source_cutover_ms"] == cutover
    assert plan["pins"][str(SOURCE)] == risk.digest(SOURCE)
    risk.run(out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["all_pins_unchanged"]
    assert summary["forecast_days"] == 2
    forecast = pl.read_parquet(out / "predictions.parquet")
    assert forecast.height == 75 and forecast["target_valid"].sum() == 72
    diagnostics = json.loads((out / "model_provenance.json").read_text())
    for model in diagnostics:
        assert model["max_label_maturity_ms"] <= model["fit_boundary_ms"]
        assert risk.digest(model["model_path"]) == model["model_sha256"]
    assert pl.read_csv(out / "asset_scores.csv").height == 6
    with pytest.raises(FileExistsError):
        risk.run(out)
    source.write_bytes(b"changed after pin")
    with pytest.raises(RuntimeError, match="Frozen input/source changed"):
        risk.run(out)


def test_freeze_and_unscored_date_guards(tmp_path, fitted):
    with pytest.raises(FileNotFoundError, match="not ready"):
        risk.freeze(tmp_path / "absent.parquet", tmp_path / "out")
    bad = tmp_path / "bad.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(bad)
    with pytest.raises(ValueError, match="schema"):
        risk.freeze(bad, tmp_path / "out")
    table, day, models, _ = fitted
    predicted = risk.forecast_day(table, day, models).with_columns(pl.lit(None, dtype=pl.Float64).alias("price_trees"))
    results, daily, _ = risk.score(predicted)
    assert results["trees"]["status"] == "no_scored_pairs"
    assert daily.filter(pl.col("model_family") == "trees")["scored_rows"].to_list() == [0]
