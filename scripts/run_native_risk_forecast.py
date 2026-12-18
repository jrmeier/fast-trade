"""Frozen retrospective next-hour mark-risk comparison; no executable-price claims."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

for _name in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import joblib  # noqa: E402 -- numerical thread limits precede imports
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402


from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = archive_root() / "reports/usable_research_20261024/native_risk"
HOUR = 3_600_000
DAY = 24 * HOUR
SEED = 20261024
ASSETS = ("BTC", "ETH", "LINK")
PRICE = tuple([f"return_{h}" for h in (1, 6, 24)] + [f"vol_{h}" for h in (6, 24, 72)]
              + [f"abs_return_{h}" for h in (1, 6, 24)])
NATIVE = ("funding_level", "funding_change_1", "funding_change_6", "funding_change_24",
          "log_oi_change_1", "log_oi_change_6", "log_oi_change_24", "basis", "premium")
MODELS = ("price_trees", "native_trees", "price_ridge", "native_ridge", "training_mean")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def features(frame):
    """One-hour lag on BOTH sets; preserve source rows, gaps and unknowns as NaNs."""
    required = {"decision_ms", "symbol", "context_available", "mark_px", "oracle_px",
                "funding_estimate_hourly", "open_interest", "premium"}
    if not required <= set(frame.columns) or not frame.height:
        raise ValueError("Nonempty qualified hourly table with all required columns is required")
    if set(frame["symbol"].to_list()) != set(ASSETS):
        raise ValueError("Exactly BTC, ETH, LINK required; identity is never a model input")
    if not frame.schema["decision_ms"].is_integer() or frame["decision_ms"].null_count():
        raise ValueError("decision_ms must be nonnull integer UTC milliseconds")
    if frame.schema["context_available"] != pl.Boolean or any(
            not frame.schema[name].is_numeric() for name in required - {"decision_ms", "symbol", "context_available"}):
        raise ValueError("Numeric economic fields and boolean context_available required")
    if frame.select(pl.struct("symbol", "decision_ms").n_unique()).item() != frame.height:
        raise ValueError("Duplicate asset/hour")
    if frame.filter(pl.col("decision_ms") % HOUR != 0).height:
        raise ValueError("Only exact UTC hourly boundaries are accepted")
    pieces = []
    for asset in ASSETS:
        g = frame.filter(pl.col("symbol") == asset).sort("decision_ms")
        t = g["decision_ms"].to_numpy()
        available = g["context_available"].fill_null(False).to_numpy().astype(bool)
        for clock in ("event_ms", "asof_ms"):
            if clock in g.columns and g.filter(
                    pl.col("context_available") & (pl.col(clock) > pl.col("decision_ms"))).height:
                raise ValueError("Qualified source clock is after decision boundary")

        def raw(name, positive=False):
            x = g[name].cast(pl.Float64, strict=True).to_numpy().copy()
            x[~available | ~np.isfinite(x) | ((x <= 0) if positive else False)] = np.nan
            return x

        def lag(x, h):
            y = np.full(len(x), np.nan)
            if h < len(x):
                y[h:] = np.where(t[h:] - t[:-h] == h * HOUR, x[:-h], np.nan)
            return y

        def full(x, h):
            valid = pl.Series(np.isfinite(x).astype(int)).rolling_sum(h, min_samples=h).to_numpy() == h
            return valid & np.isfinite(lag(np.ones(len(t)), h - 1)) if h > 1 else valid

        def difference(x, h):
            return np.where(full(x, h + 1), x - lag(x, h), np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            mark = raw("mark_px", True)
            logmark = np.log(mark)
            r = difference(logmark, 1)
            values = {f"return_{h}": difference(logmark, h) for h in (1, 6, 24)}
            for h in (6, 24, 72):
                std = pl.Series(r).fill_nan(None).rolling_std(h, min_samples=h, ddof=1).to_numpy()
                values[f"vol_{h}"] = np.where(full(r, h), std, np.nan)
            values.update({f"abs_return_{h}": np.abs(values[f"return_{h}"]) for h in (1, 6, 24)})
            funding = raw("funding_estimate_hourly")
            oi = np.log(raw("open_interest", True))
            values["funding_level"] = funding
            for h in (1, 6, 24):
                values[f"funding_change_{h}"] = difference(funding, h)
                values[f"log_oi_change_{h}"] = difference(oi, h)
            values["basis"] = mark / raw("oracle_px", True) - 1
            values["premium"] = raw("premium")
            future = np.full(len(t), np.nan)
            if len(t) > 1:
                future[:-1] = np.where(np.diff(t) == HOUR, mark[1:], np.nan)
            target = np.log1p(10000 * np.abs(np.log(future / mark)))
        extra = {name: lag(values[name], 1) for name in PRICE + NATIVE}
        extra.update(target=target, feature_cutoff_ms=t - HOUR, target_maturity_ms=t + HOUR,
                     gap_before_hours=np.r_[0, np.diff(t) // HOUR - 1])
        g = g.with_columns([pl.Series(name, x).fill_nan(None) for name, x in extra.items()])
        g = g.with_columns([
            pl.all_horizontal([pl.col(n).is_finite().fill_null(False) for n in PRICE]).alias("price_valid"),
            pl.all_horizontal([pl.col(n).is_finite().fill_null(False) for n in NATIVE]).alias("native_valid"),
            pl.col("target").is_finite().fill_null(False).alias("target_valid"),
        ]).with_columns((pl.col("price_valid") & pl.col("native_valid")).alias("matched_features_valid"))
        pieces.append(g)
    return pl.concat(pieces).sort("decision_ms", "symbol")


def first_day(table):
    """28 elapsed calendar days after each asset's first matched feature observation."""
    starts = []
    for asset in ASSETS:
        valid = table.filter((pl.col("symbol") == asset) & pl.col("matched_features_valid"))
        if not valid.height:
            raise ValueError(f"No usable feature history for {asset}")
        starts.append(valid["decision_ms"].min() + 28 * DAY)
    return math.ceil(max(starts) / DAY) * DAY


def train_rows(table, day):
    return table.filter((pl.col("decision_ms") >= day - 28 * DAY) &
                        (pl.col("target_maturity_ms") <= day) & pl.col("target_valid") &
                        pl.col("matched_features_valid"))


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def fit_day(table, day):
    """Fit only matured prior labels; no feature selection, imputation or clipping."""
    train = train_rows(table, day)
    if train.height < 2 or set(train["symbol"].to_list()) != set(ASSETS):
        raise ValueError("Insufficient pooled training rows/all three assets required")
    y = train["target"].to_numpy()
    leaf = max(10, math.ceil(.05 * len(y)))
    info = {"fit_boundary_ms": day, "train_first_ms": train["decision_ms"].min(),
            "train_last_ms": train["decision_ms"].max(), "max_label_maturity_ms":
            train["target_maturity_ms"].max(), "training_rows": len(y), "min_samples_leaf": leaf,
            "rows_by_asset": train.group_by("symbol").len().sort("symbol").to_dicts(),
            "target_sha256": array_hash(y), "models": {}}
    models = {}
    for name in MODELS:
        cols = PRICE + NATIVE if name.startswith("native") else PRICE
        x = train.select(cols).to_numpy()
        try:
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite training arrays")
            if name == "training_mean":
                model = float(np.mean(y))
                scaler = None
            else:
                estimator = (ExtraTreesRegressor(
                    n_estimators=256, max_depth=5, min_samples_leaf=leaf, random_state=SEED, n_jobs=8)
                             if name.endswith("trees") else Ridge(alpha=100))
                model = make_pipeline(StandardScaler(), estimator)
                with threadpool_limits(limits=1):
                    model.fit(x, y)
                scaler = model[0]
            models[name] = model
            info["models"][name] = {"status": "fitted", "features": list(cols) if scaler else [],
                                    "x_sha256": array_hash(x) if scaler else None,
                                    "scaler_mean": scaler.mean_.tolist() if scaler else None,
                                    "scaler_scale": scaler.scale_.tolist() if scaler else None}
        except Exception as exc:
            models[name] = None
            info["models"][name] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    return models, info


def forecast_day(table, day, models):
    test = table.filter((pl.col("decision_ms") >= day) & (pl.col("decision_ms") < day + DAY))
    eligible = test["matched_features_valid"].to_numpy()
    output = test.with_columns(pl.lit(day).alias("model_fit_boundary_ms"))
    for name in MODELS:
        prediction = np.full(test.height, np.nan)
        status = np.full(test.height, "excluded_features", dtype=object)
        model = models[name]
        if model is None:
            status[eligible] = "failed_fit"
        elif eligible.any():
            try:
                cols = PRICE + NATIVE if name.startswith("native") else PRICE
                with threadpool_limits(limits=1):
                    values = (np.full(int(eligible.sum()), model) if name == "training_mean" else
                              model.predict(test.filter(pl.col("matched_features_valid")).select(cols).to_numpy()))
                good = np.isfinite(values)
                prediction[eligible] = np.where(good, values, np.nan)
                status[eligible] = np.where(good, "predicted", "failed_nonfinite_prediction")
            except Exception as exc:
                status[eligible] = f"failed_predict:{type(exc).__name__}:{exc}"
        output = output.with_columns(pl.Series(name, prediction).fill_nan(None),
                                     pl.Series(name + "_status", status.tolist()))
    return output


def block_interval(dates, differences, draws=10000):
    """Moving 3-calendar-day blocks; never treat hours/assets as independent."""
    dates, values = np.asarray(dates), np.asarray(differences, float)
    blocks = [values[i:i + 3] for i in range(len(values) - 2)
              if np.isfinite(values[i:i + 3]).all() and np.all(np.diff(dates[i:i + 3]) == DAY)]
    n = int(np.isfinite(values).sum())
    if not blocks:
        return {"status": "insufficient_contiguous_days", "days": n, "valid_blocks": 0, "ci95": None}
    rng = np.random.default_rng(SEED)
    samples = np.asarray(blocks)[rng.integers(len(blocks), size=(draws, math.ceil(n / 3)))].reshape(draws, -1)
    means = samples[:, :n].mean(axis=1)
    return {"status": "descriptive_only", "days": n, "valid_blocks": len(blocks), "draws": draws,
            "block_days": 3, "ci95": np.quantile(means, [.025, .975]).tolist()}


def score(predictions):
    results, daily, asset_daily = {}, [], []
    first = predictions["decision_ms"].min() // DAY * DAY
    last = predictions["decision_ms"].max() // DAY * DAY
    calendar = pl.DataFrame({"day_ms": np.arange(first, last + DAY, DAY)})
    for family in ("trees", "ridge"):
        p, r = f"price_{family}", f"native_{family}"
        valid = predictions.filter(pl.col("target_valid") & pl.col(p).is_finite() & pl.col(r).is_finite() &
                                   pl.col("training_mean").is_finite())
        valid = valid.with_columns((pl.col("decision_ms") // DAY * DAY).alias("day_ms"))
        for name in (p, r, "training_mean"):
            valid = valid.with_columns(((pl.col(name) - pl.col("target")) ** 2).alias(name + "_se"),
                                       (pl.col(name) - pl.col("target")).abs().alias(name + "_ae"))
        expressions = [pl.len().alias("scored_rows")] + [
            pl.col(name + suffix).mean().alias(label + metric)
            for name, label in [(p, "price_"), (r, "native_"), ("training_mean", "baseline_")]
            for suffix, metric in [("_se", "mse"), ("_ae", "mae")]]
        aggregate = calendar.join(valid.group_by("day_ms").agg(expressions), on="day_ms", how="left")
        aggregate = aggregate.sort("day_ms").with_columns(pl.col("scored_rows").fill_null(0)).with_columns(
            (pl.col("price_mse") - pl.col("native_mse")).alias("mse_improvement"),
            (pl.col("price_mae") - pl.col("native_mae")).alias("mae_improvement"))
        per_asset = valid.group_by("symbol", "day_ms").agg(expressions).sort("symbol", "day_ms")
        daily.extend(aggregate.with_columns(pl.lit(family).alias("model_family")).to_dicts())
        asset_daily.extend(per_asset.with_columns(pl.lit(family).alias("model_family")).to_dicts())
        if not valid.height:
            results[family] = {"status": "no_scored_pairs"}
            continue
        improvement = aggregate["mse_improvement"].mean()
        results[family] = {"status": "scored", "days": aggregate.filter(pl.col("scored_rows") > 0).height,
                           "unscored_days": aggregate.filter(pl.col("scored_rows") == 0).height,
                           "paired_rows": valid.height,
                           "daily_equal_weighted": {col: aggregate[col].mean() for col in
                                                    ("price_mse", "native_mse", "baseline_mse", "price_mae",
                                                     "native_mae", "baseline_mae", "mae_improvement")},
                           "mse_improvement": improvement, "relative_mse_improvement":
                           improvement / aggregate["price_mse"].mean() if aggregate["price_mse"].mean() else None,
                           "native_better_days": aggregate.filter(pl.col("mse_improvement") > 0).height,
                           "bootstrap": block_interval(aggregate["day_ms"].to_numpy(),
                                                       aggregate["mse_improvement"].to_numpy())}
    return results, pl.DataFrame(daily), pl.DataFrame(asset_daily)


def era_sensitivity(predictions, cutover):
    """Same frozen forecasts, descriptive slices; never refit or select by era."""
    t = pl.col("decision_ms")
    day = cutover // DAY * DAY
    slices = {"legacy_before_cutover": t < cutover, "native_at_or_after_cutover": t >= cutover,
              "cutover_utc_day": (t >= day) & (t < day + DAY),
              "first_four_cutover_utc_days": (t >= day) & (t < day + 4 * DAY),
              "native_with_73h_feature_history": t >= cutover + 73 * HOUR}
    reports, daily_rows, asset_rows = {}, [], []
    for name, mask in slices.items():
        subset = predictions.filter(mask)
        if not subset.height:
            reports[name] = {"status": "no_forecasts"}
            continue
        scores, daily, asset = score(subset)
        reports[name] = {"first_ms": subset["decision_ms"].min(), "last_ms": subset["decision_ms"].max(),
                         "forecast_rows": subset.height, "scores": scores}
        daily_rows.extend(daily.with_columns(pl.lit(name).alias("era_slice")).to_dicts())
        if asset.height:
            asset_rows.extend(asset.with_columns(pl.lit(name).alias("era_slice")).to_dicts())
    return reports, pl.DataFrame(daily_rows), pl.DataFrame(asset_rows)


def freeze(input_path, out, qualification=None):
    if not input_path.is_file():
        raise FileNotFoundError("Qualified combined handoff is not ready; dependent scoring remains paused")
    # Validate structure/features, but deliberately do not construct targets or models before the pin.
    schema = pl.read_parquet_schema(input_path)
    if not {"decision_ms", "symbol", "mark_px", "context_available"} <= set(schema):
        raise ValueError("Qualified input schema is incomplete")
    ready_path = input_path.parent / "handoff_ready.json"
    if ready_path.exists():
        ready = json.loads(ready_path.read_text())
        manifest = json.loads((input_path.parent / "merge_manifest.json").read_text())
        if not ready.get("ready") or ready.get("blocking_schema_or_economic_mismatch_detected") or \
                manifest["output"]["sha256"] != digest(input_path):
            raise ValueError("Handoff is not verified or its data hash changed")
    files = [Path(__file__).resolve(), ROOT / "test/test_native_risk_forecast.py", input_path,
             ROOT / "scripts/qualify_native_context.py",
             archive_root() / "reports/resource_research_20261024/data_inventory.json"]
    qualification = qualification or archive_root() / "reports/usable_research_20261024/native_context/qualification_v2"
    native_path = qualification / "hourly_retrospective_native_market_context.parquet"
    history_path = qualification / "hourly_retrospective_hyperliquid_funding_history.parquet"
    native = pl.read_parquet(native_path).filter(pl.col("context_available"))
    common = native.group_by("decision_ms").agg(pl.col("symbol").n_unique().alias("assets"))
    cutover = common.filter(pl.col("assets") == 3)["decision_ms"].min()
    premium_coverage = {}
    for name, path in [("legacy", history_path), ("native", native_path)]:
        source = pl.read_parquet(path).filter(pl.col("context_available"))
        premium_coverage[name] = source.select(
            pl.len().alias("available_rows"),
            pl.col("premium").is_finite().sum().alias("premium_finite")).row(0, named=True)
        if premium_coverage[name]["available_rows"] != premium_coverage[name]["premium_finite"]:
            raise ValueError("Premium coverage changed; resolve optional feature BEFORE freezing/scoring")
    files += [native_path, history_path, qualification / "field_dictionary.json",
              qualification / "artifact_manifest.json", qualification.parent / "writer_semantics.json",
              out / "engine_api.txt", out / "focused_tests.txt", out / "focused_flake8.txt"]
    files = [p for p in files if p.is_file()]
    files += sorted(input_path.parent.glob("*.json"))
    files += sorted(input_path.parent.glob("*.py"))
    plan = {"frozen_at_utc": utc_now(), "input": str(input_path.resolve()), "assets": ASSETS,
            "price_features": PRICE, "added_native_features": NATIVE, "input_lag_hours": 1,
            "target": "log1p(10000*abs(log(mark[t+1]/mark[t]))) on consecutive valid hours",
            "feature_formulas": {"returns": "log mark[s]/mark[s-h], all intervening hours valid",
                                 "volatility": "sample std(ddof=1) of last h one-hour log returns",
                                 "absolute_returns": "abs(h-hour log return)",
                                 "funding": "estimate level and arithmetic changes at 1/6/24h",
                                 "oi": "log openInterest changes at 1/6/24h; no raw level",
                                 "basis": "mark/oracle-1", "premium": "qualified native premium",
                                 "s": "t-1h for every feature in both sets; no imputation"},
            "source_cutover_ms": cutover, "premium_coverage_before_freeze": premium_coverage,
            "source_era_sensitivity": "Same forecasts sliced legacy/native, cutover UTC day, first4cutover UTCdays,"
                                      "and native after73h for fully native feature history. Last8days are not"
                                      "independent new-market confirmation; pooled training still includes legacy.",
            "training": "Daily UTC00 pooled last28 calendar days; labels mature <=fit boundary. Start after"
                        "28 elapsed days from latest asset first matched feature. Gaps excluded, never compressed.",
            "models": {"primary": "ExtraTrees256 depth5 minleaf=max(10,ceil(.05*ntrain)) seed20261024 n_jobs8",
                       "sensitivity": "Ridge alpha100", "baseline": "unconditional training target mean",
                       "preprocessing": "train-only StandardScaler; fixed complete-case shared population; no clipping"},
            "inference": "Daily mean squared-error difference price-native, equal day weight; descriptive95%"
                         "moving3-calendar-day block bootstrap10000 draws seed20261024; MAE and asset/date stability",
            "limitations": "Already-exposed historical retrospective snapshots, no certified receipt clocks;"
                           "one-hour lag does not repair unknown historical availability. Legacy namespace/writer"
                           " deployment is unverified. Mark risk only, no PnL/alpha.",
            "failure_policy": "Keep all source rows/statuses, every later forecast date and model failure; no retuning",
            "runtime": {"workers": 8, "numerical_threads": 1},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__,
                         "sklearn": sklearn.__version__, "joblib": joblib.__version__},
            "pins": {str(p.resolve()): digest(p) for p in dict.fromkeys(files)}}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", plan)
    print(json.dumps({"status": "frozen_before_scoring", "plan_sha256": digest(out / "plan.json")}))


def run(out):
    plan = json.loads((out / "plan.json").read_text())
    for path, expected in plan["pins"].items():
        if digest(path) != expected:
            raise RuntimeError(f"Frozen input/source changed: {path}")
    write_json(out / "RUN_STARTED.json", {"started_utc": utc_now(), "plan_sha256": digest(out / "plan.json")})
    started, cpu = time.perf_counter(), time.process_time()
    table = features(pl.read_parquet(plan["input"]))
    table.write_parquet(out / "features_and_statuses.parquet")
    start = first_day(table)
    days = range(start, table["decision_ms"].max() // DAY * DAY + 1, DAY)
    predictions, diagnostics = [], []
    (out / "models").mkdir()
    for day in days:
        try:
            models, info = fit_day(table, day)
        except Exception as exc:
            models = dict.fromkeys(MODELS)
            info = {"fit_boundary_ms": day, "status": "failed_training", "reason": f"{type(exc).__name__}: {exc}"}
        path = out / "models" / f"{day}.joblib"
        joblib.dump(models, path, compress=3)
        info.update(model_path=str(path), model_sha256=digest(path), computed_utc=utc_now())
        diagnostics.append(info)
        forecast = forecast_day(table, day, models)
        predictions.append(forecast)
        with (out / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps({"day_ms": day, "forecast_rows": forecast.height,
                                     "matched_features": forecast["matched_features_valid"].sum(),
                                     "fit_status": info.get("status", "see_models")}) + "\n")
    write_json(out / "model_provenance.json", diagnostics)
    if not predictions:
        write_json(out / "summary.json", {"status": "insufficient_28day_history", "start_ms": start})
        return
    predicted = pl.concat(predictions)
    predicted.write_parquet(out / "predictions.parquet")
    results, daily, asset_daily = score(predicted)
    daily.write_csv(out / "daily_scores.csv")
    asset_daily.write_csv(out / "asset_daily_scores.csv")
    if asset_daily.height:
        asset_daily.group_by("symbol", "model_family").agg(
            pl.col("day_ms").n_unique().alias("scored_days"), pl.col("scored_rows").sum().alias("scored_rows"),
            *[pl.col(n).mean() for n in ("price_mse", "native_mse", "baseline_mse", "price_mae", "native_mae")]
        ).sort("symbol", "model_family").write_csv(out / "asset_scores.csv")
    eras, era_daily, era_assets = era_sensitivity(predicted, plan["source_cutover_ms"])
    write_json(out / "source_era_scores.json", eras)
    era_daily.write_csv(out / "source_era_daily_scores.csv")
    era_assets.write_csv(out / "source_era_asset_daily_scores.csv")
    counts = {name: predicted.group_by(name + "_status").len().to_dicts() for name in MODELS}
    failures = {name: predicted.filter(pl.col(name + "_status").str.starts_with("failed")).height for name in MODELS}
    exclusions = table.group_by("symbol", "price_valid", "native_valid", "matched_features_valid", "target_valid").len()
    summary = {"status": "completed_with_failures" if any(failures.values()) else "completed_retrospective_diagnostic",
               "plan_sha256": digest(out / "plan.json"), "failed_predictions": failures,
               "first_forecast_ms": start, "source_rows": table.height, "forecast_rows": predicted.height,
               "forecast_days": len(predictions), "counts_by_model": counts, "scores": results,
               "exclusions": exclusions.to_dicts(),
               "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               "limitations": plan["limitations"],
               "all_pins_unchanged": all(digest(p) == h for p, h in plan["pins"].items())}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--qualification", type=Path, help="Local directory from qualify_native_context.py")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.input is None:
            parser.error("--freeze requires --input qualified combined hourly parquet")
        freeze(args.input.resolve(), args.out.resolve(), args.qualification.resolve() if args.qualification else None)
    else:
        run(args.out.resolve())


if __name__ == "__main__":
    main()
