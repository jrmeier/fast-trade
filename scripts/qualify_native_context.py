#!/usr/bin/env python
"""Qualify public context archives without labels, predictive scores or live writes."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import time

os.environ["POLARS_MAX_THREADS"] = "8"
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
TABLES = ("hyperliquid_funding_history", "hyperliquid_perpetual_meta", "hyperliquid_funding_settlement")
ASSETS = ("BTC", "ETH", "LINK")
HOUR = 3_600_000
LOWER_MS = 1_577_836_800_000  # 2020-01-01; reject wrong timestamp units, not a fitted cutoff.
VALUES = ("funding", "premium", "mark_px", "oracle_px", "mid_px", "open_interest", "day_ntl_vlm",
          "max_leverage", "sz_decimals", "is_delisted", "prev_day_px", "impact_pxs", "instrument_json")
PROJECT = ("id", "symbol", "ts_ms", "observed_at_ms", "received_ts_ms", "created_at", "updated_at",
           "deleted_at", "network", "dex", "source", *VALUES)
CONTEXT_VALUES = ("funding", "premium", "mark_px", "oracle_px", "mid_px", "open_interest", "day_ntl_vlm")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (dt.datetime, dt.date, Path)):
        return str(value)
    return value


def write_json(path, value):
    with Path(path).open("x") as output:
        json.dump(plain(value), output, indent=2, allow_nan=False)
        output.write("\n")


def write_parquet(path, frame):
    with Path(path).open("xb") as output:
        frame.write_parquet(output, compression="zstd", statistics=True)


def utc(milliseconds):
    return dt.datetime.fromtimestamp(milliseconds / 1000, dt.timezone.utc).isoformat() if milliseconds else None


def source_manifest(exports, plan, writer_files=()):
    """Pin every exact input before scanning selected data; do not scan other export tables."""
    manifest = {"plan_sha256": digest(plan), "sources": {}, "code": {}, "versions": {"polars": pl.__version__},
                "prior_inspection_and_scope": {}}
    for name in ("plan_native_addendum.json", "discovery_profile.json", "writer_semantics.json"):
        if (plan.parent / name).exists():
            manifest["prior_inspection_and_scope"][name] = digest(plan.parent / name)
    for path in [Path(__file__), ROOT / "test/test_qualify_native_context.py", *writer_files]:
        manifest["code"][str(path)] = digest(path)
    for table in TABLES:
        name = table.replace("_", "-")
        checkpoint = exports / f"local-20261017-{name}" / "checkpoint.json"
        entry = json.loads(checkpoint.read_text())["datasets"][table]
        paths = sorted((exports / f"export_id=local-20261017-{name}" / f"table={table}" /
                        "_fragments").glob("*.parquet"))
        if not paths:
            raise ValueError(f"Missing source fragments: {table}")
        schemas, files = {}, []
        for path in paths:
            meta = pq.ParquetFile(path)
            schema = str(meta.schema_arrow)
            schemas[schema] = schemas.get(schema, 0) + 1
            files.append({"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size,
                          "rows": meta.metadata.num_rows})
        if len(schemas) != 1 or sum(x["rows"] for x in files) != entry["rows"]:
            raise ValueError(f"Schema drift or checkpoint row mismatch: {table}")
        manifest["sources"][table] = {"files": files, "schemas": schemas, "checkpoint": str(checkpoint),
                                      "checkpoint_sha256": digest(checkpoint), "rows": entry["rows"]}
    return manifest


def stage_selected(files, destination):
    """Project public columns and filter three symbols in a streaming Polars scan."""
    q = pl.scan_parquet(files, low_memory=True, row_index_name="_scan_row", include_file_paths="_source_path")
    columns = q.collect_schema().names()
    selected = [c for c in PROJECT if c in columns] + ["_scan_row", "_source_path"]
    q = q.select(selected).filter(pl.col("symbol").str.strip_chars().str.to_uppercase().is_in(ASSETS))
    with Path(destination).open("xb") as output:
        q.sink_parquet(output, compression="zstd", engine="streaming")


def native_manifest(root):
    """Verify the fixed October study interval against local publisher markers."""
    files = []
    for table in ("market_context", "instrument_metadata"):
        for day in range(12, 21):
            path = root / table / "symbol=ALL" / f"date=2026-10-{day:02d}" / "part.parquet"
            marker = path.with_name("_DONE.json")
            info = json.loads(marker.read_text())
            meta = pq.ParquetFile(path)
            actual = digest(path)
            if (actual != info["sha256"] or path.stat().st_size != info["out_bytes"]
                    or meta.metadata.num_rows != info["rows"]):
                raise ValueError(f"Publisher integrity mismatch: {path}")
            files.append(dict(table=table, path=str(path), sha256=actual, bytes=info["out_bytes"],
                              rows=info["rows"], schema=str(meta.schema_arrow), marker_sha256=digest(marker),
                              marker={k: info.get(k) for k in ("min_event_dt", "max_event_dt", "written",
                                                               "rows", "out_bytes", "sha256")},
                              source_chunk_count=len(info.get("chunks", []))))
    return files


def native_projection(item):
    path = Path(item["path"])
    if digest(path) != item["sha256"]:
        raise ValueError(f"Source changed before projection: {path}")
    if item["table"] == "market_context":
        frame = pl.scan_parquet(path, row_index_name="_scan_row")
        columns = [c for c in PROJECT if c in frame.collect_schema()]
        data = (frame.select(*columns, "_scan_row")
                .filter(pl.col("symbol").str.strip_chars().str.to_uppercase().is_in(ASSETS))
                .collect(engine="streaming"))
    else:
        rows = []
        for i, row in enumerate(pl.read_parquet(path).iter_rows(named=True)):
            meta = json.loads(row.pop("metadata_json"))
            for instrument in meta.get("universe", []):
                if instrument.get("name") in ASSETS:
                    rows.append(dict(row, symbol=instrument["name"],
                                     instrument_json=json.dumps(instrument, sort_keys=True),
                                     max_leverage=instrument.get("maxLeverage"), sz_decimals=instrument.get("szDecimals"),
                                     is_delisted=bool(instrument.get("isDelisted", False)), _scan_row=i))
        data = pl.DataFrame(rows, infer_schema_length=None)
    if digest(path) != item["sha256"]:
        raise ValueError(f"Source changed during projection: {path}")
    if data.is_empty():
        raise ValueError(f"No selected instruments in {path}")
    return data.with_columns(pl.lit(str(path)).alias("_source_path"), pl.col("_scan_row").cast(pl.UInt64))


def stage_native(out, root):
    manifest = native_manifest(root)
    write_json(out / "native_source_manifest.json",
               {"root": str(root), "files": manifest, "projection_code_sha256": digest(__file__)})
    staged = {}
    for table in ("market_context", "instrument_metadata"):
        frame = pl.concat([native_projection(x) for x in manifest if x["table"] == table])
        write_parquet(out / f"selected_native_{table}.parquet", frame)
        staged["native_" + table] = frame
    return staged


def annotate(frame, table, cutoff_ms):
    """No creation/update/export timestamp is ever substituted for observed receipt."""
    additions = {"source": pl.String, "network": pl.String, "dex": pl.String, "id": pl.String,
                 "observed_at_ms": pl.Int64, "received_ts_ms": pl.Int64, "ts_ms": pl.Int64,
                 "created_at": pl.Datetime("us", "UTC"), "updated_at": pl.Datetime("us", "UTC"),
                 "deleted_at": pl.Datetime("us", "UTC")}
    frame = frame.with_columns([pl.lit(None, dtype=d).alias(c) for c, d in additions.items() if c not in frame.columns])
    frame = frame.with_columns(pl.col("symbol").alias("symbol_raw"),
                               pl.col("symbol").str.strip_chars().str.to_uppercase(),
                               pl.col("ts_ms").alias("event_ms"),
                               pl.col("created_at").dt.epoch("ms").alias("record_time_ms"),
                               pl.coalesce("observed_at_ms", "received_ts_ms").alias("receipt_ms"))
    receipt_conflict = (pl.col("observed_at_ms").is_not_null() & pl.col("received_ts_ms").is_not_null()
                        & (pl.col("observed_at_ms") != pl.col("received_ts_ms"))).fill_null(False)
    valid_event = pl.col("event_ms").is_between(LOWER_MS, cutoff_ms).fill_null(False)
    valid_receipt = (pl.col("receipt_ms").is_between(LOWER_MS, cutoff_ms) & valid_event
                     & (pl.col("receipt_ms") >= pl.col("event_ms")) & ~receipt_conflict).fill_null(False)
    namespace = pl.col("network").is_not_null() & pl.col("dex").is_not_null()
    return frame.with_columns(
        valid_event.alias("event_time_valid"), valid_receipt.alias("receipt_time_valid"),
        receipt_conflict.alias("receipt_clock_conflict"), namespace.alias("namespace_recorded"),
        pl.lit(table).alias("source_table"),
        (pl.col("receipt_ms") - pl.col("event_ms")).alias("receipt_lag_ms"))


def economic_keys(table):
    if table in ("hyperliquid_perpetual_meta",):
        return ["symbol", "record_time_ms"]  # Proxy key only: never promoted to a market-event key.
    if table in ("native_market_context", "native_instrument_metadata", "hyperliquid_funding_settlement"):
        return ["network", "dex", "symbol", "event_ms", "source"]
    return ["symbol", "event_ms", "source"]


def qualify(frame, table, cutoff_ms):
    required = {"symbol"}
    if table != "hyperliquid_perpetual_meta":
        required.add("ts_ms")
    if table != "native_instrument_metadata":
        required.add("funding")
        if table != "hyperliquid_funding_settlement":
            required.update(("mark_px", "oracle_px", "open_interest"))
    if not required.issubset(frame.columns):
        raise ValueError(f"Required qualification columns absent: {sorted(required - set(frame.columns))}")
    frame = annotate(frame, table, cutoff_ms)
    keys = economic_keys(table)
    payload = [c for c in VALUES if c in frame.columns]
    counts = frame.group_by(keys).agg(pl.len().alias("economic_key_rows"),
                                      pl.struct(payload).n_unique().alias("payload_versions"))
    frame = frame.join(counts, on=keys, how="left", nulls_equal=True)
    identity = pl.all_horizontal([pl.col(k).is_not_null() for k in keys])
    numeric = pl.lit(True)
    for field in ("funding", "premium", "mark_px", "oracle_px", "mid_px", "open_interest", "day_ntl_vlm"):
        if field in frame.columns:
            x = pl.col(field).cast(pl.Float64)
            valid = x.is_finite()
            if field in ("mark_px", "oracle_px", "mid_px"):
                valid = valid & (x > 0)
            elif field in ("open_interest", "day_ntl_vlm"):
                valid = valid & (x >= 0)
            required = field == "funding" or (
                field in ("mark_px", "oracle_px", "open_interest") and table != "hyperliquid_funding_settlement")
            numeric &= valid.fill_null(False) if required else (x.is_null() | valid).fill_null(False)
    active = pl.col("deleted_at").is_null()
    if "is_delisted" in frame.columns:
        active &= ~pl.col("is_delisted").fill_null(False)
    is_meta = table in ("hyperliquid_perpetual_meta", "native_instrument_metadata")
    time_valid = pl.col("record_time_ms").is_between(LOWER_MS, cutoff_ms).fill_null(False) if (
        table == "hyperliquid_perpetual_meta") else pl.col("event_time_valid")
    valid = identity & numeric & active & time_valid & (pl.col("payload_versions") == 1)
    frame = frame.with_columns(numeric.alias("numeric_valid"), valid.alias("retrospective_eligible"),
                               (valid & pl.col("receipt_time_valid") & ~pl.lit(is_meta)).alias("pit_eligible"))
    # Exact equal-value copies only; prefer the earliest valid recorded receipt. All originals remain in selected files.
    good = frame.filter("retrospective_eligible").with_columns(
        pl.when("receipt_time_valid").then(pl.col("receipt_ms")).otherwise(2**63 - 1).alias("_receipt_sort"))
    good = good.sort(["_receipt_sort", "_source_path", "_scan_row"]).unique(subset=keys, keep="first",
                                                                            maintain_order=True).drop("_receipt_sort")
    meta_category = ("metadata_capture_time_only" if table == "native_instrument_metadata"
                     else "metadata_record_time_only")
    good = good.with_columns(
        pl.when("pit_eligible").then(pl.lit("point_in_time_timestamp_qualified"))
        .otherwise(pl.lit(meta_category if is_meta else "retrospective_only"))
        .alias("qualification"))
    return frame, good, counts


def time_profile(values, expected_ms=None):
    times = values.drop_nulls().unique().sort()
    if not len(times):
        return {"unique_timestamps": 0, "first": None, "last": None}
    diffs = times.diff().drop_nulls()
    result = {"unique_timestamps": len(times), "first": utc(times[0]), "last": utc(times[-1]),
              "median_step_ms": diffs.median(), "p99_step_ms": diffs.quantile(.99), "maximum_gap_ms": diffs.max()}
    if expected_ms:
        slots = times // expected_ms
        missing = int(slots.max() - slots.min() + 1 - slots.n_unique())
        result.update(expected_grid_ms=expected_ms, missing_grid_slots=missing,
                      observed_grid_slots=slots.n_unique(), gaps_over_two_grid_steps=int((diffs > 2 * expected_ms).sum()))
    return result


def quality_profile(frame, good, counts, table):
    keys = economic_keys(table)
    raw_fields = [c for c in PROJECT if c in frame.columns]
    profiles = []
    for symbol in ASSETS:
        f = frame.filter(pl.col("symbol") == symbol)
        g = good.filter(pl.col("symbol") == symbol)
        c = counts.filter(pl.col("symbol") == symbol)
        finite_fields = {}
        for field in CONTEXT_VALUES:
            if field in f.columns:
                values = f[field].cast(pl.Float64)
                finite = values.filter(values.is_finite())
                finite_fields[field] = {"null": values.null_count(),
                                        "null_rate": values.null_count() / len(f) if len(f) else None,
                                        "nonfinite_nonnull": int((~values.is_finite()).fill_null(False).sum()),
                                        "min": finite.min(), "max": finite.max()}
        deleted = int(f["deleted_at"].is_not_null().sum())
        conflicts = c.filter(pl.col("payload_versions") > 1)
        row = {"symbol": symbol, "rows": len(f), "retrospective_distinct_rows": len(g),
               "point_in_time_distinct_rows": int(g["pit_eligible"].sum()),
               "observed_at_ms_nonnull": len(f) - f["observed_at_ms"].null_count(),
               "received_ts_ms_nonnull": len(f) - f["received_ts_ms"].null_count(),
               "valid_receipt_rows": int(f["receipt_time_valid"].sum()),
               "receipt_before_event": int((f["receipt_lag_ms"] < 0).fill_null(False).sum()),
               "receipt_clock_conflict_rows": int(f["receipt_clock_conflict"].sum()),
               "receipt_lag_ms_min": f["receipt_lag_ms"].min(), "receipt_lag_ms_max": f["receipt_lag_ms"].max(),
               "invalid_event_rows": int((~f["event_time_valid"]).sum()),
               "invalid_numeric_rows": int((~f["numeric_valid"]).sum()), "deleted_rows": deleted,
               "record_id_nonnull": len(f) - f["id"].null_count(),
               "record_id_distinct": f["id"].drop_nulls().n_unique(),
               "economic_keys": len(c), "duplicate_economic_rows": len(f) - len(c),
               "conflicting_keys": len(conflicts), "rows_on_conflicting_keys": int(conflicts["economic_key_rows"].sum()),
               "exact_projected_duplicate_excess": len(f) - f.select(raw_fields).unique().height,
               "raw_symbols": f["symbol_raw"].unique().sort().to_list(),
               "sources": f["source"].unique().sort().to_list(),
               "namespaces": f.select("network", "dex").unique().to_dicts(),
               "event_time": time_profile(f["event_ms"], 24 * HOUR if table == "native_instrument_metadata"
                                          else HOUR if "settlement" in table else 60_000),
               "record_time_proxy": time_profile(f["record_time_ms"]), "fields": finite_fields}
        issue_clock = "record_time_ms" if table == "hyperliquid_perpetual_meta" else "event_ms"
        row["issue_dates"] = {
            "invalid_numeric_rows": time_profile(f.filter(~pl.col("numeric_valid"))[issue_clock]),
            "rows_on_conflicting_keys": time_profile(f.filter(pl.col("payload_versions") > 1)[issue_clock]),
        }
        if {"mark_px", "oracle_px"}.issubset(f.columns):
            ratio = f.filter((pl.col("mark_px") > 0) & (pl.col("oracle_px") > 0)).select(
                (pl.col("mark_px") / pl.col("oracle_px")).alias("ratio"))["ratio"]
            ratio = ratio.filter(ratio.is_finite())
            row["mark_oracle_ratio"] = {"min": ratio.min(), "max": ratio.max(), "valid_pairs": len(ratio)}
        if "settlement" in table and len(f):
            nominal = ((f["event_ms"] + HOUR // 2) // HOUR) * HOUR
            row["settlement_nominal_hour_jitter_max_ms"] = (f["event_ms"] - nominal).abs().max()
            row["settlement_nominal_hour_duplicates"] = len(nominal) - nominal.n_unique()
        profiles.append(row)
    return {"table": table, "economic_key": keys, "key_is_database_time_proxy": table == "hyperliquid_perpetual_meta",
            "by_asset": profiles}


def hourly_features(frame, mode="retrospective", max_age_ms=HOUR):
    """Backward as-of only; explicit receipt time required in PIT mode. Never infer receipt."""
    if mode not in ("retrospective", "point_in_time") or max_age_ms <= 0:
        raise ValueError("Invalid hourly mode or age")
    selected = frame.filter(pl.col("source").is_in(["sync_funding", "metaAndAssetCtxs"]))
    if mode == "point_in_time":
        selected = selected.filter("pit_eligible")
    pieces = []
    for symbol in ASSETS:
        source = selected.filter(pl.col("symbol") == symbol)
        if not len(source):
            continue
        clock = "receipt_ms" if mode == "point_in_time" else "event_ms"
        source = source.sort([clock, "event_ms", "_source_path", "_scan_row"])
        if mode == "point_in_time":
            # A delayed older observation must not replace a fresher already-known snapshot.
            source = source.filter(pl.col("event_ms") >= pl.col("event_ms").cum_max())
        first = int(source[clock].min() // HOUR * HOUR)
        last = int((source[clock].max() + HOUR - 1) // HOUR * HOUR)
        query = pl.DataFrame({"decision_ms": range(first, last + 1, HOUR)})
        cols = ["event_ms", "receipt_ms", "_source_path", "_scan_row", *CONTEXT_VALUES]
        source = source.select([c for c in cols if c in source.columns]).with_columns(
            pl.col(clock).alias("asof_ms"))
        joined = query.join_asof(source, left_on="decision_ms", right_on="asof_ms", strategy="backward")
        joined = joined.with_columns((pl.col("decision_ms") - pl.col("event_ms")).alias("event_age_ms"),
                                     (pl.col("decision_ms") - pl.col("receipt_ms")).alias("receipt_age_ms"))
        available = pl.col("event_age_ms").is_between(0, max_age_ms).fill_null(False)
        if mode == "point_in_time":
            available &= pl.col("receipt_age_ms").is_between(0, max_age_ms).fill_null(False)
        joined = joined.with_columns(available.alias("context_available"),
                                     pl.col("event_ms").is_null().alias("missing_observation"),
                                     ((~available) & pl.col("event_ms").is_not_null()).alias("stale_observation"),
                                     pl.lit(symbol).alias("symbol"), pl.lit(mode).alias("availability_category"),
                                     pl.from_epoch("decision_ms", time_unit="ms").dt.replace_time_zone("UTC")
                                     .alias("decision_time"))
        for column in CONTEXT_VALUES:
            if column in joined.columns:
                joined = joined.with_columns(
                    pl.when("context_available").then(pl.col(column)).otherwise(None).alias(column))
        pieces.append(joined.rename({"funding": "funding_estimate_hourly"}))
    return pl.concat(pieces).sort("symbol", "decision_ms") if pieces else pl.DataFrame(schema={
        "symbol": pl.String, "decision_ms": pl.Int64, "context_available": pl.Boolean,
        "availability_category": pl.String})


def hourly_coverage(frame):
    if not len(frame):
        return {"rows": 0, "joint_complete_hours": 0, "longest_joint_complete_run_hours": 0, "by_asset": []}
    joint = frame.group_by("decision_ms").agg(
        pl.col("symbol").n_unique().alias("assets"), pl.col("context_available").all().alias("complete"))
    good = joint.filter((pl.col("assets") == 3) & pl.col("complete")).sort("decision_ms")["decision_ms"].to_list()
    runs, run = [], []
    for moment in good:
        if run and moment != run[-1] + HOUR:
            runs.append(run)
            run = []
        run.append(moment)
    if run:
        runs.append(run)
    longest = max(runs, key=len, default=[])
    return {"rows": len(frame), "joint_complete_hours": len(good),
            "longest_joint_complete_run_hours": len(longest),
            "longest_joint_first": utc(longest[0]) if longest else None,
            "longest_joint_last": utc(longest[-1]) if longest else None,
            "by_asset": frame.group_by("symbol").agg(
                pl.len().alias("hours"), pl.col("context_available").sum().alias("available_hours"),
                pl.col("stale_observation").sum().alias("stale_hours"),
                pl.col("missing_observation").sum().alias("missing_hours"))
            .sort("symbol").to_dicts()}


def native_identity_check(context, metadata):
    """Audit namespace joins and embedded universe names; never infer a legacy venue."""
    keys = ["network", "dex", "symbol"]
    identities = metadata.select(keys).unique().with_columns(pl.lit(True).alias("metadata_identity_present"))
    joined = context.join(identities, on=keys, how="left").with_columns(
        pl.col("instrument_json").str.json_path_match("$.name").alias("embedded_symbol"))
    return joined.group_by("symbol").agg(
        pl.len().alias("context_rows"),
        pl.col("metadata_identity_present").fill_null(False).sum().alias("metadata_identity_matched_rows"),
        (pl.col("embedded_symbol") == pl.col("symbol")).fill_null(False).sum().alias("embedded_name_matched_rows"),
    ).sort("symbol").to_dicts()


def findings(profiles):
    rows = []
    for profile in profiles:
        table = profile["table"]
        for asset in profile["by_asset"]:
            n = asset["rows"]
            if not n:
                code, severity, count = "asset_absent", "high", 0
                risk, fix = "Cannot join a complete asset panel or funding tape.", "Use a separately pinned source."
            elif asset["valid_receipt_rows"] == 0:
                code, severity, count = "no_certified_receipt_clock", "high", n
                risk = "Recorded event/snapshot timestamps alone do not certify historical availability."
                fix = "Keep retrospective; retain explicit receipt or documented capture-time provenance in future data."
            else:
                code = None
            if code:
                rows.append({"code": code, "table": table, "asset": asset["symbol"], "severity": severity,
                             "confidence": "high for stored fields; historical writer-version attribution unverified",
                             "affected_rows": count, "denominator_rows": n, "rate": count / n if n else None,
                             "affected_dates": asset["event_time"] if table != "hyperliquid_perpetual_meta"
                             else asset["record_time_proxy"], "downstream_risk": risk, "smallest_remediation": fix})
            clock = asset["event_time"]
            missing = clock.get("missing_grid_slots", 0)
            if missing and table != "native_instrument_metadata":
                denominator = missing + clock["observed_grid_slots"]
                rows.append({"code": "sampling_grid_gaps", "table": table, "asset": asset["symbol"],
                             "severity": "medium", "confidence": "high", "affected_grid_slots": missing,
                             "denominator_grid_slots": denominator, "rate": missing / denominator,
                             "affected_dates": {"first": clock["first"], "last": clock["last"]},
                             "downstream_risk": "Treating a date span as continuous can bridge unavailable observations.",
                             "smallest_remediation": "Retain missingness/ages; mask observations older than one hour."})
            for code, field, risk, fix in (
                ("conflicting_economic_keys", "rows_on_conflicting_keys", "Ambiguous value/version can bias joins.",
                 "Retain originals and quarantine whole conflicting keys; obtain version/receipt provenance."),
                ("invalid_values", "invalid_numeric_rows", "Invalid prices/OI/funding contaminate features.",
                 "Keep invalid rows in selected sources; exclude from qualified outputs."),
            ):
                if asset[field]:
                    rows.append({"code": code, "table": table, "asset": asset["symbol"], "severity": "high",
                                 "confidence": "high", "affected_rows": asset[field], "denominator_rows": n,
                                 "rate": asset[field] / n, "affected_dates": asset["issue_dates"][field],
                                 "downstream_risk": risk, "smallest_remediation": fix})
    return rows


def field_dictionary():
    return {
        "time_contract": {
            "ts_ms": "History sync_funding/native metaAndAssetCtxs: current writer takes local time AFTER API response. "
            "Not exchange economic time; historical writer version is not proven. Settlement: actual payment event time.",
            "event_ms": "Qualification alias of ts_ms; same source-dependent meaning, never an invented timestamp.",
            "observed_at_ms": "Explicit optional archive observation/capture clock; null stays unknown.",
            "received_ts_ms": "Explicit receipt clock when present; no creation/update fallback.",
            "receipt_ms": "Explicit observed_at_ms or received_ts_ms; disagreeing populated clocks fail qualification.",
            "created_at/updated_at": "Database record lifecycle timestamps; not certified market event/receipt times.",
            "record_time_ms": "created_at proxy for profiling perpetual_meta ONLY; not a causal feature clock.",
            "_DONE.written": "Archive compaction/publication metadata, not per-row market receipt.",
        },
        "fields": {
            "funding": "Decimal hourly-rate fraction. sync_funding/metaAndAssetCtxs is an estimate; "
            "fundingHistory is a realized settlement rate. Never sum estimate snapshots as settlements; "
            "no /8 or APR conversion.",
            "funding_estimate_hourly": "As-of sampled estimate in native fractional hourly units; not a realized label.",
            "premium": "Native fractional premium; optional, not funding P&L.",
            "mark_px/oracle_px/mid_px": "Native quoted prices per base unit; mark is not an executable trade price. "
            "Require finite positive values; no currency conversion performed.",
            "open_interest": "Native API openInterest quantity; retain raw units, no dollar-notional conversion.",
            "day_ntl_vlm": "Native rolling-day notional volume, not a new per-minute trade volume.",
            "max_leverage/sz_decimals/is_delisted": "Instrument constraints/status at recorded snapshot only.",
            "decision_ms": "UTC hourly decision boundary. As-of match may only use a source clock <= boundary.",
            "event_age_ms/receipt_age_ms": "Decision minus each recorded clock; absent receipt age stays null.",
            "context_available": "Required observation exists with age <= one hour. Stale values are masked to null.",
            "namespace_recorded": "False for legacy history/meta lacking network/dex; do not infer it from symbol.",
        },
        "key_contract": {table: economic_keys(table) for table in (*TABLES, "native_market_context",
                                                                   "native_instrument_metadata")},
        "conflicts": "Conflicting economic payloads are wholly quarantined; no first/last-value precedence. "
        "This is conservative retrospective QC; no claim to reconstruct unknown correction availability.",
        "identity_joins": "Uppercase/trim exact BTC/ETH/LINK only, preserving raw symbol. Native namespace identities "
        "are explicit; legacy network is unknown. Match tables for coverage diagnostics, not silent namespace splicing.",
    }


def run(exports, out, plan, native=None, writer_files=()):
    began = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_AS, (32 * 1024**3, 32 * 1024**3))
    cutoff = int(dt.datetime.fromisoformat(json.loads(plan.read_text())["created_utc"]).timestamp() * 1000)
    try:
        manifest = source_manifest(exports, plan, writer_files)
        write_json(out / "source_manifest.json", manifest)
        write_json(out / "field_dictionary.json", field_dictionary())
        frames = {}
        for table, source in manifest["sources"].items():
            path = out / f"selected_{table}.parquet"
            stage_selected([x["path"] for x in source["files"]], path)
            frames[table] = pl.scan_parquet(path).collect(engine="streaming")
            print(json.dumps({"table": table, "selected_rows": len(frames[table])}), flush=True)
        if native:
            frames.update(stage_native(out, native))
        profiles, hourly, qualified = [], {}, {}
        for table, frame in frames.items():
            annotated, good, counts = qualify(frame, table, cutoff)
            profiles.append(quality_profile(annotated, good, counts, table))
            write_parquet(out / f"qualified_retrospective_{table}.parquet", good)
            write_parquet(out / f"qualified_point_in_time_{table}.parquet", good.filter("pit_eligible"))
            write_parquet(out / f"quarantined_{table}.parquet", annotated.filter(~pl.col("retrospective_eligible")))
            qualified[table] = good
            if table in ("hyperliquid_funding_history", "native_market_context"):
                for mode in ("retrospective", "point_in_time"):
                    features = hourly_features(good, mode)
                    write_parquet(out / f"hourly_{mode}_{table}.parquet", features)
                    hourly[f"{table}:{mode}"] = hourly_coverage(features)
        # Join identity and temporal coverage only; never splice inferred legacy network into native mainnet.
        identity = [{"table": p["table"], "assets_present": [a["symbol"] for a in p["by_asset"] if a["rows"]],
                     "network_join_safe": all(a["namespaces"] == [{"network": "mainnet", "dex": ""}]
                                              for a in p["by_asset"] if a["rows"])} for p in profiles]
        result = {"status": "qualified_without_predictive_scoring", "profiles": profiles, "hourly_coverage": hourly,
                  "identity_joins": identity, "findings": findings(profiles),
                  "point_in_time_rows": sum(int(f["pit_eligible"].sum()) for f in qualified.values()),
                  "historical_exposure": "Previously inspected archives; no fresh alpha evidence or forward experiment.",
                  "writer_provenance": "Pinned CURRENT writer assigns sync_funding ts_ms after API response; matching "
                  "historical source version and per-row receipts are not established. Native context schema has one "
                  "capture-style ts_ms. A missing second clock does not prove the observation was unavailable.",
                  "limitations": ["No labels, model scores, returns, tuning, orders or forward validation.",
                                  "Retrospective hourly alignment is causal with respect to recorded snapshot time, "
                                  "but is not proof of historical availability without receipt/capture provenance.",
                                  "Metadata record-time proxy is not used in hourly features.",
                                  "Prices are mark/oracle snapshots, not complete executable OHLCV."]}
        if native:
            result["native_instrument_identity"] = native_identity_check(
                qualified["native_market_context"], qualified["native_instrument_metadata"])
        for source in manifest["sources"].values():
            if digest(source["checkpoint"]) != source["checkpoint_sha256"]:
                raise ValueError("Source checkpoint changed during qualification")
            for item in source["files"]:
                if digest(item["path"]) != item["sha256"]:
                    raise ValueError("Source mutated during qualification: " + item["path"])
        for path, expected in manifest["code"].items():
            if digest(path) != expected:
                raise ValueError("Source code changed during qualification: " + path)
        if native:
            previous = json.loads((out / "native_source_manifest.json").read_text())["files"]
            if native_manifest(native) != previous:
                raise ValueError("Native SSD packs/markers changed during qualification")
        result["runtime"] = {"wall_seconds": time.perf_counter() - began,
                             "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                             "address_space_limit_gib": 32, "polars_threads": pl.thread_pool_size()}
        write_json(out / "data_quality.json", result)
        artifacts = {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(out.iterdir())
                     if p.is_file()}
        write_json(out / "artifact_manifest.json", {"files": artifacts, "self_excluded": True})
        print(json.dumps({"status": result["status"], "point_in_time_rows": result["point_in_time_rows"],
                          "runtime": result["runtime"], "hourly_coverage": hourly}), flush=True)
    except Exception as error:
        write_json(out / "failure.json", {"type": type(error).__name__, "error": str(error),
                                          "elapsed_seconds": time.perf_counter() - began})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New, exclusive evidence directory")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="Local root for Oct 12–20 context and metadata packs")
    parser.add_argument("--writer-file", type=Path, action="append", default=[], help="Additional source to pin")
    args = parser.parse_args()
    run(args.exports, args.out, args.plan, args.native, args.writer_file)


if __name__ == "__main__":
    main()
