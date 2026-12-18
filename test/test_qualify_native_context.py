"""Deterministic timestamp, conflict and causal-as-of qualification fixtures."""

import datetime as dt
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/qualify_native_context.py"
SPEC = importlib.util.spec_from_file_location("native_context", PATH)
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)
BASE = 1_787_529_600_000  # 2026-08-24 00:00 UTC, exact hourly boundary.
CUTOFF = BASE + 100 * q.HOUR


def rows(times, *, observed=None, symbols=None, values=None, source="sync_funding"):
    n = len(times)
    return pl.DataFrame({
        "id": [f"id-{i}" for i in range(n)], "symbol": symbols or ["BTC"] * n,
        "ts_ms": times, "observed_at_ms": pl.Series(observed or [None] * n, dtype=pl.Int64),
        "source": [source] * n, "funding": [.0000125] * n, "premium": [0.] * n,
        "mark_px": values or [100.] * n, "oracle_px": [100.] * n, "mid_px": [100.] * n,
        "open_interest": [10.] * n, "day_ntl_vlm": [1000.] * n,
        "created_at": [dt.datetime.fromtimestamp((BASE + 1) / 1000, dt.timezone.utc)] * n,
        "_source_path": ["fixture.parquet"] * n, "_scan_row": list(range(n)),
    })


def test_streaming_projection_filters_exact_symbols_and_excludes_private_fields(tmp_path):
    raw = rows([BASE] * 4, symbols=[" BTC ", "ETH", "BTCUSDT", "xyz:BTC"])
    raw = raw.drop("_source_path", "_scan_row").with_columns(pl.lit("private").alias("created_by"))
    source, dest = tmp_path / "raw.parquet", tmp_path / "selected.parquet"
    raw.write_parquet(source)
    q.stage_selected([source], dest)
    result = pl.read_parquet(dest)
    assert result["symbol"].to_list() == [" BTC ", "ETH"]
    assert "created_by" not in result.columns
    assert result["_scan_row"].to_list() == [0, 1]
    assert result["_source_path"].to_list() == [str(source)] * 2
    with pytest.raises(FileExistsError):
        q.stage_selected([source], dest)


def test_no_receipt_is_inferred_from_event_or_database_timestamps():
    annotated, good, _ = q.qualify(rows([BASE]), "hyperliquid_funding_history", CUTOFF)
    assert good.height == 1 and good["qualification"][0] == "retrospective_only"
    assert good["receipt_ms"][0] is None and not good["pit_eligible"][0]
    assert not annotated["namespace_recorded"][0]
    assert q.hourly_features(good, "point_in_time").is_empty()
    proxy = rows([BASE]).drop("ts_ms")
    _, metadata, _ = q.qualify(proxy, "hyperliquid_perpetual_meta", CUTOFF)
    assert metadata.height == 1 and metadata["event_ms"][0] is None
    assert metadata["qualification"][0] == "metadata_record_time_only"
    assert not metadata["pit_eligible"][0]


def test_receipt_relation_requires_valid_units_no_future_and_no_disagreeing_clocks():
    frame = rows([BASE] * 5, observed=[BASE, BASE - 1, CUTOFF + 1, None, BASE + 10])
    frame = frame.with_columns(pl.Series("received_ts_ms", [BASE, None, None, BASE + 2, BASE + 11]))
    annotated = q.annotate(frame, "hyperliquid_funding_history", CUTOFF)
    assert annotated["receipt_time_valid"].to_list() == [True, False, False, True, False]
    assert annotated["receipt_clock_conflict"].to_list() == [False, False, False, False, True]
    bad_units = q.annotate(rows([BASE // 1000], observed=[BASE]), "hyperliquid_funding_history", CUTOFF)
    assert not bad_units["event_time_valid"][0] and not bad_units["receipt_time_valid"][0]


def test_equal_copies_collapse_but_conflicting_economic_keys_are_quarantined():
    frame = rows([BASE, BASE, BASE + 1, BASE + 1], observed=[BASE + 5, BASE + 3, None, None],
                 values=[100., 100., 100., 101.])
    annotated, good, counts = q.qualify(frame, "hyperliquid_funding_history", CUTOFF)
    assert good.height == 1 and good["receipt_ms"][0] == BASE + 3
    assert good["pit_eligible"][0] and annotated.height == 4
    assert counts["payload_versions"].sort().to_list() == [1, 2]
    profile = q.quality_profile(annotated, good, counts, "hyperliquid_funding_history")["by_asset"][0]
    assert profile["duplicate_economic_rows"] == 2
    assert profile["conflicting_keys"] == 1 and profile["rows_on_conflicting_keys"] == 2


def test_settlement_decimals_preserved_and_network_source_identity_never_spliced():
    frame = rows([BASE] * 3, source="fundingHistory").select(
        "id", "symbol", "ts_ms", "observed_at_ms", "source", "_source_path", "_scan_row")
    frame = frame.with_columns(
        pl.Series("funding", [Decimal("0.000012500000000001")] * 3, dtype=pl.Decimal(38, 18)),
        pl.Series("premium", [Decimal("0")] * 3, dtype=pl.Decimal(38, 18)),
        pl.Series("network", ["mainnet", "testnet", "mainnet"]), pl.Series("dex", ["", "", "xyz"]))
    _, good, counts = q.qualify(frame, "hyperliquid_funding_settlement", CUTOFF)
    assert len(good) == len(counts) == 3
    assert good["funding"].dtype == pl.Decimal(38, 18)
    assert good["funding"][0] == Decimal("0.000012500000000001")
    assert good["pit_eligible"].sum() == 0


def test_hourly_backward_only_stale_values_masked_and_future_suffix_irrelevant():
    frame = rows([BASE + 1, BASE + 4 * q.HOUR], values=[100., 150.])
    _, good, _ = q.qualify(frame, "hyperliquid_funding_history", CUTOFF)
    hourly = q.hourly_features(good)
    assert hourly["decision_ms"].to_list() == [BASE + h * q.HOUR for h in range(5)]
    assert hourly["mark_px"].to_list() == [None, 100., None, None, 150.]
    assert hourly["stale_observation"].to_list() == [False, False, True, True, False]
    assert hourly["receipt_age_ms"].null_count() == len(hourly)
    altered = frame.with_columns(
        pl.when(pl.col("ts_ms") > BASE + 3 * q.HOUR).then(999.).otherwise(pl.col("mark_px")).alias("mark_px"))
    _, future, _ = q.qualify(altered, "hyperliquid_funding_history", CUTOFF)
    assert q.hourly_features(future).head(4).equals(hourly.head(4))


def test_pit_hourly_waits_for_receipt_and_old_backfill_does_not_replace_fresh_snapshot():
    frame = rows([BASE, BASE + q.HOUR, BASE + 2 * q.HOUR],
                 observed=[BASE + 3 * q.HOUR, BASE + q.HOUR + 1, BASE + 2 * q.HOUR + 1],
                 values=[90., 100., 110.])
    _, good, _ = q.qualify(frame, "hyperliquid_funding_history", CUTOFF)
    hourly = q.hourly_features(good, "point_in_time")
    at_two = hourly.filter(pl.col("decision_ms") == BASE + 2 * q.HOUR)
    at_three = hourly.filter(pl.col("decision_ms") == BASE + 3 * q.HOUR)
    assert at_two["mark_px"][0] == 100. and at_three["mark_px"][0] == 110.
    assert (hourly.filter("context_available")["receipt_age_ms"] >= 0).all()
    with pytest.raises(ValueError):
        q.hourly_features(good, "bad")


def test_bad_prices_oi_nan_deleted_and_conflict_findings_are_explicit():
    frame = rows([BASE + i for i in range(4)], values=[0., float("nan"), 100., 100.])
    frame = frame.with_columns(pl.Series("open_interest", [10., 10., -1., 10.]),
                               pl.Series("deleted_at", [None] * 3 + [dt.datetime(2026, 8, 25, tzinfo=dt.timezone.utc)],
                                         dtype=pl.Datetime("us", "UTC")))
    annotated, good, counts = q.qualify(frame, "hyperliquid_funding_history", CUTOFF)
    assert good.is_empty()
    profile = q.quality_profile(annotated, good, counts, "hyperliquid_funding_history")
    assert profile["by_asset"][0]["invalid_numeric_rows"] == 3
    assert profile["by_asset"][0]["deleted_rows"] == 1
    findings = q.findings([profile])
    assert any(f["code"] == "invalid_values" and f["rate"] == .75 for f in findings)
    assert {f["asset"] for f in findings if f["code"] == "asset_absent"} == {"ETH", "LINK"}


def test_joint_coverage_counts_contiguous_hours_not_total_rows():
    frame = pl.DataFrame({"symbol": [s for s in q.ASSETS for _ in range(5)],
                          "decision_ms": [BASE + i * q.HOUR for _ in q.ASSETS for i in range(5)],
                          "context_available": [True, True, False, True, True] * 3,
                          "stale_observation": [False, False, True, False, False] * 3,
                          "missing_observation": [False] * 15})
    coverage = q.hourly_coverage(frame)
    assert coverage["joint_complete_hours"] == 4 and coverage["longest_joint_complete_run_hours"] == 2


def test_native_metadata_cadence_is_daily_not_minutely():
    frame = rows([BASE, BASE + 24 * q.HOUR], source="metaAndAssetCtxs").select(
        "symbol", "ts_ms", "source", "_source_path", "_scan_row").with_columns(
            pl.lit("mainnet").alias("network"), pl.lit("").alias("dex"),
            pl.lit('{"name":"BTC"}').alias("instrument_json"))
    annotated, good, counts = q.qualify(frame, "native_instrument_metadata", CUTOFF)
    profile = q.quality_profile(annotated, good, counts, "native_instrument_metadata")
    clock = profile["by_asset"][0]["event_time"]
    assert clock["expected_grid_ms"] == 24 * q.HOUR and clock["missing_grid_slots"] == 0


def test_immutable_json_rejects_nonfinite_and_does_not_overwrite(tmp_path):
    path = tmp_path / "record.json"
    q.write_json(path, {"rows": 3})
    assert json.loads(path.read_text()) == {"rows": 3}
    with pytest.raises(FileExistsError):
        q.write_json(path, {})
    with pytest.raises(ValueError):
        q.write_json(tmp_path / "bad.json", {"value": float("nan")})


def test_absent_required_columns_fail_closed_and_native_identity_is_exact():
    with pytest.raises(ValueError, match="Required qualification columns absent"):
        q.qualify(rows([BASE]).drop("mark_px"), "hyperliquid_funding_history", CUTOFF)
    context = pl.DataFrame({"network": ["mainnet", "mainnet", "testnet"], "dex": [""] * 3,
                            "symbol": ["BTC"] * 3,
                            "instrument_json": ['{"name":"BTC"}', '{"name":"ETH"}', '{"name":"BTC"}']})
    metadata = context.head(1)
    assert q.native_identity_check(context, metadata) == [
        {"symbol": "BTC", "context_rows": 3, "metadata_identity_matched_rows": 2, "embedded_name_matched_rows": 2}]


def test_end_to_end_small_sources_pin_inputs_and_preserve_empty_pit_category(tmp_path, monkeypatch):
    exports, output = tmp_path / "exports", tmp_path / "qualified"
    plan = tmp_path / "plan.json"
    q.write_json(plan, {"created_utc": q.utc(CUTOFF)})
    limits = []
    monkeypatch.setattr(q.resource, "setrlimit", lambda *args: limits.append(args))
    for table in q.TABLES:
        name = table.replace("_", "-")
        folder = exports / f"export_id=local-20261017-{name}" / f"table={table}" / "_fragments"
        folder.mkdir(parents=True)
        raw = rows([BASE]).drop("_source_path", "_scan_row")
        if table == "hyperliquid_perpetual_meta":
            raw = raw.drop("ts_ms")
        elif table == "hyperliquid_funding_settlement":
            raw = raw.with_columns(pl.lit("mainnet").alias("network"), pl.lit("").alias("dex"),
                                   pl.lit("fundingHistory").alias("source"))
        raw.write_parquet(folder / "000.parquet")
        checkpoint = exports / f"local-20261017-{name}" / "checkpoint.json"
        checkpoint.parent.mkdir()
        q.write_json(checkpoint, {"datasets": {table: {"rows": 1}}})
    q.run(exports, output, plan)
    assert limits == [(q.resource.RLIMIT_AS, (32 * 1024**3, 32 * 1024**3))]
    quality = json.loads((output / "data_quality.json").read_text())
    assert quality["point_in_time_rows"] == 0
    assert all(len(p["by_asset"]) == 3 for p in quality["profiles"])
    manifest = json.loads((output / "source_manifest.json").read_text())
    for source in manifest["sources"].values():
        assert source["rows"] == 1
        assert q.digest(source["files"][0]["path"]) == source["files"][0]["sha256"]
    artifacts = json.loads((output / "artifact_manifest.json").read_text())["files"]
    assert all(q.digest(output / name) == info["sha256"] for name, info in artifacts.items())
    with pytest.raises(FileExistsError):
        q.run(exports, output, plan)


def test_native_projection_reads_only_verified_local_packs(tmp_path):
    root = tmp_path / "archives"
    out = tmp_path / "output"
    out.mkdir()
    frames = {
        "market_context": pl.DataFrame({"symbol": ["BTC", "OTHER"], "mark_px": [10., 20.], "unused": [1, 2]}),
        "instrument_metadata": pl.DataFrame({"metadata_json": [json.dumps({
            "universe": [{"name": "ETH", "szDecimals": 2}, {"name": "OTHER"}]})]}),
    }
    for table, frame in frames.items():
        for day in range(12, 21):
            folder = root / table / "symbol=ALL" / f"date=2026-10-{day}"
            folder.mkdir(parents=True)
            file = folder / "part.parquet"
            frame.write_parquet(file)
            q.write_json(folder / "_DONE.json", dict(rows=len(frame), sha256=q.digest(file),
                                                     out_bytes=file.stat().st_size))
    staged = q.stage_native(out, root)
    context = staged["native_market_context"]
    assert context["symbol"].to_list() == ["BTC"] * 9
    assert "unused" not in context.columns
    assert staged["native_instrument_metadata"]["symbol"].to_list() == ["ETH"] * 9
    manifest = json.loads((out / "native_source_manifest.json").read_text())
    assert q.native_manifest(root) == manifest["files"]
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        q.native_projection(manifest["files"][-1])
    frames["market_context"].write_parquet(file)
    with pytest.raises(ValueError, match="integrity mismatch"):
        q.native_manifest(root)
