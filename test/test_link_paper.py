"""Deterministic paper-only ledger, chronology, durable-state and transport tests."""

import copy
import base64
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from email.utils import format_datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import time

import numpy as np
import polars as pl
import pytest
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "scripts/run_link_paper.py"
spec = importlib.util.spec_from_file_location("link_paper", SOURCE)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)
UTC = timezone.utc
RULES = {"base_increment": D(".001"), "quote_increment": D(".01"), "min_market_funds": D("1")}


def book(size="10000"):
    return {"bids": [[D("99"), D(size)]], "asks": [[D("100"), D(size)]]}


def decision(day="2021-05-15", origin="2021-05-01"):
    return {"signal_day": day, "sma100_target": 1,
            "sleeves": [{"origin": origin, "expert_id": 1, "target": 1} for _ in range(15)]}


def candles(n=500):
    t = np.arange(n)
    close = 100 * np.exp(.0001 * t + .03 * np.sin(t / 12))
    return pl.DataFrame({"date": [datetime(2020, 1, 1) + timedelta(days=int(i)) for i in t],
                         "open": close, "high": close * 1.01, "low": close * .99,
                         "close": close, "volume": 1000. + t % 50})


def test_physical_cash_reservation_rounding_and_independent_depth_cost():
    account = {"cash": "1000", "quantity": "0", "fees": "0"}
    depth = {"asks": [[D(100), D(2)], [D(101), D(1000)]], "bids": [[D(99), D(1000)]]}
    fills = []
    paper.rebalance(account, 1, RULES, depth, fills, "test")
    # Enumerate lot quantities independently; price ticks are adverse after per-level slippage.
    affordable = []
    for lots in range(10001):
        q = D(lots) / 1000
        notional = min(q, D(2)) * D("100.02") + max(0, q - 2) * D("101.03")
        if notional * D("1.006") <= 1000:
            affordable.append((q, notional))
    q, notional = affordable[-1]
    assert D(account["quantity"]) == q
    assert D(account["cash"]) == 1000 - notional * D("1.006") >= 0
    assert D(account["fees"]) == notional * D(".006")
    assert q % RULES["base_increment"] == 0
    paper.rebalance(account, 0, RULES, depth, fills, "exit")
    assert D(account["cash"]) == 1000 - notional * D("1.006") + q * D("98.98") * D(".994")
    assert account["quantity"] == "0.000"


def test_independent_sleeves_boundary_fees_and_no_duplicate_hold_trades():
    state = paper.initial_state()
    for accounts in state["policies"].values():
        assert sum(D(a["cash"]) for a in accounts) == 1000
    first, fills, marks = paper.apply_decision(state, decision(), RULES, book())
    assert state == paper.initial_state()
    assert len(fills["raw_15_sleeves"]) == 15
    assert D(marks["cash"]["midpoint_equity_usd"]) == 1000
    held, fills, _ = paper.apply_decision(first, decision("2021-05-16"), RULES, book())
    assert all(not rows for rows in fills.values())
    changed, fills, _ = paper.apply_decision(held, decision("2021-05-17", "2021-05-17"), RULES, book())
    assert len(fills["raw_15_sleeves"]) == 30
    assert all(fills["raw_15_sleeves"][i]["side"] == ("sell" if i % 2 == 0 else "buy") for i in range(30))
    assert all(D(a["quantity"]) < D(b["quantity"]) for a, b in
               zip(changed["policies"]["raw_15_sleeves"], first["policies"]["raw_15_sleeves"]))
    assert D(changed["policies"]["raw_15_sleeves"][0]["fees"]) > D(first["policies"]["raw_15_sleeves"][0]["fees"])


def test_monthly_exact_postcost_weight_and_shared_depth_failure():
    state, _, _ = paper.apply_decision(paper.initial_state(), decision(), RULES, book())
    a = state["policies"]["monthly50"][0]
    weight = D(a["quantity"]) * D("99.5") / (D(a["cash"]) + D(a["quantity"]) * D("99.5"))
    assert D(".4998") < weight <= D(".5")
    # Individual sleeve buys fit, but aggregate primary orders exhaust this quote.
    original = paper.initial_state()
    with pytest.raises(ValueError, match="depth"):
        paper.apply_decision(original, decision(), RULES, book("1"))
    assert original == paper.initial_state()
    with pytest.raises(ValueError, match="minimum"):
        paper.rebalance({"cash": "2", "quantity": "0", "fees": "0"}, 1,
                        dict(RULES, min_market_funds=D(10)), book(), [], "tiny")


@pytest.mark.parametrize("cash,quantity", [("1000", "0"), ("0", "10")])
def test_partial_weight_requires_only_requested_order_depth(cash, quantity):
    account = {"cash": cash, "quantity": quantity, "fees": "0"}
    depth = book("6")
    fills = []
    paper.rebalance(account, ".5", RULES, depth, fills, "monthly50")
    assert len(fills) == 1 and D(fills[0]["quantity"]) < 6
    assert fills[0]["side"] == ("buy" if quantity == "0" else "sell")
    after = D(account["cash"]) + D(account["quantity"]) * D("99.5")
    weight = D(account["quantity"]) * D("99.5") / after
    assert abs(weight - D(".5")) < D(".0002")
    assert D(account["cash"]) >= 0
    if quantity == "0":
        with pytest.raises(ValueError, match="depth for requested weight"):
            paper.rebalance({"cash": "1000", "quantity": "0", "fees": "0"}, 1, RULES, book("6"), [], "full")


def receipt(body, now, path="/time"):
    return {"path": path, "body": body, "request_utc": now.isoformat(),
            "response_utc": (now + timedelta(seconds=.1)).isoformat(), "request_monotonic_ns": 1000000000,
            "response_monotonic_ns": 1100000000, "http_date": format_datetime(now), "status": 200}


def metadata():
    return {"id": "LINK-USD", "base_currency": "LINK", "quote_currency": "USD", "status": "online",
            "base_increment": ".001", "quote_increment": ".01", "min_market_funds": "1"}


@pytest.mark.parametrize("kind", ["clock", "elapsed", "jump", "stale", "future", "crossed", "nan", "duplicate", "offline"])
def test_market_clock_metadata_and_book_guards(kind):
    now = datetime(2021, 5, 15, 12, tzinfo=UTC)
    m = receipt(metadata(), now)
    snapshot = receipt({"time": now.isoformat(), "bids": [["99", "1000"]], "asks": [["100", "1000"]]}, now)
    if kind == "clock":
        x = receipt({"epoch": now.timestamp() + 60}, now)
        with pytest.raises(ValueError, match="clock"):
            paper.clock_check(x, True)
        return
    if kind == "elapsed":
        snapshot["response_monotonic_ns"] += 11000000000
    elif kind == "jump":
        snapshot["response_utc"] = (now + timedelta(seconds=2)).isoformat()
    elif kind == "stale":
        snapshot["body"]["time"] = (now - timedelta(seconds=20)).isoformat()
    elif kind == "future":
        snapshot["body"]["time"] = (now + timedelta(seconds=20)).isoformat()
    elif kind == "crossed":
        snapshot["body"]["bids"][0][0] = "101"
    elif kind == "nan":
        snapshot["body"]["asks"][0][1] = "NaN"
    elif kind == "duplicate":
        snapshot["body"]["asks"] *= 2
    else:
        m["body"]["status"] = "offline"
    with pytest.raises(ValueError):
        paper.product_and_book(m, snapshot)


def test_matured_weekly_labels_prior_close_and_future_invariance(monkeypatch):
    frame = candles(1800)
    bank = paper.build_experts(frame)
    bundle = {"raw_columns": bank.context.columns[1:]}
    eligible = np.arange(len(frame)) >= 450  # Preserve an original-era eligibility boundary.
    seen = []

    def predict(method, x, y, query, seed):
        seen.append((x.copy(), y.copy(), query.copy()))
        assert method == "trees" and seed == 20261024
        scores = np.zeros((1, 50)); scores[0, 1] = .1
        return scores

    monkeypatch.setattr(paper, "fit_predict", predict)
    origin = bank.dates[1600].astype("datetime64[D]")
    a = paper.reconstruct(bank, bundle, origin, 60, eligible)
    starts = np.array(a["training_starts"])
    assert ((starts + 60) <= 1600).all() and (starts >= 1600 - 1095).all()
    assert (starts >= 450).all()
    assert ((bank.dates[starts].astype("datetime64[D]").astype(int) % 7) == 4).all()
    assert a["query_close"] == str(bank.dates[1599].astype("datetime64[D]"))
    assert np.datetime64(a["last_label_close"]) < origin
    changed = frame.with_columns([pl.when(pl.arange(0, pl.len()) >= 1600).then(pl.col(c) * 2)
                                 .otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close")])
    b = paper.reconstruct(paper.build_experts(changed), bundle, origin, 60, eligible)
    assert a == b
    for x, y in zip(seen[0], seen[1]): np.testing.assert_array_equal(x, y)
    assert a["probabilities"] is None and len(a["predicted_utilities"]) == 50
    cash = paper.reconstruct(bank, bundle, origin, 60, np.zeros(len(frame), bool))
    assert cash["expert_id"] == 0 and cash["fit_status"].startswith("cash_")


def test_active_origins_and_latest_close_targets(monkeypatch):
    frame = candles()
    bank = paper.build_experts(frame)
    bundle = {"raw_columns": bank.context.columns[1:], "eligible_origins": np.ones(len(frame), bool)}
    now = frame["date"][-1].replace(tzinfo=UTC) + timedelta(days=1, hours=12)
    settings = {"evaluation_start": "2020-01-01", "frozen_offsets": {h: list(range(5)) for h in (30, 60, 90)}}
    monkeypatch.setattr(paper, "reconstruct", lambda *args: {"origin": str(args[2]), "expert_id": 2})
    result = paper.make_decision(frame, bundle, settings, paper.initial_state(), now)
    assert len(result["sleeves"]) == 15
    assert all(r["target"] == bank.targets[2, -1] and r["reconstructed_vintage"] for r in result["sleeves"])
    for r in result["sleeves"]:
        assert 0 <= (np.datetime64(now.date()) - np.datetime64(r["origin"])).astype(int) < r["horizon"]
    assert result["transition"] == "bootstrap_transition_not_nominal_backtest"
    with pytest.raises(ValueError):
        paper.active_origin(np.datetime64("2019-01-01"), np.datetime64("2020-01-01"), 30)


@pytest.fixture
def operational(tmp_path, monkeypatch):
    paper.STOP.clear()
    frame = candles()
    archive = tmp_path / "archive.parquet"; frame.write_parquet(archive)
    bankpath = tmp_path / "bank.pickle"; bankpath.write_bytes(pickle.dumps({"synthetic": True}))
    old = tmp_path / "old"; old.mkdir(); (old / "experiment.yml").write_text("{}")
    out = tmp_path / "output"; out.mkdir()
    protocol = {"pins": {str(SOURCE): paper.sha(SOURCE)},
                "versions": {"polars": pl.__version__, "numpy": np.__version__, "sklearn": paper.sklearn.__version__}}
    paper.atomic(out / "protocol.yml", protocol, yaml_format=True)
    paper.atomic(out / "protocol_receipt.json", {"protocol_sha256": paper.sha(out / "protocol.yml")})
    clock = [frame["date"][-1].replace(tzinfo=UTC) + timedelta(days=1, hours=12)]
    monkeypatch.setattr(paper, "utc", lambda: clock[0])
    monkeypatch.setattr(paper, "ARCHIVE", archive); monkeypatch.setattr(paper, "BANK", bankpath)
    monkeypatch.setattr(paper, "OLD", old)

    def make(*args):
        r = decision(clock[0].date().isoformat())
        r["decision_utc"] = clock[0].isoformat()
        return r

    monkeypatch.setattr(paper, "make_decision", make)

    class API:
        fail = False
        calls = []

        def __init__(self, directory): self.directory = directory

        def get(self, path, params=None):
            assert (out / "decisions" / f"{clock[0].date()}.json").exists()
            self.calls.append(path)
            if self.fail: raise ValueError("synthetic failed quote")
            clock[0] += timedelta(seconds=.2)
            now = clock[0]
            body = ({"epoch": now.timestamp() + .05} if path == "/time" else metadata() if path.endswith("USD")
                    else {"time": now.isoformat(), "bids": [["99", "10000"]], "asks": [["100", "10000"]]})
            r = receipt(body, now, path)
            clock[0] += timedelta(seconds=.1)
            return r

    yield out, API, clock
    paper.STOP.clear()


def test_once_receipt_before_quote_idempotency_and_failed_quote_preserves_capital(operational, monkeypatch):
    out, api, clock = operational
    api.fail = True
    result = paper.once(out, api)
    assert result["status"] == "failed_closed" and result["capital_unchanged"]
    assert not list((out / "commits").glob("*.json"))
    saved = next((out / "decisions").glob("*.json")).read_bytes()
    monkeypatch.setattr(paper, "make_decision", lambda *args: pytest.fail("Must reuse saved decision"))
    api.fail = False
    assert paper.once(out, api)["status"] == "paper_committed"
    commit = (out / "commits/00000001.json").read_bytes()
    calls = len(api.calls)
    assert paper.once(out, api)["status"] == "already_committed"
    assert len(api.calls) == calls
    assert next((out / "decisions").glob("*.json")).read_bytes() == saved
    assert (out / "commits/00000001.json").read_bytes() == commit
    clock[0] += timedelta(days=2)
    assert "Missed signal days" in paper.once(out, api)["error"]
    assert (out / "commits/00000001.json").read_bytes() == commit


@pytest.mark.parametrize("stage", ["before_publish", "directory_sync", "temp_unlink"])
def test_atomic_publish_outcomes(stage, tmp_path, monkeypatch):
    path = tmp_path / "commit.json"
    sync, unlink = paper.os.fsync, paper.os.unlink
    calls = [0]

    def fsync(fd):
        calls[0] += 1
        if (stage == "before_publish" and calls[0] == 1) or (stage == "directory_sync" and calls[0] == 2):
            raise OSError("injected sync failure")
        sync(fd)

    def remove(p):
        if stage == "temp_unlink": raise OSError("injected cleanup failure")
        unlink(p)

    monkeypatch.setattr(paper.os, "fsync", fsync); monkeypatch.setattr(paper.os, "unlink", remove)
    with pytest.raises(paper.PublishedWarning if stage != "before_publish" else OSError):
        paper.atomic(path, {"state": 1})
    assert path.exists() == (stage != "before_publish")


def test_published_commit_warning_is_not_false_unchanged_and_resume_is_idempotent(operational, monkeypatch):
    out, api, _ = operational
    original = paper.atomic

    def warning(path, value, **kwargs):
        original(path, value, **kwargs)
        if Path(path).parent.name == "commits":
            raise paper.PublishedWarning("injected directory durability warning")

    monkeypatch.setattr(paper, "atomic", warning)
    result = paper.once(out, api)
    assert result["status"] == "committed_durability_warning" and not result["capital_unchanged"]
    assert paper.once(out, api)["status"] == "already_committed"
    state, _, seq = paper.load_state(out, paper.sha(out / "protocol.yml"))
    assert seq == 1 and state["last_day"] is not None
    commit = out / "commits/00000001.json"
    altered = json.loads(commit.read_text()); altered["state"]["last_day"] = "1900-01-01"
    commit.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="checksum"):
        paper.load_state(out, paper.sha(out / "protocol.yml"))


def test_transport_has_real_parent_deadline_and_path_allowlist(tmp_path, monkeypatch):
    paper.STOP.clear()
    api = paper.PublicMarket(tmp_path)
    with pytest.raises(ValueError, match="four fixed"):
        api.get("/orders")
    monkeypatch.setattr(paper, "PUBLIC_CHILD", "import time;time.sleep(60)")
    monkeypatch.setattr(api, "deadline_seconds", .1)
    started = time.monotonic()
    with pytest.raises(TimeoutError): api.get("/time")
    assert time.monotonic() - started < 2
    assert "deadline" in json.loads(next(tmp_path.glob("*.json")).read_text())["error"]


@pytest.mark.parametrize("tamper", [False, True])
def test_raw_http_bytes_are_retained_and_hash_is_reproducible(tmp_path, monkeypatch, tamper):
    paper.STOP.clear()
    raw = b'{ "observed_price": 100.00, "items": [1, 2] }\n'
    body = {"status": 200, "body": json.loads(raw), "response_raw_base64": base64.b64encode(raw).decode(),
            "response_sha256": hashlib.sha256(raw).hexdigest() if not tamper else "incorrect"}
    monkeypatch.setattr(paper, "PUBLIC_CHILD", "import json;print(" + repr(json.dumps(body)) + ")")
    api = paper.PublicMarket(tmp_path)
    if tamper:
        with pytest.raises(ValueError, match="hash/body mismatch"):
            api.get("/time")
    else:
        result = api.get("/time")
        saved = json.loads(next(tmp_path.glob("*.json")).read_text())
        assert base64.b64decode(saved["response_raw_base64"]) == raw
        assert hashlib.sha256(base64.b64decode(result["response_raw_base64"])).hexdigest() == result["response_sha256"]


def test_completed_candles_no_future_gap_or_duplicate_acceptance():
    frame = candles()
    now = frame["date"][-1].replace(tzinfo=UTC) + timedelta(days=1, hours=12)

    class Never:
        def get(self, *args): pytest.fail("No refresh needed")

    assert paper.refresh(frame, now, Never()).equals(frame)
    for bad in [pl.concat([frame, frame.tail(1)]), frame.filter(pl.col("date") != frame["date"][100])]:
        with pytest.raises(ValueError, match="dense"):
            paper.refresh(bad, now, Never())
    with pytest.raises(ValueError, match="future"):
        paper.refresh(frame, now - timedelta(days=1), Never())


def test_refresh_adds_only_completed_bars_and_keeps_gap_failure(monkeypatch):
    frame = candles()
    missing = frame.tail(1).row(0, named=True)
    now = missing["date"].replace(tzinfo=UTC) + timedelta(days=1, hours=12)

    class API:
        rows = [[missing["date"].replace(tzinfo=UTC).timestamp(), missing["low"], missing["high"],
                 missing["open"], missing["close"], missing["volume"]],
                [now.replace(hour=0).timestamp(), 1., 2., 1., 1., 10.]]

        def get(self, path, params):
            assert path.endswith("/candles") and params["granularity"] == 86400
            return receipt(self.rows, now)

    assert paper.refresh(frame.head(-1), now, API()).equals(frame)
    API.rows = []
    with pytest.raises(ValueError, match="unavailable/stale"):
        paper.refresh(frame.head(-1), now, API())


def test_public_clock_conflict_never_commits(operational):
    out, api, _ = operational
    original = api.get

    def wrong(self, path, params=None):
        result = original(self, path, params)
        if path == "/time": result["body"]["epoch"] += 100
        return result

    api.get = wrong
    result = paper.once(out, api)
    assert result["status"] == "failed_closed" and result["capital_unchanged"]
    assert not list((out / "commits").glob("*.json"))


def test_pending_decision_tampering_cannot_change_capital(operational):
    out, api, _ = operational
    api.fail = True
    assert paper.once(out, api)["status"] == "failed_closed"
    pending = next((out / "decisions").glob("*.json"))
    changed = json.loads(pending.read_text()); changed["sma100_target"] = 0
    pending.write_text(json.dumps(changed))
    api.fail = False
    assert "checksum changed" in paper.once(out, api)["error"]
    assert not list((out / "commits").glob("*.json"))


def test_poll_five_failure_stop_completion_and_modest_polling(tmp_path, monkeypatch):
    paper.STOP.clear()
    waits, calls = [], []
    monkeypatch.setattr(paper, "once", lambda out: calls.append(1) or {"status": "failed_closed", "error": "clock"})
    monkeypatch.setattr(paper.STOP, "wait", lambda seconds: waits.append(seconds))
    completion = paper.poll(tmp_path, 86400)
    assert completion["reason"] == "five_consecutive_failures"
    assert completion["attempts"] == 5 and completion["last_committed_sequence"] == 0
    assert waits == [30] * 4 and len(calls) == 5
    assert len(list((tmp_path / "completions").glob("*.json"))) == 1
