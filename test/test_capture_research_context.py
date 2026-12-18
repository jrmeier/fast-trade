"""Deterministic offline capture-v2 fault injection and persistence checks."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import signal

import pytest

spec = importlib.util.spec_from_file_location(
    "capture", Path(__file__).parents[1] / "scripts/capture_research_context.py")
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class FakeClock:
    def __init__(self):
        self.ns = 0

    def monotonic_ns(self):
        return self.ns

    def utc_ms(self):
        return 100_000 + self.ns // 1_000_000

    def sleep(self, seconds):
        self.ns += max(1, int(seconds * 1e9))


def book(stamp=100_000):
    return dict(coin="BTC", time=stamp, levels=[[{"px": "99", "sz": "1"}], [{"px": "101", "sz": "1"}]])


def body_result(raw, code=200):
    return dict(transport_status="complete", response_body_complete=True, http_status=code,
                content_encoding="identity", raw_response_body_base64=base64.b64encode(raw).decode(),
                raw_response_body_bytes=len(raw), raw_response_body_sha256=hashlib.sha256(raw).hexdigest())


def record(payload):
    return dict(status="received", request={"type": "l2Book", "coin": "BTC"},
                request_started_at_ms=100_000, response_received_at_ms=100_100,
                duration_ns=100_000_000, payload=payload)


def complete_request(clock):
    def request(body, deadline, state, **kwargs):
        assert clock.monotonic_ns() < deadline
        clock.ns += 1_000_000
        if body["type"] == "metaAndAssetCtxs":
            payload = [{"universe": [{"name": s} for s in capture.SYMBOLS]},
                       [{"markPx": "100", "oraclePx": "100", "openInterest": "1", "funding": "0"}
                        for _ in capture.SYMBOLS]]
        else:
            payload = book(clock.utc_ms())
            payload["coin"] = body["coin"]
        return dict(request=body, endpoint=capture.ENDPOINT, status="received", payload=payload,
                    request_started_at_ms=clock.utc_ms() - 1, response_received_at_ms=clock.utc_ms(),
                    request_finished_at_ms=clock.utc_ms(), duration_ns=1_000_000)
    return request


def assert_chain(out):
    manifest = json.loads((out / "manifest.json").read_text())
    previous = capture.chain_hash(manifest)
    paths = sorted((out / "samples").glob("*.json"))
    for i, path in enumerate(paths, 1):
        data = json.loads(path.read_text())
        assert data["sequence"] == i and data["previous_sha256"] == previous
        assert data["schema_version"] == 2
        previous = capture.chain_hash({k: v for k, v in data.items() if k != "sha256"})
        assert data["sha256"] == previous
    completion = json.loads((out / "completion.json").read_text())
    assert completion["samples"] == len(paths) and completion["final_sha256"] == previous
    assert not list((out / "samples").glob(".*.tmp-*"))
    return manifest, paths, completion


def test_public_requests_allowlist():
    capture.validate_body({"type": "metaAndAssetCtxs"})
    for symbol in capture.SYMBOLS:
        capture.validate_body({"type": "l2Book", "coin": symbol})
    for body in ({"type": "order"}, {"type": "userFills", "user": "x"},
                 {"type": "l2Book", "coin": "BTC", "user": "x"}, [],
                 {"type": "l2Book", "coin": "OTHER"}):
        with pytest.raises(ValueError):
            capture.validate_body(body)


def test_book_receipt_keeps_exchange_clock_separate():
    entry = record(book(100_050))
    assert capture.qualify([entry]) == []
    assert entry["exchange_to_local_receipt_ms"] == 50
    assert entry["response_received_at_ms"] == 100_100


@pytest.mark.parametrize("mutate,issue", [
    (lambda b: b.update(coin="ETH"), "schema_or_market_value_failure"),
    (lambda b: b.update(time=1), "book_clock_skew_or_staleness"),
    (lambda b: b.update(time=200_000), "book_clock_skew_or_staleness"),
    (lambda b: b["levels"][0][0].update(px="102"), "schema_or_market_value_failure"),
])
def test_wrong_crossed_stale_future_quarantined(mutate, issue):
    payload = book()
    mutate(payload)
    assert issue in capture.qualify([record(payload)])


def test_incomplete_context_alignment_quarantined():
    entry = record([{"universe": [{"name": "BTC"}]}, []])
    entry["request"] = {"type": "metaAndAssetCtxs"}
    assert "schema_or_market_value_failure" in capture.qualify([entry])


def test_backward_and_disagreeing_clocks_quarantined():
    entry = record(book())
    entry["response_received_at_ms"] = 90_000
    assert "wall_clock_reversed" in capture.qualify([entry])
    entry = record(book())
    entry["duration_ns"] = 4_000_000_000
    assert "wall_monotonic_clock_disagreement" in capture.qualify([entry])


def test_stalled_dribbling_body_obeys_total_deadline():
    clock, state, transports = FakeClock(), capture.StopState(), []

    class Dribble:
        def __init__(self, *args):
            self.closed = False
            transports.append(self)

        def poll(self):
            clock.ns += 10_000_000  # Continuous progress never resets the total deadline.
            return None

        def close(self):
            self.closed = True
            return {"transport_reaped": True}

    result = capture.request_snapshot({"type": "metaAndAssetCtxs"}, 100_000_000, state,
                                      clock=clock, transport_factory=Dribble)
    assert result["status"] == "deadline_exceeded" and clock.ns == 100_000_000
    assert result["response_received_at_ms"] is None and transports[0].closed


def test_expired_or_stopped_request_never_starts_transport():
    clock, state = FakeClock(), capture.StopState()

    def forbidden(*args):
        pytest.fail("Must not start HTTP after deadline/stop")

    expired = capture.request_snapshot(
        {"type": "metaAndAssetCtxs"}, 0, state, clock=clock, transport_factory=forbidden)
    assert expired["status"] == "deadline_exceeded"
    state.request(signal.SIGTERM)
    stopped = capture.request_snapshot(
        {"type": "metaAndAssetCtxs"}, 10**9, state, clock=clock, transport_factory=forbidden)
    assert stopped["status"] == "stopped"


def test_stop_cancels_active_transport_and_reaps():
    clock, state = FakeClock(), capture.StopState()

    class Transport:
        def __init__(self, *args):
            pass

        def poll(self):
            state.request(signal.SIGTERM)
            return None

        def close(self):
            return {"transport_reaped": True}

    result = capture.request_snapshot(
        {"type": "metaAndAssetCtxs"}, 10**9, state, clock=clock, transport_factory=Transport)
    assert result["status"] == "stopped" and result["transport_reaped"]
    assert clock.ns <= int(capture.POLL_SECONDS * 1e9)


@pytest.mark.parametrize("raw,code,status", [
    (b'{ "x" : 1 }\n', 200, "received"),
    (b'{broken', 200, "invalid_json"),
    (b'{"x":NaN}', 200, "invalid_json"),
    (b'{"x":1e999}', 200, "invalid_json"),
    (b'failure', 429, "http_error"),
])
def test_raw_bytes_retained_and_recoverable_even_parse_errors(raw, code, status):
    class Transport:
        def __init__(self, *args):
            pass

        def poll(self):
            return body_result(raw, code)

        def close(self):
            return {"transport_reaped": True}

    result = capture.request_snapshot(
        {"type": "metaAndAssetCtxs"}, 10**9, capture.StopState(), clock=FakeClock(), transport_factory=Transport)
    assert result["status"] == status and capture.retained_body(result) == raw
    if status != "received":
        assert "payload" not in result


def test_tampered_raw_hash_rejected():
    result = body_result(b'{}')
    result["raw_response_body_base64"] = base64.b64encode(b'[]').decode()
    with pytest.raises(ValueError, match="integrity"):
        capture.retained_body(result)


def test_atomic_save_never_replaces_existing_file(tmp_path):
    path = tmp_path / "sample.json"
    capture.save_exclusive(path, {"a": 1})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        capture.save_exclusive(path, {"b": 2})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".*.tmp-*"))


def test_atomic_write_failure_exposes_no_sample(tmp_path, monkeypatch):
    def failed(fd):
        raise OSError("synthetic fsync failure")

    monkeypatch.setattr(capture.os, "fsync", failed)
    with pytest.raises(OSError):
        capture.save_exclusive(tmp_path / "sample.json", {"a": 1})
    assert list(tmp_path.iterdir()) == []


def test_stop_during_persistence_commits_then_advances_exactly_once(tmp_path):
    clock, state = FakeClock(), capture.StopState()

    def commit(path, value):
        state.request(signal.SIGTERM)
        return capture.save_exclusive(path, value)

    out = tmp_path / "capture"
    result = capture.run_capture(out, 120, state=state, clock=clock,
                                 request_fn=complete_request(clock), commit_fn=commit)
    manifest, paths, completion = assert_chain(out)
    assert len(paths) == result["samples"] == 1 and completion["reason"] == "cooperative_stop"
    assert completion["stop_signal"] == signal.SIGTERM
    assert manifest["schema_version"] == 2 and manifest["hash_scheme"] == capture.HASH_SCHEME
    assert hashlib.sha256((out / "capture_source.py").read_bytes()).hexdigest() == manifest["source_sha256"]


def test_failed_commit_does_not_advance_count_or_head(tmp_path):
    clock = FakeClock()

    def failed(*args):
        raise OSError("synthetic disk full before atomic commit")

    out = tmp_path / "capture"
    with pytest.raises(OSError):
        capture.run_capture(out, 120, clock=clock, request_fn=complete_request(clock), commit_fn=failed)
    _, paths, completion = assert_chain(out)
    assert paths == [] and completion["samples"] == 0 and completion["reason"] == "fatal_OSError"


def test_directory_sync_failure_after_commit_keeps_count_and_hash_consistent(tmp_path, monkeypatch):
    clock, state = FakeClock(), capture.StopState()
    fsync = capture.os.fsync

    def commit(path, value):
        calls = []

        def fail_directory(fd):
            calls.append(fd)
            if len(calls) == 2:
                raise OSError("synthetic directory fsync failure after link")
            return fsync(fd)

        with monkeypatch.context() as patch:
            patch.setattr(capture.os, "fsync", fail_directory)
            note = capture.save_exclusive(path, value)
        state.request(signal.SIGTERM)
        return note

    out = tmp_path / "capture"
    capture.run_capture(out, 120, state=state, clock=clock, request_fn=complete_request(clock), commit_fn=commit)
    _, paths, completion = assert_chain(out)
    assert len(paths) == 1 and completion["samples"] == 1
    assert completion["commit_notes"] == [
        {"sequence": 1, "directory_fsync": False, "directory_fsync_error": "OSError"}]


def test_unreaped_transport_stops_following_requests(tmp_path):
    clock, calls = FakeClock(), []

    class Transport:
        def __init__(self, body, deadline):
            calls.append(body)

        def poll(self):
            return body_result(b'{}')

        def close(self):
            return {"transport_reaped": False}

    def request(body, deadline, state, **kwargs):
        return capture.request_snapshot(body, deadline, state, transport_factory=Transport, **kwargs)

    out = tmp_path / "capture"
    capture.run_capture(out, 120, clock=clock, request_fn=request)
    _, paths, completion = assert_chain(out)
    assert len(calls) == len(paths) == 1 and completion["reason"] == "cooperative_stop"
    sample = json.loads(paths[0].read_text())
    assert sample["records"][0]["status"] == "transport_cleanup_failed"
    assert "incomplete_cycle" in sample["quality_issues"]


def test_remaining_budget_prevents_later_cycle_requests(tmp_path):
    clock, calls = FakeClock(), []

    def request(body, deadline, state, **kwargs):
        calls.append((clock.monotonic_ns(), deadline))
        assert deadline <= 500_000_000
        clock.ns = deadline
        return dict(request=body, status="deadline_exceeded", response_received_at_ms=None,
                    request_finished_at_ms=clock.utc_ms())

    out = tmp_path / "capture"
    result = capture.run_capture(out, 1, clock=clock, request_fn=request)
    _, paths, _ = assert_chain(out)
    assert len(calls) == 1 and result["elapsed_monotonic_ns"] <= 10**9
    sample = json.loads(paths[0].read_text())
    assert not sample["cycle_complete"] and sample["all_fields_available_at_ms"] is None
    assert "incomplete_cycle" in sample["quality_issues"]


def test_two_cycle_chain_and_idle_deadline(tmp_path):
    clock = FakeClock()
    out = tmp_path / "capture"
    result = capture.run_capture(out, 90, max_cycles=2, clock=clock, request_fn=complete_request(clock))
    _, paths, completion = assert_chain(out)
    assert len(paths) == result["samples"] == completion["qualified_samples"] == 2
    assert completion["reason"] == "max_cycles_complete" and result["elapsed_monotonic_ns"] < 90 * 10**9


@pytest.mark.parametrize("duration,interval,cycles", [(0, 60, None), (86401, 60, None), (90, 1, None), (90, 60, 0)])
def test_invalid_budget_creates_no_output(tmp_path, duration, interval, cycles):
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        capture.run_capture(out, duration, interval, cycles)
    assert not out.exists()
