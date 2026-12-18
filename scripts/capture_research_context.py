"""Bounded, public-only Hyperliquid observations with local availability receipts.

Only /info metaAndAssetCtxs and l2Book are allowed. No account or order API.
This records observations, not trading signals, simulated fills or outcomes.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import requests

ENDPOINT = "https://api.hyperliquid.xyz/info"
SYMBOLS = ("BTC", "ETH", "LINK")
SCHEMA_VERSION = 2
HASH_SCHEME = "capture-v2-domain-sha256-canonical-json"
HASH_DOMAIN = b"fast-trade-capture-v2\0"
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_TRANSPORT_BYTES = 2 * MAX_BODY_BYTES + 16384
REQUEST_SECONDS = 15.
POLL_SECONDS = .02
CLEANUP_SECONDS = .25
FINALIZE_RESERVE_SECONDS = .5


class Clock:
    monotonic_ns = staticmethod(time.monotonic_ns)
    sleep = staticmethod(time.sleep)

    @staticmethod
    def utc_ms():
        return time.time_ns() // 1_000_000


class StopState:
    def __init__(self):
        self.requested = False
        self.signum = None

    def request(self, signum=None, frame=None):
        # Cooperative only: never raise through a filesystem commit.
        self.signum = signum
        self.requested = True


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def utc_ms():
    return time.time_ns() // 1_000_000


def chain_hash(value):
    return hashlib.sha256(HASH_DOMAIN + encoded(value)).hexdigest()


def validate_body(body):
    if not isinstance(body, dict):
        raise ValueError("A fixed public request object is required")
    if body == {"type": "metaAndAssetCtxs"}:
        return
    if body.get("type") == "l2Book" and set(body) == {"type", "coin"} and body["coin"] in SYMBOLS:
        return
    raise ValueError("Only fixed public context/book requests are permitted")


def http_read(body, deadline_ns):
    """Worker-only HTTP. Parent enforces the total deadline, including stalled reads."""
    validate_body(body)
    if time.monotonic_ns() >= deadline_ns:
        return {"transport_status": "deadline_exceeded"}
    result = {"transport_status": "request_failed", "response_body_complete": False}
    raw = bytearray()
    try:
        with requests.Session() as session:
            session.trust_env = False  # No proxy/.netrc/environment auth.
            session.headers.update({"User-Agent": "fast-trade-research-observer/2.0", "Accept-Encoding": "identity"})
            remaining = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining <= 0:
                return {"transport_status": "deadline_exceeded"}
            result["http_request_started_at_ms"] = utc_ms()
            with session.post(ENDPOINT, json=body, timeout=min(5., remaining),
                              allow_redirects=False, stream=True) as response:
                result.update(http_status=response.status_code, server_date=response.headers.get("Date"),
                              cache_age=response.headers.get("Age"),
                              content_encoding=response.headers.get("Content-Encoding", "identity"))
                while True:
                    if time.monotonic_ns() >= deadline_ns:
                        result["transport_status"] = "deadline_exceeded"
                        break
                    block = response.raw.read(65536, decode_content=False)
                    if not block:
                        result.update(transport_status="complete", response_body_complete=True,
                                      http_response_received_at_ms=utc_ms())
                        break
                    raw.extend(block)
                    if len(raw) > MAX_BODY_BYTES:
                        del raw[MAX_BODY_BYTES:]
                        result["transport_status"] = "body_too_large"
                        break
    except Exception as error:
        result["error_type"] = type(error).__name__
    if raw or result.get("response_body_complete"):
        body_bytes = bytes(raw)
        result.update(raw_response_body_base64=base64.b64encode(body_bytes).decode(),
                      raw_response_body_bytes=len(body_bytes),
                      raw_response_body_sha256=hashlib.sha256(body_bytes).hexdigest())
    return result


class RequestProcess:
    """Nonblocking bounded pipe; a slow DNS/socket/body cannot hold the controller."""
    def __init__(self, body, deadline_ns):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--http-worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, env=env)
        self.buffer, self.eof = bytearray(), False
        try:
            self.process.stdin.write(encoded({"body": body, "deadline_ns": deadline_ns}) + b"\n")
            self.process.stdin.close()
            os.set_blocking(self.process.stdout.fileno(), False)
        except Exception:
            self.close()
            raise

    def poll(self):
        for _ in range(16):
            try:
                block = os.read(self.process.stdout.fileno(), 65536)
            except BlockingIOError:
                break
            if not block:
                self.eof = True
                break
            self.buffer.extend(block)
            if len(self.buffer) > MAX_TRANSPORT_BYTES:
                raise ValueError("Transport reply exceeds limit")
        if self.process.poll() is not None and self.eof:
            if self.process.returncode:
                raise ValueError("HTTP worker failed")
            result = json.loads(self.buffer)
            if not isinstance(result, dict):
                raise ValueError("Invalid HTTP worker result")
            return result
        return None

    def close(self):
        # Only the process created by this instance is ever signalled.
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=CLEANUP_SECONDS)
            stopped = True
        except subprocess.TimeoutExpired:
            stopped = False
        self.process.stdout.close()
        return {"transport_child_pid": self.process.pid, "transport_reaped": stopped}


def retained_body(record):
    raw = base64.b64decode(record["raw_response_body_base64"], validate=True)
    if (len(raw) > MAX_BODY_BYTES or len(raw) != record["raw_response_body_bytes"]
            or hashlib.sha256(raw).hexdigest() != record["raw_response_body_sha256"]):
        raise ValueError("Retained raw body failed integrity")
    return raw


def request_snapshot(body, deadline_ns, state, *, clock=None, transport_factory=None):
    """Total monotonic deadline, independent of socket/read timeout progress."""
    validate_body(body)
    clock, factory = clock or Clock(), transport_factory or RequestProcess
    begun = clock.monotonic_ns()
    record = dict(endpoint=ENDPOINT, request=body, request_started_at_ms=clock.utc_ms(),
                  request_started_monotonic_ns=begun, request_deadline_monotonic_ns=deadline_ns,
                  response_received_at_ms=None, request_finished_at_ms=None,
                  http_status=None, status="request_failed")
    transport = None
    try:
        if state.requested:
            record["status"] = "stopped"
        elif begun >= deadline_ns:
            record["status"] = "deadline_exceeded"
        else:
            transport = factory(body, deadline_ns)
            while True:
                if state.requested:
                    record["status"] = "stopped"
                    break
                if clock.monotonic_ns() >= deadline_ns:
                    record["status"] = "deadline_exceeded"
                    break
                result = transport.poll()
                if result is not None:
                    record.update(result)
                    received = clock.utc_ms()
                    if clock.monotonic_ns() >= deadline_ns:
                        record["status"] = "deadline_exceeded"
                    elif result.get("transport_status") != "complete" or not result.get("response_body_complete"):
                        record["status"] = result.get("transport_status", "request_failed")
                    else:
                        record["response_received_at_ms"] = received
                        try:
                            raw = retained_body(record)
                        except (KeyError, ValueError) as error:
                            record.update(status="raw_body_integrity_failure", error_type=type(error).__name__)
                        else:
                            if record.get("http_status") != 200:
                                record["status"] = "http_error"
                            elif record.get("content_encoding", "identity").lower() not in ("", "identity"):
                                record["status"] = "unsupported_content_encoding"
                            else:
                                try:
                                    payload = json.loads(raw)
                                    encoded(payload)  # Reject NaN/overflowed JSON floats before committing.
                                    record.update(payload=payload, status="received")
                                except (ValueError, TypeError, RecursionError) as error:
                                    record.update(status="invalid_json", error_type=type(error).__name__)
                    break
                remaining = (deadline_ns - clock.monotonic_ns()) / 1e9
                if remaining > 0:
                    clock.sleep(min(POLL_SECONDS, remaining))
    except (OSError, ValueError) as error:
        record.update(status="transport_failure", error_type=type(error).__name__)
    finally:
        if transport is not None:
            try:
                cleanup = transport.close()
                record.update(cleanup)
                if not cleanup.get("transport_reaped", True):
                    record["status"] = "transport_cleanup_failed"
                    state.request()
            except Exception as error:
                record.update(status="transport_cleanup_failed", cleanup_error=type(error).__name__)
                state.request()
        record.update(request_finished_at_ms=clock.utc_ms(), duration_ns=clock.monotonic_ns() - begun)
    return record


def qualify(records):
    """Retain defects; availability uses response receipt, never fabricated exchange time."""
    issues = []
    for record in records:
        if record["status"] != "received":
            issues.append("request_not_received")
            continue
        if record["response_received_at_ms"] < record["request_started_at_ms"]:
            issues.append("wall_clock_reversed")
        elapsed_ms = record["response_received_at_ms"] - record["request_started_at_ms"]
        if abs(elapsed_ms - record["duration_ns"] / 1e6) > 2000:
            issues.append("wall_monotonic_clock_disagreement")
        payload = record["payload"]
        try:
            if record["request"]["type"] == "metaAndAssetCtxs":
                meta, contexts = payload
                universe = meta["universe"]
                names = [r["name"] for r in universe]
                if len(universe) != len(contexts) or len(set(names)) != len(names):
                    raise ValueError("Ambiguous asset alignment")
                selected = {}
                for symbol in SYMBOLS:
                    index = names.index(symbol)
                    context = contexts[index]
                    numeric = [float(context[k]) for k in ("markPx", "oraclePx", "openInterest", "funding")]
                    if (not all(math.isfinite(v) for v in numeric) or numeric[0] <= 0 or numeric[1] <= 0
                            or numeric[2] < 0):
                        raise ValueError("Invalid market values")
                    selected[symbol] = {"metadata": universe[index], "context": context}
                record["selected_assets"] = selected
                record["availability_basis"] = "local_response_receipt; no exchange context timestamp supplied"
            else:
                if payload["coin"] != record["request"]["coin"]:
                    raise ValueError("Wrong book asset")
                bids, asks = payload["levels"]
                bid, ask = float(bids[0]["px"]), float(asks[0]["px"])
                bid_size, ask_size = float(bids[0]["sz"]), float(asks[0]["sz"])
                if (not all(math.isfinite(v) for v in (bid, ask, bid_size, ask_size))
                        or not 0 < bid <= ask or bid_size <= 0 or ask_size <= 0):
                    raise ValueError("Invalid best quotes")
                age_ms = record["response_received_at_ms"] - int(payload["time"])
                record["exchange_to_local_receipt_ms"] = age_ms
                if age_ms < -2000 or age_ms > 60_000:
                    issues.append("book_clock_skew_or_staleness")
                record["availability_basis"] = "local_response_receipt; exchange snapshot time retained separately"
        except (KeyError, TypeError, ValueError, IndexError):
            issues.append("schema_or_market_value_failure")
    return sorted(set(issues))


def atomic_bytes(path, body):
    """Publish a complete file exclusively. A cooperative signal cannot interrupt it."""
    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp-" + uuid.uuid4().hex)
    committed = False
    try:
        with temporary.open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic no-clobber commit on the same filesystem.
        committed = True
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            if not committed:
                raise
    # Once linked, the sample is committed even if directory durability sync fails.
    try:
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return {"directory_fsync": True}
    except OSError as error:
        return {"directory_fsync": False, "directory_fsync_error": type(error).__name__}


def save_exclusive(path, value):
    return atomic_bytes(path, encoded(value) + b"\n")


def run_capture(out, duration_seconds, interval_seconds=60, max_cycles=None, *, state=None, clock=None,
                request_fn=None, commit_fn=None):
    if (not 1 <= duration_seconds <= 86400 or interval_seconds < 60
            or max_cycles is not None and not 1 <= max_cycles <= 1440):
        raise ValueError("Duration1..86400, interval>=60 and max_cycles1..1440 required")
    state, clock = state or StopState(), clock or Clock()
    request_fn, commit_fn = request_fn or request_snapshot, commit_fn or save_exclusive
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "samples").mkdir()
    source = Path(__file__).read_bytes()
    start_ns, start_ms = clock.monotonic_ns(), clock.utc_ms()
    deadline_ns = start_ns + int(duration_seconds * 1e9)
    acquisition_deadline_ns = deadline_ns - int(min(FINALIZE_RESERVE_SECONDS, duration_seconds / 2) * 1e9)
    manifest = dict(schema_version=SCHEMA_VERSION, hash_scheme=HASH_SCHEME,
                    started_at_ms=start_ms, started_at_utc=datetime.now(timezone.utc).isoformat(),
                    budget_started_monotonic_ns=start_ns, capture_deadline_monotonic_ns=deadline_ns,
                    acquisition_deadline_monotonic_ns=acquisition_deadline_ns,
                    pid=os.getpid(), source_sha256=hashlib.sha256(source).hexdigest(),
                    symbols=SYMBOLS, endpoint=ENDPOINT, interval_seconds=interval_seconds,
                    duration_seconds=duration_seconds, max_cycles=max_cycles,
                    request_total_deadline_seconds=REQUEST_SECONDS, transport_poll_seconds=POLL_SECONDS,
                    transport_cleanup_wait_seconds=CLEANUP_SECONDS, raw_response_body_limit_bytes=MAX_BODY_BYTES,
                    public_read_only=True, strategy_predictions=False, orders=False,
                    expected_api_weight_per_cycle=26,
                    shutdown="Cooperative stop; kill/reap only own HTTP worker; finish atomic commit then completion.",
                    availability="No field available before controller receipt of its complete response.",
                    limitations=["Context requests have no exchange event timestamp.",
                                 "Sequential responses are not simultaneous observations.",
                                 "Local UTC receipt is not independently certified.",
                                 "Request work has a deadline; persistence/finalization time is recorded separately.",
                                 "OS scheduling and filesystem stalls are not hard-real-time guarantees.",
                                 "Books do not establish actual fills. No strategy outcomes are scored."])
    save_exclusive(out / "manifest.json", manifest)
    atomic_bytes(out / "capture_source.py", source)
    previous = chain_hash(manifest)
    count, valid, failures, reason, fatal = 0, 0, 0, "duration_complete", None
    bodies = [{"type": "metaAndAssetCtxs"}] + [{"type": "l2Book", "coin": s} for s in SYMBOLS]
    commit_notes = []
    try:
        while not state.requested and clock.monotonic_ns() < acquisition_deadline_ns:
            records = []
            for body in bodies:
                current = clock.monotonic_ns()
                if state.requested or current >= acquisition_deadline_ns:
                    break
                request_deadline = min(acquisition_deadline_ns, current + int(REQUEST_SECONDS * 1e9))
                records.append(request_fn(body, request_deadline, state, clock=clock))
            if not records:
                break
            issues = qualify(records)
            if len(records) != len(bodies):
                issues = sorted(set(issues + ["incomplete_cycle"]))
            complete = len(records) == len(bodies) and all(r["status"] == "received" for r in records)
            available = max(r["response_received_at_ms"] for r in records) if complete else None
            entry = dict(schema_version=SCHEMA_VERSION, hash_scheme=HASH_SCHEME,
                         sequence=count + 1, previous_sha256=previous, records=records, quality_issues=issues,
                         cycle_complete=complete, all_fields_available_at_ms=available,
                         last_attempt_finished_at_ms=max(r["request_finished_at_ms"] for r in records))
            value = chain_hash(entry)
            note = commit_fn(out / "samples" / f"{count + 1:06}.json", dict(**entry, sha256=value))
            # The only state transition follows successful atomic persistence.
            count += 1
            previous = value
            valid += not issues
            failures = failures + 1 if issues else 0
            if note and not note.get("directory_fsync", True):
                commit_notes.append({"sequence": count, **note})
            print(json.dumps(dict(cycle=count, available_at_ms=available, quality_issues=issues)), flush=True)
            if state.requested:
                break
            if failures >= 5:
                reason = "five_consecutive_failed_or_quarantined_cycles"
                break
            if max_cycles is not None and count >= max_cycles:
                reason = "max_cycles_complete"
                break
            elapsed = (clock.monotonic_ns() - start_ns) / 1e9
            next_slot_ns = start_ns + int((int(elapsed // interval_seconds) + 1) * interval_seconds * 1e9)
            wake_ns = min(next_slot_ns, acquisition_deadline_ns)
            while not state.requested and clock.monotonic_ns() < wake_ns:
                clock.sleep(min(.05, (wake_ns - clock.monotonic_ns()) / 1e9))
    except Exception as error:
        reason, fatal = "fatal_" + type(error).__name__, error
    finally:
        if state.requested:
            reason = "cooperative_stop"
        completion = dict(schema_version=SCHEMA_VERSION, hash_scheme=HASH_SCHEME,
                          reason=reason, samples=count, qualified_samples=valid, final_sha256=previous,
                          ended_at_ms=clock.utc_ms(), elapsed_monotonic_ns=clock.monotonic_ns() - start_ns,
                          stop_requested=state.requested, stop_signal=state.signum, commit_notes=commit_notes,
                          capture_deadline_monotonic_ns=deadline_ns,
                          acquisition_deadline_monotonic_ns=acquisition_deadline_ns)
        save_exclusive(out / "completion.json", completion)
    if fatal is not None:
        raise fatal
    return completion


def main():
    if sys.argv[1:] == ["--http-worker"]:
        request = json.loads(sys.stdin.buffer.read(2048))
        deadline_ns = min(int(request["deadline_ns"]), time.monotonic_ns() + int(REQUEST_SECONDS * 1e9))
        result = http_read(request["body"], deadline_ns)
        sys.stdout.buffer.write(encoded(result))
        sys.stdout.buffer.flush()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--duration-seconds", type=int, default=120)
    parser.add_argument("--interval-seconds", type=int, default=60)
    parser.add_argument("--max-cycles", type=int)
    args = parser.parse_args()
    state = StopState()
    signal.signal(signal.SIGTERM, state.request)
    signal.signal(signal.SIGINT, state.request)
    run_capture(args.out, args.duration_seconds, args.interval_seconds, args.max_cycles, state=state)


if __name__ == "__main__":
    main()
