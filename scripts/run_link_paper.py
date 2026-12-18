#!/usr/bin/env python
"""One-step, credential-free LINK-USD paper observation. Never submits orders."""

import argparse
import base64
import copy
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

for _key in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402

from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_trade.ml.regime_experts import build_experts, episode_metrics  # noqa: E402
from fast_trade.ml.regime_router import choose_expert, fit_predict, temporal_train_mask  # noqa: E402

getcontext().prec = 40
UTC = timezone.utc
OLD = archive_root() / "reports/regime_router_20261024/asset_transfer"
OUT = archive_root() / "reports/usable_research_20261024/link_paper"
ARCHIVE = archive_root() / "benchmarks/regime_router_20261024/LINK-USD.parquet"
BANK = OLD / "cache/LINK_bank.pickle"
FEE, SLIP = Decimal(".006"), Decimal(".0002")
STOP = threading.Event()
ALLOWED = {"/time", "/products/LINK-USD", "/products/LINK-USD/book", "/products/LINK-USD/candles"}
POLICIES = ("raw_15_sleeves", "monthly50", "buy_hold", "sma100", "cash")
PUBLIC_CHILD = r'''
import base64, datetime, hashlib, json, sys, time, urllib.request, urllib.parse, urllib.error
path, params = json.loads(sys.argv[1])
assert path in {"/time", "/products/LINK-USD", "/products/LINK-USD/book", "/products/LINK-USD/candles"}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
receipt = dict(method="GET",path=path,params=params,request_utc=now(),request_monotonic_ns=time.monotonic_ns())
try:
    url = "https://api.exchange.coinbase.com" + path
    if params: url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url,headers={"User-Agent":"fast-trade-paper-only/1",
                                             "Cache-Control":"no-cache"},method="GET")
    try: response = opener.open(req,timeout=8)
    except urllib.error.HTTPError as exc: response = exc
    with response:
        body = response.read(10000001)
        receipt.update(status=response.status,http_date=response.headers.get("Date"),age=response.headers.get("Age"))
    if len(body)>10000000: raise ValueError("Public response too large")
    receipt.update(response_raw_base64=base64.b64encode(body).decode(),response_sha256=hashlib.sha256(body).hexdigest())
    receipt["body"] = json.loads(body)
    if receipt["status"] != 200: raise ValueError("Public HTTP "+str(receipt["status"]))
except Exception as exc:
    receipt["error"] = type(exc).__name__+": "+str(exc)
receipt.update(response_utc=now(),response_monotonic_ns=time.monotonic_ns())
print(json.dumps(receipt,allow_nan=False))
'''


class PublishedWarning(RuntimeError):
    """Atomic filename is visible, but directory sync or temporary cleanup failed."""


def utc():
    return datetime.now(UTC)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value, yaml_format=False):
    """Exclusive atomic publication: readers see either no file or the entire file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    published = False
    try:
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(yaml.safe_dump(value, sort_keys=False).encode() if yaml_format else canonical(value) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, path)  # Never overwrite an existing decision or commit.
            published = True
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(temporary)
    except Exception as exc:
        if published:
            raise PublishedWarning(f"Published {path}; durability/cleanup warning: {exc}") from exc
        raise


def positive(value):
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise ValueError("Require finite positive numeric value")
    return number


def tick(value, increment, up=False):
    return (value / increment).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR) * increment


class PublicMarket:
    deadline_seconds = 12

    def __init__(self, directory):
        self.directory = Path(directory)

    def get(self, path, params=None):
        if path not in ALLOWED:
            raise ValueError("Only four fixed public market-data GET paths are permitted")
        receipt = {"method": "GET", "path": path, "params": params, "request_utc": utc().isoformat(),
                   "request_monotonic_ns": time.monotonic_ns()}
        process = None
        try:
            deadline = time.monotonic() + self.deadline_seconds
            process = subprocess.Popen([sys.executable, "-c", PUBLIC_CHILD, json.dumps([path, params])],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            while True:
                if STOP.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError("Public GET total deadline/cooperative shutdown")
                try:
                    stdout, stderr = process.communicate(timeout=min(.2, max(.001, deadline - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise ValueError(f"Public transport exited {process.returncode}: {stderr.decode()[:500]}")
            receipt.update(json.loads(stdout))
            if receipt.get("error") or receipt.get("status") != 200:
                raise ValueError(receipt.get("error", "Public non-200 response"))
            raw = base64.b64decode(receipt["response_raw_base64"], validate=True)
            if hashlib.sha256(raw).hexdigest() != receipt["response_sha256"] or json.loads(raw) != receipt["body"]:
                raise ValueError("Public raw-response hash/body mismatch")
        except Exception as exc:
            receipt.update(error=f"{type(exc).__name__}: {exc}", response_utc=utc().isoformat(),
                           response_monotonic_ns=time.monotonic_ns())
            raise
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate(timeout=2)
            atomic(self.directory / f"{uuid.uuid4().hex}.json", receipt)
        return receipt


def clock_check(receipt, server_time=False):
    start = datetime.fromisoformat(receipt["request_utc"])
    end = datetime.fromisoformat(receipt["response_utc"])
    elapsed = (receipt["response_monotonic_ns"] - receipt["request_monotonic_ns"]) / 1e9
    if not 0 <= elapsed <= 10 or abs((end - start).total_seconds() - elapsed) > .5:
        raise ValueError("Clock jump or slow public request")
    date = parsedate_to_datetime(receipt["http_date"])
    if date.tzinfo is None or abs((end - date).total_seconds()) > 5 or float(receipt.get("age") or 0) > 2:
        raise ValueError("Stale HTTP response/local-public clock conflict")
    if server_time:
        server = float(receipt["body"]["epoch"])
        if not np.isfinite(server) or abs(server - (start.timestamp() + end.timestamp()) / 2) > 5:
            raise ValueError("Public server-time/local clock conflict")


def product_and_book(metadata, snapshot):
    p = metadata["body"]
    if (p.get("id") != "LINK-USD" or p.get("base_currency") != "LINK" or p.get("quote_currency") != "USD"
            or p.get("status") != "online" or any(p.get(k, False) for k in (
                "trading_disabled", "post_only", "limit_only", "cancel_only", "auction_mode"))):
        raise ValueError("LINK-USD metadata does not permit normal spot market simulation")
    rules = {k: positive(p[k]) for k in ("base_increment", "quote_increment", "min_market_funds")}
    clock_check(metadata)
    clock_check(snapshot)
    book = snapshot["body"]
    stamp = datetime.fromisoformat(book["time"].replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Missing UTC book clock")
    age = (datetime.fromisoformat(snapshot["response_utc"]) - stamp).total_seconds()
    if not -2 <= age <= 10:
        raise ValueError("Stale or future book timestamp")
    depth = {}
    for side in ("bids", "asks"):
        levels = [[positive(row[0]), positive(row[1])] for row in book[side]]
        if not levels or any((levels[i][0] <= levels[i + 1][0] if side == "bids" else
                              levels[i][0] >= levels[i + 1][0]) for i in range(len(levels) - 1)):
            raise ValueError("Empty/unsorted/duplicate book levels")
        depth[side] = levels
    if depth["bids"][0][0] >= depth["asks"][0][0]:
        raise ValueError("Crossed or locked book")
    return rules, depth


def cost(quantity, side, levels, rules, consume=False):
    remaining, notional, raw_notional, parts = quantity, Decimal(0), Decimal(0), []
    for i, (price, size) in enumerate(levels):
        take = min(size, remaining)
        execution = tick(price * (1 + SLIP if side == "buy" else 1 - SLIP), rules["quote_increment"], side == "buy")
        if execution <= 0:
            raise ValueError("Invalid rounded execution price")
        notional += take * execution
        raw_notional += take * price
        parts.append((i, take))
        remaining -= take
        if remaining == 0:
            break
    if remaining > 0:
        raise ValueError("Insufficient observed L2 depth; no partial paper order")
    if consume:
        for i, take in parts:
            levels[i][1] -= take
    fee = notional * FEE
    return notional + fee if side == "buy" else notional - fee, fee, abs(notional - raw_notional), notional


def rebalance(account, weight, rules, depth, fills, label):
    """Physical spot; discrete-lot bisection targets post-cost midpoint NAV weight."""
    cash, q, weight = Decimal(account["cash"]), Decimal(account["quantity"]), Decimal(str(weight))
    if cash < 0 or q < 0 or not cash.is_finite() or not q.is_finite() or not 0 <= weight <= 1:
        raise ValueError("Invalid unlevered paper account")
    mid = (depth["bids"][0][0] + depth["asks"][0][0]) / 2
    nav = cash + q * mid
    if nav <= 0:
        raise ValueError("Nonpositive paper equity")
    desired = weight * nav - q * mid
    if abs(desired) < rules["base_increment"] * mid:
        return
    side = "buy" if desired > 0 else "sell"
    levels = depth["asks" if side == "buy" else "bids"]
    step = rules["base_increment"]
    if q % step != 0:
        raise ValueError("Existing inventory is incompatible with current base increment")
    upper = int((cash / (tick(levels[0][0] * (1 + SLIP), rules["quote_increment"], True) * (1 + FEE))
                 if side == "buy" else q) / step)
    depth_lots = int(sum(size for _, size in levels) / step)

    def permitted(amount, flow):
        nc, nq = (cash - flow, q + amount) if side == "buy" else (cash + flow, q - amount)
        asset = nq * mid
        return nc >= 0 and (asset <= weight * (nc + asset) if side == "buy" else
                            asset >= weight * (nc + asset))

    lo, hi = 0, min(upper, depth_lots)
    while lo < hi:
        lots = (lo + hi + 1) // 2
        amount = lots * step
        flow, _, _, _ = cost(amount, side, levels, rules)
        if permitted(amount, flow):
            lo = lots
        else:
            hi = lots - 1
    if lo == depth_lots and lo < upper:
        # Test the requested weight, not a hypothetical investment/liquidation of the entire account.
        # If another lot at the deepest observed price is still required, the snapshot is insufficient.
        flow, _, _, _ = cost(lo * step, side, levels, rules)
        marginal = tick(levels[-1][0] * (1 + SLIP if side == "buy" else 1 - SLIP),
                        rules["quote_increment"], side == "buy") * step
        marginal *= 1 + FEE if side == "buy" else 1 - FEE
        if permitted((lo + 1) * step, flow + marginal):
            raise ValueError("Insufficient observed L2 depth for requested weight")
    amount = lo * step
    if side == "sell" and weight == 0:
        amount = q
    if amount <= 0:
        return
    flow, fee, slip, notional = cost(amount, side, levels, rules)
    if notional < rules["min_market_funds"]:
        raise ValueError("Paper order below minimum quote notional")
    cost(amount, side, levels, rules, consume=True)
    cash, q = (cash - flow, q + amount) if side == "buy" else (cash + flow, q - amount)
    if cash < 0 or q < 0:
        raise ValueError("Cash/quantity conservation failure")
    account.update(cash=str(cash), quantity=str(q), fees=str(Decimal(account["fees"]) + fee))
    fills.append({"slot": label, "side": side, "quantity": str(amount), "notional": str(notional),
                  "fee": str(fee), "adverse_slippage": str(slip), "cash_after": str(cash), "quantity_after": str(q),
                  "kind": "indicative_observed_depth_simulation"})


def initial_state():
    state = {"last_day": None, "policies": {}, "initial_equity_each_usd": "1000"}
    for name in POLICIES:
        n = 15 if name == "raw_15_sleeves" else 1
        budget = Decimal(1000) / n
        budgets = [budget] * (n - 1) + [Decimal(1000) - budget * (n - 1)]
        state["policies"][name] = [{"cash": str(b), "quantity": "0", "fees": "0", "origin": None,
                                    "expert_id": None} for b in budgets]
    return state


def apply_decision(state, decision, rules, depth):
    result, all_fills, marks = copy.deepcopy(state), {}, {}
    today = decision["signal_day"]
    for policy in POLICIES:
        local, fills = copy.deepcopy(depth), []  # Each hypothetical policy has the same observed book.
        mid = (depth["bids"][0][0] + depth["asks"][0][0]) / 2
        before = sum(Decimal(a["cash"]) + Decimal(a["quantity"]) * mid for a in state["policies"][policy])
        for i, account in enumerate(result["policies"][policy]):
            if policy == "raw_15_sleeves":
                sleeve = decision["sleeves"][i]
                if account["origin"] is not None and account["origin"] != sleeve["origin"]:
                    rebalance(account, 0, rules, local, fills, f"{i}:boundary_liquidation")
                target = sleeve["target"]
                if target == 0 or Decimal(account["quantity"]) == 0:
                    rebalance(account, target, rules, local, fills, str(i))
                account.update(origin=sleeve["origin"], expert_id=sleeve["expert_id"])
            elif policy == "monthly50":
                if state["last_day"] is None or state["last_day"][:7] != today[:7]:
                    rebalance(account, ".5", rules, local, fills, policy)
            elif policy == "buy_hold":
                if state["last_day"] is None:
                    rebalance(account, 1, rules, local, fills, policy)
            elif policy == "sma100":
                target = decision["sma100_target"]
                if target == 0 or Decimal(account["quantity"]) == 0:
                    rebalance(account, target, rules, local, fills, policy)
        mid = (depth["bids"][0][0] + depth["asks"][0][0]) / 2
        equity = sum(Decimal(a["cash"]) + Decimal(a["quantity"]) * mid for a in result["policies"][policy])
        marks[policy] = {"midpoint_before_fills_usd": str(before), "midpoint_equity_usd": str(equity),
                         "fees_usd": str(sum(Decimal(a["fees"]) for a in result["policies"][policy]))}
        all_fills[policy] = fills
    result["last_day"] = today
    return result, all_fills, marks


def active_origin(day, anchor, horizon):
    elapsed = int((day - anchor) / np.timedelta64(1, "D"))
    if elapsed < 0:
        raise ValueError("Run date before original episode anchor")
    return anchor + (elapsed // horizon * horizon) * np.timedelta64(1, "D")


def reconstruct(bank, bundle, origin, horizon, eligible):
    start = int(np.searchsorted(bank.dates, origin.astype("datetime64[us]")))
    if start < 1 or start > len(bank.dates):
        raise ValueError("Missing original prior-origin close")
    candidates = np.arange(len(bank.dates), dtype=np.int64)
    mask = temporal_train_mask(candidates, horizon, start, 1095)
    mask &= bank.dates.astype("datetime64[D]").astype(np.int64) % 7 == 4
    mask &= eligible
    selected = candidates[mask]
    raw = bank.context.select(bundle["raw_columns"]).to_numpy()
    scores = np.zeros(50)
    record = {"origin": str(origin), "horizon": horizon, "training_starts": selected.tolist(),
              "train_rows": len(selected), "query_close": str(bank.dates[start - 1].astype("datetime64[D]")),
              "probabilities": None, "probability_note": "Raw utility regressor has no calibrated class probabilities"}
    query_valid = eligible[start] if start < len(eligible) else np.isfinite(raw[start - 1]).all()
    if len(selected) < 40 or not query_valid:
        record["fit_status"] = "cash_insufficient_features_or_history"
    else:
        metrics = episode_metrics(bank, selected, horizon, fee=.006, slip=.0002)
        y = metrics[:, :, 0] - .5 * metrics[:, :, 1]
        scores = fit_predict("trees", raw[selected - 1], y, raw[start - 1:start], seed=20261024)[0]
        record.update(fit_status="fitted", last_label_close=str(
            bank.dates[selected[-1] + horizon - 1].astype("datetime64[D]")),
            train_x_sha256=hashlib.sha256(raw[selected - 1].tobytes()).hexdigest(),
            train_y_sha256=hashlib.sha256(y.tobytes()).hexdigest(), query=raw[start - 1].tolist())
    choice = int(choose_expert(scores[None])[0])
    return dict(record, predicted_utilities=scores.tolist(), expert_id=choice, expert_name=bank.names[choice])


def make_decision(frame, bundle, spec, state, now):
    today = np.datetime64(now.date(), "D")
    bank = build_experts(frame)
    raw = bank.context.select(bundle["raw_columns"]).to_numpy()
    eligible = np.r_[False, np.isfinite(raw).all(axis=1)[:-1]]
    old = bundle["eligible_origins"]
    eligible[:min(len(old), len(eligible))] = old[:len(eligible)]
    eligible[:321] = False
    sleeves = []
    for horizon in (30, 60, 90):
        for offset_id, offset in enumerate(spec["frozen_offsets"][horizon]):
            anchor = np.datetime64(spec["evaluation_start"], "D") + np.timedelta64(offset, "D")
            origin = active_origin(today, anchor, horizon)
            previous = state["policies"]["raw_15_sleeves"][len(sleeves)]
            if previous["origin"] == str(origin):
                record = {"origin": str(origin), "expert_id": previous["expert_id"], "continued_choice": True}
            else:
                record = reconstruct(bank, bundle, origin, horizon, eligible)
                record.update(reconstructed_vintage=state["last_day"] is None or bool(origin < today),
                              computation_started_utc=now.isoformat(),
                              choice_completed_utc=utc().isoformat())
            record.update(horizon=horizon, offset_id=offset_id, offset_days=offset,
                          target=int(bank.targets[record["expert_id"], -1]))
            sleeves.append(record)
    closes = frame["close"].to_numpy()
    return {"signal_day": str(today), "last_complete_candle": str(bank.dates[-1].astype("datetime64[D]")),
            "expert_names": list(bank.names), "sleeves": sleeves,
            "sma100_target": int(closes[-1] > closes[-100:].mean()), "decision_utc": utc().isoformat(),
            "decision_monotonic_ns": time.monotonic_ns(), "historical_pnl_carried": False,
            "transition": "bootstrap_transition_not_nominal_backtest" if state["last_day"] is None else
                          "observed_post_decision_quote_transition"}


def refresh(frame, now, api):
    today = datetime.combine(now.date(), datetime.min.time(), UTC)
    last = frame["date"][-1].replace(tzinfo=UTC)
    if last >= today:
        raise ValueError("Archive contains incomplete/future candle")
    if last != today - timedelta(days=1):
        start = last + timedelta(days=1)
        if (today - start).days > 299:
            raise ValueError("Archive too stale for a bounded refresh")
        receipt = api.get("/products/LINK-USD/candles", {
            "granularity": 86400, "start": start.isoformat(), "end": today.isoformat()})
        clock_check(receipt)
        rows = []
        for ts, low, high, opening, close, volume in receipt["body"]:
            date = datetime.fromtimestamp(ts, UTC)
            if start <= date < today:
                rows.append({"date": date.replace(tzinfo=None), "open": opening, "high": high,
                             "low": low, "close": close, "volume": volume})
        if rows:
            extra = pl.DataFrame(rows).select(frame.columns).cast(frame.schema).sort("date")
            frame = pl.concat([frame, extra])
    bank = build_experts(frame)  # Dense, midnight, positive OHLCV; rejects gaps/duplicates.
    if bank.dates[-1].astype("datetime64[D]") != np.datetime64(now.date()) - np.timedelta64(1, "D"):
        raise ValueError("Last completed daily candle is unavailable/stale")
    return bank.frame


def load_state(out, protocol_hash):
    state, previous, sequence = initial_state(), None, 0
    for path in sorted((out / "commits").glob("*.json")):
        commit = json.loads(path.read_text())
        payload_hash = commit.pop("payload_sha256")
        if hashlib.sha256(canonical(commit)).hexdigest() != payload_hash:
            raise ValueError("Capital commit checksum mismatch")
        sequence += 1
        if (path.name != f"{sequence:08d}.json" or commit["previous_sha256"] != previous
                or commit["protocol_sha256"] != protocol_hash):
            raise ValueError("Broken append-only state chain")
        if sha(out / commit["decision_path"]) != commit["decision_sha256"]:
            raise ValueError("Decision receipt was changed")
        state, previous = commit["state"], sha(path)
    return state, previous, sequence


def check_pins(protocol):
    for path, expected in protocol["pins"].items():
        if sha(path) != expected:
            raise ValueError(f"Pinned source/data changed: {path}")
    if protocol["versions"] != {"polars": pl.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}:
        raise ValueError("Pinned runtime version changed")


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load((OLD / "experiment.yml").read_text())
    for path, expected in spec["source_hashes"].items():
        if path.endswith(".py") or path.endswith("LINK-USD.parquet"):
            if sha(ROOT / path) != expected:
                raise ValueError("Original frozen router source/data changed")
    verified = json.loads((OLD / "saved_run_verification.json").read_text())
    if sha(BANK) != verified["artifact_hashes"][str(BANK)]:
        raise ValueError("Original LINK bank changed")
    bundle = pickle.loads(BANK.read_bytes())
    bank = build_experts(pl.read_parquet(ARCHIVE))
    if not bank.frame.equals(bundle["bank"].frame) or not np.array_equal(bank.targets, bundle["bank"].targets):
        raise ValueError("Original expert bank did not reproduce")
    files = [Path(__file__).resolve(), ROOT / "test/test_link_paper.py", ARCHIVE, BANK,
             OLD / "experiment.yml", OLD / "saved_run_verification.json",
             ROOT / "fast_trade/ml/regime_experts.py", ROOT / "fast_trade/ml/regime_router.py"]
    acceptance = archive_root() / "reports/usable_research_20261024/paper_acceptance.yml"
    acceptance_receipt = acceptance.with_name("paper_acceptance_receipt.json")
    if sha(acceptance) != json.loads(acceptance_receipt.read_text())["sha256"]:
        raise ValueError("Parent acceptance protocol hash mismatch")
    files += [acceptance, acceptance_receipt]
    prior = out / "development_attempt_v1"
    if prior.exists():
        files += [prior / "preservation_manifest.json", prior / "protocol.yml", prior / "review_bug_repro.json"]
    protocol = {"frozen_utc": utc().isoformat(), "mode": "PAPER_ONLY_NO_ORDERS", "product": "LINK-USD",
                "initial_equity_usd_each_policy": 1000, "policies": list(POLICIES),
                "primary": "15 independent equal-initial-cash raw sleeves; all3horizons x5originaloffsets; no reweight",
                "routing": "Unchanged trees_raw seed20261024,256trees depth5 minleafmax(10,ceil(.05*n));"
                           "1095d weekly Monday matured labels; min40; original eligibility mask retained",
                "costs": {"fee": str(FEE), "adverse_slip": str(SLIP)},
                "timing": "00:05UTC earliest each day; prior completed candle only; actual saved decision precedes"
                          "public metadata/time/L2. Reconstructed vintage choices labeled. No backdated fills."
                          "Boundary sells old sleeve then enacts new at observed quote. No missed-day replay.",
                "paper_fills": "Walk observed L2 independently per policy, shared/depleted across15sleeves;"
                               "adverse slip per level then adverse quote-tick rounding; quantity base-lot flooring;"
                               "entry fee reserve; minimum market funds enforced; no partial order on depth failure.",
                "benchmarks": "Monthly50 post-cost midpoint weight at inception/month change; buyhold; SMA100; cash."
                              "USD1000each, same observed book, no favorable selection.",
                "clock_gates": "request<=10s, wall/monotonic discrepancy<=.5s, HTTPDate<=5s/age<=2s, publicclock<=5s,"
                               "booktime age[-2,10]s; commit<=10s afterbook; same UTC signalday",
                "failure": "Append attempt/decision/failure receipts; no commit before valid quote. Hash-chained"
                           "atomic commit files are sole state; exclusive process lock; same-day idempotent.",
                "probabilities": "Unavailable: raw regressor outputs50utilities, not class probabilities",
                "limit": "Indicative observed-depth paper simulation, no live fills/accounts; spread/latency differ from"
                         "historical open/close. Conditional paper lead, no alpha promotion. Initial sleeve equality to"
                         "40-digit Decimal precision; last sleeve receives only arithmetic residual.",
                "docs": ["https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/" + name
                         for name in ("get-product-book", "get-single-product", "get-product-candles")],
                "versions": {"polars": pl.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
                "pins": {str(path): sha(path) for path in files}}
    protocol["bootstrap"] = "Late-day initial setup is a bootstrap transition, never matching nominal historical opens."
    protocol["source_classification"] = "Coinbase LINK-USD spot only; Hyperliquid observer is separate and unused."
    protocol["transport"] = "Inline stdlib child, no mutable repository source/credentials; redirects/proxies disabled;"
    protocol["transport"] += "12s parent total GET deadline plus bounded kill/reap. Poll duration stops new steps,"
    protocol["transport"] += "not a strict total process deadline: one in-flight fit/step may finish afterward."
    protocol["acceptance_sha256"] = sha(acceptance)
    protocol["evaluation"] = "Parent 90-day intended evaluation,30/60day untuned reports; not a90day uptime claim."
    protocol["loop"] = "At least30s between attempts; stop after5consecutive failed_closed attempts; save completion."
    protocol["http_provenance"] = "Retain exact bounded response bytes as base64 (max10MB raw), parsed body, SHA256;"
    protocol["http_provenance"] += "recompute raw hash and parsed-body equality before accepting public data."
    protocol["development_revision"] = 2 if prior.exists() else 1
    protocol["prior_attempt"] = "development_attempt_v1 preserved verbatim; requested-weight depth guard corrected."
    protocol["prior_public_quote_exposure"] = prior.exists()
    protocol["revision_interpretation"] = "Operational correction only; fresh cash state; no policy/parameter retuning."
    path = out / "protocol.yml"
    atomic(path, protocol, yaml_format=True)
    atomic(out / "protocol_receipt.json", {"protocol_sha256": sha(path), "frozen_utc": utc().isoformat()})
    print(json.dumps({"status": "protocol_frozen_offline", "protocol_sha256": sha(path)}))


def once(out, api_factory=PublicMarket):
    protocol = yaml.safe_load((out / "protocol.yml").read_text())
    if sha(out / "protocol.yml") != json.loads((out / "protocol_receipt.json").read_text())["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")
    check_pins(protocol)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state, previous, sequence = load_state(out, sha(out / "protocol.yml"))
        now = utc()
        day = now.date().isoformat()
        if now.hour == 0 and now.minute < 5:
            return {"status": "not_due_before_0005UTC"}
        if state["last_day"] == day:
            return {"status": "already_committed", "signal_day": day}
        attempt = out / "attempts" / f"{now.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex}"
        attempt.mkdir(parents=True)
        api = api_factory(attempt / "http")
        commit_path = None
        try:
            if state["last_day"] and (now.date() - datetime.fromisoformat(state["last_day"]).date()).days != 1:
                raise ValueError("Missed signal days: fail closed; no fictitious catch-up fills")
            decision_path = out / "decisions" / f"{day}.json"
            if decision_path.exists():
                decision = json.loads(decision_path.read_text())
                if decision["previous_sha256"] != previous:
                    raise ValueError("Pending decision refers to different capital state")
                checksum = decision.pop("payload_sha256")
                if hashlib.sha256(canonical(decision)).hexdigest() != checksum:
                    raise ValueError("Pending decision checksum changed")
                decision["payload_sha256"] = checksum
            else:
                bundle = pickle.loads(BANK.read_bytes())
                history_path = Path(state.get("history_path", str(ARCHIVE)))
                if state.get("history_sha256") and sha(history_path) != state["history_sha256"]:
                    raise ValueError("Saved daily history was changed")
                frame = refresh(pl.read_parquet(history_path), now, api)
                history_path = attempt / "completed_daily.parquet"
                frame.write_parquet(history_path)
                decision = make_decision(frame, bundle, yaml.safe_load((OLD / "experiment.yml").read_text()), state, now)
                decision.update(previous_sha256=previous, history_path=str(history_path.resolve()),
                                history_sha256=sha(history_path), protocol_sha256=sha(out / "protocol.yml"))
                decision["payload_sha256"] = hashlib.sha256(canonical(decision)).hexdigest()
                atomic(decision_path, decision)  # DURABLE decision, before any illustrative executable quote.
            if (decision["signal_day"] != day or decision["protocol_sha256"] != sha(out / "protocol.yml")
                    or sha(decision["history_path"]) != decision["history_sha256"]):
                raise ValueError("Pending decision day/protocol/history pin mismatch")
            atomic(attempt / "decision_reference.json", {
                "decision_path": str(decision_path), "sha256": sha(decision_path), "observed_utc": utc().isoformat()})
            if STOP.is_set():
                raise InterruptedError("Cooperative shutdown before quote")
            clock_check(api.get("/time"), server_time=True)
            metadata = api.get("/products/LINK-USD")
            snapshot = api.get("/products/LINK-USD/book", {"level": 2})
            if datetime.fromisoformat(snapshot["request_utc"]) <= datetime.fromisoformat(decision["decision_utc"]):
                raise ValueError("Book request did not follow saved decision")
            rules, depth = product_and_book(metadata, snapshot)
            new_state, fills, marks = apply_decision(state, decision, rules, depth)
            quote_age = (utc() - datetime.fromisoformat(snapshot["response_utc"])).total_seconds()
            if STOP.is_set() or utc().date().isoformat() != day or not 0 <= quote_age <= 10:
                raise ValueError("Shutdown/day rollover/stale quote before commit")
            new_state.update(history_path=decision["history_path"], history_sha256=decision["history_sha256"])
            commit = {"sequence": sequence + 1, "previous_sha256": previous, "protocol_sha256": sha(out / "protocol.yml"),
                      "decision_path": str(decision_path.relative_to(out)), "decision_sha256": sha(decision_path),
                      "committed_utc": utc().isoformat(), "quote": snapshot, "metadata": metadata,
                      "state": new_state, "fills": fills, "marks": marks}
            commit["payload_sha256"] = hashlib.sha256(canonical(commit)).hexdigest()
            commit_path = out / "commits" / f"{sequence + 1:08d}.json"
            atomic(commit_path, commit)
            return {"status": "paper_committed", "signal_day": day, "marks": marks,
                    "fills": {name: len(rows) for name, rows in fills.items()}}
        except Exception as exc:
            if commit_path is not None and commit_path.exists():
                return {"status": "committed_durability_warning", "capital_unchanged": False,
                        "signal_day": day, "warning": f"{type(exc).__name__}: {exc}",
                        "commit_sha256": sha(commit_path)}
            failure = {"status": "failed_closed", "error": f"{type(exc).__name__}: {exc}",
                       "actual_utc": utc().isoformat(), "previous_sha256": previous, "capital_unchanged": True}
            atomic(attempt / "failure.json", failure)
            return failure


def poll(out, duration=None):
    """Bounded starts, cooperative shutdown, and five-failure circuit breaker."""
    started = utc().isoformat()
    deadline = time.monotonic() + (duration or 0)
    failures, attempts, reason = 0, 0, "once_complete"
    while not STOP.is_set():
        try:
            result = once(out)
        except Exception as exc:
            result = {"status": "failed_closed", "error": f"{type(exc).__name__}: {exc}", "actual_utc": utc().isoformat()}
            atomic(out / "loop_failures" / f"{uuid.uuid4().hex}.json", result)
        attempts += 1
        print(json.dumps(result, allow_nan=False), flush=True)
        failures = failures + 1 if result["status"] == "failed_closed" else 0
        if failures >= 5:
            reason = "five_consecutive_failures"
            break
        if duration is None:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            reason = "bounded_duration_completed"
            break
        STOP.wait(min(30, remaining))
        if time.monotonic() >= deadline:
            reason = "bounded_duration_completed"
            break
    if STOP.is_set():
        reason = "cooperative_shutdown"
    committed = list((out / "commits").glob("*.json"))
    completion = {"started_utc": started, "completed_utc": utc().isoformat(), "reason": reason,
                  "attempts": attempts, "consecutive_failures": failures,
                  "last_committed_sequence": max([int(p.stem) for p in committed
                                                  if len(p.stem) == 8 and p.stem.isdigit()], default=0),
                  "durable_process_claim": False}
    atomic(out / "completions" / f"{uuid.uuid4().hex}.json", completion)
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--duration-seconds", type=float)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.out.resolve())
        return
    if args.duration_seconds is not None and not 0 < args.duration_seconds <= 86400:
        parser.error("Bounded duration must be in (0,86400] seconds")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    print(json.dumps(poll(args.out.resolve(), args.duration_seconds), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
