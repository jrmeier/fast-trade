#!/usr/bin/env python
"""Frozen diagnostic controls on the original seven-asset routing spans."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import time

for _name in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402 -- bound numerical threads before import
import polars as pl  # noqa: E402
from numba import njit  # noqa: E402
import yaml  # noqa: E402


from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLD = archive_root() / "reports/regime_router_20261024"
RESOURCE = archive_root() / "reports/resource_research_20261024"
RUNS = (OLD, OLD / "asset_transfer")
SELECTORS = ("trees_raw", "trees_hybrid3")
CONTROLS = (("cash", "initial", 0.), ("buy_hold", "initial", 1.),
            *((f"initial_{int(w * 100)}", "initial", w) for w in (.25, .5, .75)),
            *((f"weekly_{int(w * 100)}", "weekly", w) for w in (.25, .5, .75)),
            *((f"monthly_{int(w * 100)}", "monthly", w) for w in (.25, .5, .75)),
            *((f"sma_{p}", "sma", p) for p in (50, 100, 200)))
METRICS = ("final_equity", "max_drawdown", "buy_transactions", "sell_transactions", "fees_quote",
           "slippage_quote", "turnover_quote", "average_asset_weight_at_close")
SPAN_KEYS = ("symbol", "horizon", "offset_id", "offset_days", "scenario", "first_date", "last_date", "start", "stop")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)


def validated_frame(frame):
    require(isinstance(frame, pl.DataFrame) and {"date", "open", "high", "low", "close", "volume"}
            <= set(frame.columns), "Daily OHLCV required")
    require(isinstance(frame.schema["date"], pl.Datetime) and frame["date"].null_count() == 0, "Datetime date required")
    date = pl.col("date")
    if frame.schema["date"].time_zone:
        date = date.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    result = frame.select(date.cast(pl.Datetime("us")),
                          *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "volume")])
    dates = result["date"].cast(pl.Int64).to_numpy()
    values = result.drop("date").to_numpy()
    require(len(result) > 1 and (dates % 86_400_000_000 == 0).all()
            and (np.diff(dates) == 86_400_000_000).all() and (frame["date"].dt.nanosecond().to_numpy() == 0).all(),
            "Dense UTC midnight daily bars required; no gap filling")
    require(np.isfinite(values).all() and (values > 0).all(), "Finite positive OHLCV required")
    require((values[:, 1] >= values[:, [0, 2, 3]].max(axis=1)).all()
            and (values[:, 2] <= values[:, [0, 1, 3]].min(axis=1)).all(), "Invalid OHLC range")
    return result


def control_inputs(frame, kind, parameter):
    """Open-time weights, calendar mask, initial inclusive-fee budget (-1=rebalance)."""
    n = len(frame)
    weights, mask = np.zeros(n), np.zeros(n, dtype=bool)
    if kind == "initial":
        require(0 <= parameter <= 1, "Initial fraction outside [0,1]")
        return weights, mask, float(parameter)
    dates = frame["date"].to_list()
    if kind in ("weekly", "monthly"):
        require(0 <= parameter <= 1, "Rebalance weight outside [0,1]")
        weights[:] = parameter
        mask[:] = [d.weekday() == 0 if kind == "weekly" else d.day == 1 for d in dates]
    else:
        require(kind == "sma" and isinstance(parameter, int) and parameter >= 2, "Invalid SMA control")
        close = frame["close"].to_numpy()
        mean = frame["close"].rolling_mean(parameter).to_numpy()
        weights[1:] = (close[:-1] > mean[:-1]) & np.isfinite(mean[:-1])
        mask[:] = True
    return weights, mask, -1.


@njit
def _rebalance(cash, quantity, price, weight, fee, slip):
    equity, asset = cash + quantity * price, quantity * price
    difference = weight * equity - asset
    if abs(difference) <= 1e-12 * equity:
        return cash, quantity, 0., 0., 0., 0
    if difference > 0:
        drag = (1 + slip) * (1 + fee) - 1
        raw_notional = difference / (1 + weight * drag)
        added = raw_notional / price
        quote = added * price * (1 + slip)
        charge = quote * fee
        cash -= quote + charge
        quantity += added
        side = 1
    else:
        drag = 1 - (1 - slip) * (1 - fee)
        raw_notional = -difference / (1 - weight * drag)
        sold = quantity if weight == 0 else raw_notional / price
        raw_notional = sold * price
        quote = raw_notional * (1 - slip)
        charge = quote * fee
        cash += quote - charge
        quantity -= sold
        side = -1
    if cash < -1e-11 * equity or quantity < -1e-11 * equity / price:
        raise ValueError("Rebalance borrowed cash or shorted inventory")
    return max(0., cash), max(0., quantity), charge, raw_notional * slip, raw_notional, side


@njit
def _ledger(opens, closes, weights, mask, start, stop, budget, fee, slip):
    cash, quantity, peak, dd, buys, sells, fees, slips, turnover, exposure = 1., 0., 1., 0., 0, 0, 0., 0., 0., 0.
    points = np.empty((stop - start, 4))
    for i in range(start, stop):
        before = cash + quantity * opens[i]
        if i == start and budget >= 0:
            if budget > 0:
                quantity = budget / (opens[i] * (1 + slip) * (1 + fee))
                cash = 1 - budget
                fees += quantity * opens[i] * (1 + slip) * fee
                slips += quantity * opens[i] * slip
                turnover += quantity * opens[i]
                buys += 1
        elif budget < 0 and (i == start or mask[i]):
            cash, quantity, charge, adverse, raw, side = _rebalance(cash, quantity, opens[i], weights[i], fee, slip)
            fees += charge
            slips += adverse
            turnover += raw
            buys += side == 1
            sells += side == -1
        after = cash + quantity * opens[i]
        close_before = cash + quantity * closes[i]
        exposure += quantity * closes[i] / close_before
        if i == stop - 1 and quantity > 0:
            quote = quantity * closes[i] * (1 - slip)
            fees += quote * fee
            slips += quantity * closes[i] * slip
            turnover += quantity * closes[i]
            cash += quote * (1 - fee)
            quantity = 0.
            sells += 1
        close_after = cash + quantity * closes[i]
        points[i - start] = (before, after, close_before, close_after)
        for nav in (before, after, close_before, close_after):
            if not np.isfinite(nav) or nav <= 0:
                raise ValueError("Invalid physical NAV")
            peak = max(peak, nav)
            dd = max(dd, 1 - nav / peak)
    return np.array([cash, dd, float(buys), float(sells), fees, slips, turnover, exposure / (stop - start)]), points


def replay(frame, kind, parameter, start, stop, fee, slip):
    require(isinstance(start, (int, np.integer)) and isinstance(stop, (int, np.integer))
            and 1 <= start < stop <= len(frame), "Invalid span; prior close is required")
    require(np.isfinite([fee, slip]).all() and 0 <= fee < 1 and 0 <= slip < 1, "Invalid costs")
    weights, mask, budget = control_inputs(frame, kind, parameter)
    return _ledger(frame["open"].to_numpy(), frame["close"].to_numpy(), weights, mask,
                   int(start), int(stop), budget, float(fee), float(slip))


def paired(router_equity, router_dd, control_equity, control_dd):
    require(np.isfinite([router_equity, router_dd, control_equity, control_dd]).all()
            and router_equity > 0 and control_equity > 0 and 0 <= router_dd <= 1 and 0 <= control_dd <= 1,
            "Invalid comparison equity/drawdown")
    rlog, clog = np.log(router_equity), np.log(control_equity)
    etol = 1e-10 * max(1., abs(router_equity), abs(control_equity))
    dtol = 1e-10
    dominates = control_equity >= router_equity - etol and control_dd <= router_dd + dtol and (
        control_equity > router_equity + etol or control_dd < router_dd - dtol)
    strict_both = control_equity > router_equity + etol and control_dd < router_dd - dtol
    return dict(control_pareto_dominates_router=bool(dominates),
                control_strictly_better_both=bool(strict_both),
                router_minus_control_log_equity=float(rlog - clog),
                router_minus_control_drawdown=float(router_dd - control_dd),
                router_minus_control_utility=float(rlog - .5 * router_dd - clog + .5 * control_dd))


def load_cases():
    assets, cases, pins = {}, [], []
    for out in RUNS:
        spec = yaml.safe_load((out / "experiment.yml").read_text())
        for path, expected in spec["source_hashes"].items():
            require(sha(ROOT / path) == expected, f"Original source/data changed: {path}")
        verification = json.loads((out / "saved_run_verification.json").read_text())
        require(verification["status"] == "passed", "Original run verification failed")
        policies, episodes = pl.read_csv(out / "policy_results.csv"), pl.read_parquet(out / "episode_results.parquet")
        pins += [out / n for n in ("experiment.yml", "saved_run_verification.json", "policy_results.csv",
                                   "episode_results.parquet")]
        for name in ("policy_results.csv", "episode_results.parquet"):
            require(verification["artifact_hashes"][str((out / name).resolve())] == sha(out / name),
                    "Original verified results changed")
        pins += [ROOT / p for p in spec["source_hashes"]]
        for symbol in spec["assets"]:
            source = out / "cache" / f"{symbol}_bank.pickle"
            require(verification["artifact_hashes"][str(source.resolve())] == sha(source), "Original bank hash changed")
            with source.open("rb") as handle:
                bank = pickle.load(handle)["bank"]
            frame = validated_frame(bank.frame)
            require(frame["date"][-1].date().isoformat() == "2026-10-23", "Data endpoint differs from frozen daily set")
            require(symbol not in assets and np.array_equal(frame["date"].to_numpy(), bank.dates),
                    "Duplicated asset/dates")
            assets[symbol] = frame
            pins.append(source)
            for row in policies.filter((pl.col("symbol") == symbol)
                                       & (pl.col("policy") == "buy_hold_continuous")).to_dicts():
                h, offset, scenario = row["horizon"], row["offset_id"], row["scenario"]
                group = policies.filter((pl.col("symbol") == symbol) & (pl.col("horizon") == h)
                                        & (pl.col("offset_id") == offset) & (pl.col("scenario") == scenario))
                ep = episodes.filter((pl.col("symbol") == symbol) & (pl.col("horizon") == h)
                                     & (pl.col("offset_id") == offset) & (pl.col("scenario") == scenario)
                                     & (pl.col("policy") == "trees_raw")).sort("start_index")
                starts = ep["start_index"].to_numpy()
                require(len(starts) > 0 and (np.diff(starts) == h).all(), "Original span has gaps/overlaps")
                start, stop = int(starts[0]), int(starts[-1]) + h
                require(str(bank.dates[start].astype("datetime64[D]")) == row["first_date"]
                        and str(bank.dates[stop - 1].astype("datetime64[D]")) == row["last_date"],
                        "Schedule date mismatch")
                first = (dt.date.fromisoformat(spec["evaluation_start"])
                         + dt.timedelta(days=spec["frozen_offsets"][h][offset]))
                require(first.isoformat() == row["first_date"], "Offset schedule changed")
                selectors = {name: group.filter(pl.col("policy") == name).row(0, named=True) for name in SELECTORS}
                cases.append(dict(symbol=symbol, horizon=h, offset_id=offset, offset_days=row["offset_days"],
                                  scenario=scenario, first_date=row["first_date"], last_date=row["last_date"],
                                  start=start, stop=stop, costs=spec["cost_scenarios"][scenario], selectors=selectors,
                                  continuous_hold=row))
    require(set(assets) == {"BTC", "ETH", "LTC", "BCH", "ETC", "XLM", "LINK"}, "Expected all seven assets")
    require(len(cases) == 7 * 15 * 3, "Expected all 15 schedules and three scenarios per asset")
    return assets, sorted(cases, key=lambda r: (r["symbol"], r["horizon"], r["offset_id"], r["scenario"])), pins


def freeze(out):
    assets, cases, pins = load_cases()  # Existing outcomes are already exposed; no NEW control scored here.
    pins += [Path(__file__), ROOT / "test/test_router_simple_controls.py",
             RESOURCE / "data_inventory.json", RESOURCE / "data_inventory.txt",
             *[RESOURCE / n for n in ("cash_baseline_plan.yml", "cash_baseline_results.csv",
                                      "cash_baseline_summary.json", "cash_baseline_verification.json")]]
    plan = dict(study="predeclared_simple_controls_challenge", frozen_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                prior_exposure=("All price histories and routing results were already inspected. LINK motivated "
                                "this post-hoc diagnostic; no fresh alpha/holdout claim."),
                controls=[dict(name=name, kind=kind, parameter=param) for name, kind, param in CONTROLS],
                selectors=list(SELECTORS), assets=list(assets), schedules_per_asset=15,
                cost_scenarios=["base", "lower", "stress"],
                execution={"cash": "Non-interest-bearing cash, no borrowing/shorting.",
                           "spans": ("Exact saved first-open/final-close spans. Controls continuous "
                                     "across original episode boundaries."),
                           "initial": ("Fraction is a fee-inclusive initial asset-sleeve budget; never rebalance. "
                                       "0/1 alias cash/buy_hold."),
                           "periodic": ("First span open then UTC Mondays / first calendar day of month. "
                                        "Target raw-open asset weight AFTER all fees/slippage."),
                           "buy_delta": "raw_notional=(w*equity-current_asset)/(1+w*((1+slip)*(1+fee)-1))",
                           "sell_delta": "raw_notional=(current_asset-w*equity)/(1-w*(1-(1-slip)*(1-fee)))",
                           "dust": ("Skip only if abs(w*equity-current_asset)<=1e-12*equity, "
                                    "avoiding numerical ghost trades."),
                           "sma": "At OPEN i use close[i-1]>full trailing SMA_p at i-1; missing warmup/equality -> cash.",
                           "costs": ("Adverse fill prices on both directions; fees on actual traded quote notional only. "
                                     "Liquidate actual inventory once at terminal close."),
                           "drawdown": ("Original open/close convention: OPEN before/after fills, CLOSE before/after "
                                        "terminal liquidation; initial peak1. H/L validate candles only; "
                                        "intraday extremes are NOT marked."),
                           "route_accounting": ("Original routing retains episode-end forced liquidations. "
                                                "Original outcomes preserved, not rerun/reselected.")},
                comparisons={"pareto": ("Control final equity >= router AND drawdown <= router, at least one strict; "
                                        "tolerance 1e-10 scaled for equity and absolute for DD."),
                             "strict_both": "Also report strictly higher equity AND strictly lower drawdown.",
                             "paired": ("router-control log(final_equity), DD fraction, "
                                        "utility log(final_equity)-0.5*DD fraction."),
                             "scope": ("ALL seven assets x15 schedules x3 costs x14 controls x2 selectors; "
                                       "no favorable subset selection.")},
                limitations=["Overlapping schedules and correlated assets are sensitivity cases, not independent.",
                             "A fixed diagnostic family is not an adopted policy. No live orders/publication.",
                             "Open/close marks omit intrabar drawdown; fee scenarios are not historical account fees."],
                source_hashes={str(p.resolve()): sha(p) for p in sorted(set(pins))},
                versions=dict(numpy=np.__version__, polars=pl.__version__),
                case_spans=[{k: r[k] for k in SPAN_KEYS} for r in cases])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", plan)
    print(json.dumps(dict(status="frozen_before_new_scoring", assets=len(assets), cases=len(cases),
                          controls=len(CONTROLS),
                          plan_sha256=sha(out / "plan.json"))))


def verify_pins(plan):
    for path, digest in plan["source_hashes"].items():
        require(sha(path) == digest, f"Frozen input/source changed: {path}")


def analyze(assets, cases, out, previous):
    control_rows, comparison_rows, routing_rows, dominance_rows, parity_errors = [], [], [], [], []
    prior = {(r["symbol"], r["horizon"], r["offset_id"], r["scenario"], r["initial_asset_fraction"], r["selector"]): r
             for r in previous.to_dicts()}
    for case in cases:
        symbol, start, stop = case["symbol"], case["start"], case["stop"]
        common = {k: case[k] for k in SPAN_KEYS[:7]}
        common.update(days=stop - start, fee=case["costs"]["fee"], slip=case["costs"]["slip"])
        outcomes, paths = [], []
        for name, kind, parameter in CONTROLS:
            stats, points = replay(assets[symbol], kind, parameter, start, stop, **case["costs"])
            row = dict(**common, control=name, kind=kind, parameter=float(parameter),
                       **{metric: float(stats[i]) for i, metric in enumerate(METRICS)})
            row.update(net_return_pct=(row["final_equity"] - 1) * 100, max_drawdown_pct=row["max_drawdown"] * 100,
                       log_equity=float(np.log(row["final_equity"])),
                       utility=float(np.log(row["final_equity"]) - .5 * row["max_drawdown"]))
            control_rows.append(row)
            outcomes.append(row)
            paths.append(points)
            if kind == "initial":
                for selector in SELECTORS:
                    old = prior[symbol, case["horizon"], case["offset_id"], case["scenario"], parameter, selector]
                    error = max(abs(row["net_return_pct"] - old["control_return_pct"]),
                                abs(row["max_drawdown_pct"] - old["control_max_drawdown_pct"]))
                    require(np.allclose([row["net_return_pct"], row["max_drawdown_pct"]],
                                        [old["control_return_pct"], old["control_max_drawdown_pct"]],
                                        atol=1e-8, rtol=1e-10),
                            "Previous INITIAL-allocation controls do not reproduce")
                    parity_errors.append(error)
        filename = f"{symbol}_h{case['horizon']}_o{case['offset_id']}_{case['scenario']}.npz"
        np.savez_compressed(out / "paths" / filename, equity_points=np.array(paths),
                            controls=np.array([r["control"] for r in outcomes]),
                            dates=assets[symbol]["date"].to_numpy()[start:stop])
        for selector in SELECTORS:
            original = case["selectors"][selector]
            equity, dd = original["final_equity"], original["max_drawdown_pct"] / 100
            routing_rows.append(dict(**common, selector=selector, final_equity=equity,
                                     max_drawdown=dd, log_equity=float(np.log(equity)),
                                     utility=float(np.log(equity) - .5 * dd)))
            dominates, strict = [], []
            for control in outcomes:
                difference = paired(equity, dd, control["final_equity"], control["max_drawdown"])
                comparison_rows.append(dict(**common, selector=selector, control=control["control"],
                                            router_final_equity=equity, control_final_equity=control["final_equity"],
                                            router_max_drawdown=dd, control_max_drawdown=control["max_drawdown"],
                                            **difference))
                if difference["control_pareto_dominates_router"]:
                    dominates.append(control["control"])
                if difference["control_strictly_better_both"]:
                    strict.append(control["control"])
            dominance_rows.append(dict(**common, selector=selector, router_final_equity=equity, router_max_drawdown=dd,
                                       control_count=len(outcomes), dominated_by_any_control=bool(dominates),
                                       strictly_dominated_both=bool(strict),
                                       dominating_controls_json=json.dumps(dominates),
                                       strictly_better_controls_json=json.dumps(strict)))
    return (pl.DataFrame(control_rows), pl.DataFrame(comparison_rows), pl.DataFrame(routing_rows),
            pl.DataFrame(dominance_rows), parity_errors)


def run(out):
    plan = json.loads((out / "plan.json").read_text())
    verify_pins(plan)
    assets, cases, _ = load_cases()
    current_spans = [{k: r[k] for k in SPAN_KEYS} for r in cases]
    require(current_spans == plan["case_spans"], "Frozen spans changed")
    started = dict(at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), plan_sha256=sha(out / "plan.json"))
    write_json(out / "RUN_STARTED.json", started)
    (out / "paths").mkdir()
    # Synthetic warmup is outside timed scoring and cannot affect fixed control parameters.
    _ledger(np.ones(3) * 100, np.ones(3) * 100, np.ones(3) * .5, np.ones(3, bool), 1, 3, -1., .006, .0002)
    began, cpu = time.perf_counter(), time.process_time()
    previous = pl.read_csv(RESOURCE / "cash_baseline_results.csv")
    controls, comparisons, routing, dominance, errors = analyze(assets, cases, out, previous)
    for filename, frame in (("control_outcomes.csv", controls), ("paired_comparisons.csv", comparisons),
                            ("routing_outcomes.csv", routing), ("schedule_dominance.csv", dominance),
                            ("link_control_outcomes.csv", controls.filter(pl.col("symbol") == "LINK")),
                            ("link_schedule_dominance.csv", dominance.filter(pl.col("symbol") == "LINK"))):
        frame.write_csv(out / filename)
    counts = dominance.group_by("symbol", "scenario", "selector").agg(
        pl.len().alias("overlapping_schedules"), pl.col("dominated_by_any_control").sum().alias("dominated_schedules"),
        pl.col("strictly_dominated_both").sum().alias("strict_both_dominated_schedules")
    ).sort("symbol", "scenario", "selector")
    counts.write_csv(out / "dominance_counts.csv")
    primary = dominance.filter((pl.col("symbol") == "LINK") & (pl.col("horizon") == 60)
                               & (pl.col("offset_id") == 0) & (pl.col("scenario") == "base"))
    verify_pins(plan)
    summary = dict(status="completed_frozen_diagnostic", plan_sha256=sha(out / "plan.json"),
                   control_family_size=len(CONTROLS), assets=list(assets), case_spans=len(cases),
                   control_outcomes=len(controls), paired_comparisons=len(comparisons),
                   prior_initial_allocation_comparisons=len(errors), max_prior_initial_error=max(errors),
                   LINK_primary_60_offset0_base=primary.to_dicts(),
                   LINK_all_schedule_counts=counts.filter(pl.col("symbol") == "LINK").to_dicts(),
                   drawdown_marks=("OPEN before/after fills, CLOSE before/after terminal liquidation; "
                                   "no daily high/low extremes"),
                   wall_seconds=time.perf_counter() - began, cpu_seconds=time.process_time() - cpu,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   interpretation=("Diagnostic control challenge on previously seen history. "
                                   "Pareto survival is not alpha; overlapping schedules are not independent."),
                   frozen_inputs_unchanged=True)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=archive_root() / "reports/usable_research_20261024/simple_controls")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    freeze(args.out) if args.freeze else run(args.out)


if __name__ == "__main__":
    main()
