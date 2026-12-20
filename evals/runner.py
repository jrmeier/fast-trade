"""Runnable offline evaluation suite for fast-trade.

Executes golden strategy backtest fixtures, causality/lookahead-bias checks,
determinism checks (including Numba vs Python fallback equivalence), edge-case
stress tests, Polars-only invariants, and a lightweight performance regression
gate. Emits a machine-readable JSON scorecard and a clear console summary.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import statistics
import sys
import time
from unittest.mock import patch
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

from evals.fixtures import extract_golden_snapshot, golden_cases, make_ohlcv
from fast_trade.run_backtest import MissingData, run_backtest

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_EXPECTED_PATH = Path(__file__).resolve().parent / "golden_expected.json"
DEFAULT_SCORECARD_PATH = REPO_ROOT / ".cache" / "evals" / "offline-scorecard.json"

FLOAT_ATOL = 1e-6
PERF_BUDGET_MS = 1000.0


@dataclass
class EvalResult:
    name: str
    category: str
    passed: bool
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _load_golden_expected() -> dict[str, Any]:
    with GOLDEN_EXPECTED_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _check_golden_case(case_name: str) -> dict[str, Any]:
    expected_all = _load_golden_expected()
    if case_name not in expected_all:
        raise AssertionError(f"Missing golden expected entry for {case_name}")
    expected = expected_all[case_name]
    case = golden_cases()[case_name]

    res = run_backtest(case["backtest"], df=case["df"])
    actual = extract_golden_snapshot(res)

    exact_int_or_str_keys = [
        "total_tics",
        "num_trades",
        "num_of_enter_signals",
        "num_of_exit_signals",
        "num_of_hold_signals",
        "rules_all",
        "trade_df_height",
        "action_sha256",
        "equity_curve_sha256",
    ]
    for key in exact_int_or_str_keys:
        if actual[key] != expected[key]:
            raise AssertionError(
                f"{case_name}: mismatch on {key}: actual={actual[key]!r} != expected={expected[key]!r}"
            )

    float_keys = [
        "equity_final",
        "equity_peak",
        "max_drawdown",
        "return_perc",
        "buy_and_hold_perc",
        "total_fees",
        "win_perc",
        "loss_perc",
        "sharpe_ratio",
    ]
    for key in float_keys:
        if not math.isclose(actual[key], expected[key], rel_tol=0.0, abs_tol=FLOAT_ATOL):
            raise AssertionError(
                f"{case_name}: float drift on {key}: actual={actual[key]} != expected={expected[key]}"
            )

    for idx_str, exp_val in expected["equity_checkpoints"].items():
        act_val = actual["equity_checkpoints"][idx_str]
        if not math.isclose(act_val, exp_val, rel_tol=0.0, abs_tol=FLOAT_ATOL):
            raise AssertionError(
                f"{case_name}: equity checkpoint[{idx_str}] drift: actual={act_val} != expected={exp_val}"
            )

    # Quantitative accounting invariants
    eq = res["df"]["adj_account_value"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(eq)):
        raise AssertionError(f"{case_name}: non-finite values in adj_account_value")
    if actual["equity_peak"] + 1e-6 < actual["equity_final"]:
        raise AssertionError(f"{case_name}: equity_peak < equity_final")
    if actual["equity_final"] + 1e-6 < actual["max_drawdown"]:
        raise AssertionError(f"{case_name}: equity_final < max_drawdown")
    if actual["total_fees"] < 0.0:
        raise AssertionError(f"{case_name}: negative total_fees={actual['total_fees']}")

    return {
        "num_trades": actual["num_trades"],
        "equity_final": actual["equity_final"],
        "return_perc": actual["return_perc"],
        "sharpe_ratio": actual["sharpe_ratio"],
    }


def eval_golden_sma_crossover() -> dict[str, Any]:
    return _check_golden_case("sma_crossover_golden")


def eval_golden_rsi_mean_revert() -> dict[str, Any]:
    return _check_golden_case("rsi_mean_revert_golden")


def eval_golden_zlema_momentum() -> dict[str, Any]:
    return _check_golden_case("zlema_momentum_golden")


def eval_causality_no_lookahead() -> dict[str, Any]:
    """Verify truncating or radically perturbing future bars never changes past outputs."""
    t = np.arange(200, dtype=np.float64)
    prices = 100.0 + 18.0 * np.sin(t / 12.0) + 0.1 * t
    df_full = make_ohlcv(prices, freq_minutes=1, seed=505)

    bt = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.001,
        "exit_on_end": False,
        "datapoints": [
            {"name": "sma_10", "transformer": "sma", "args": [10]},
            {"name": "ema_10", "transformer": "ema", "args": [10]},
            {"name": "zlema_10", "transformer": "zlema", "args": [10]},
            {"name": "rsi_14", "transformer": "rsi", "args": [14]},
            {"name": "atr_14", "transformer": "atr", "args": [14]},
            {"name": "rmax_10", "transformer": "rolling_max", "args": [10]},
            {"name": "rmin_10", "transformer": "rolling_min", "args": [10]},
            {"name": "bb", "transformer": "bbands", "args": [20]},
            {"name": "macd", "transformer": "macd", "args": []},
        ],
        "enter": [["ema_10", ">", "sma_10"]],
        "exit": [["ema_10", "<", "sma_10"]],
    }

    full_res = run_backtest(bt, df=df_full)
    full_df = full_res["df"]
    ind_prefixes = ("sma_10", "ema_10", "zlema_10", "rsi_14", "atr_14", "rmax_10", "rmin_10", "bb", "macd")
    ind_cols = [c for c in full_df.columns if any(c.startswith(p) for p in ind_prefixes)]

    cut_points = [80, 120, 160]
    for k in cut_points:
        # 1. Truncated future
        trunc_res = run_backtest(bt, df=df_full.slice(0, k))
        trunc_df = trunc_res["df"]

        # 2. Radically perturbed future (10x spike then 90% crash on bars [k:])
        perturbed_prices = prices.copy()
        perturbed_prices[k:] = np.where((np.arange(len(prices) - k) % 2) == 0, 1500.0, 10.0)
        df_pert = make_ohlcv(perturbed_prices, freq_minutes=1, seed=505)
        # Keep exact OHLCV on [0:k] identical to df_full
        df_pert = pl.concat([df_full.slice(0, k), df_pert.slice(k)])
        pert_res = run_backtest(bt, df=df_pert)
        pert_df = pert_res["df"].slice(0, k)

        for label, cand_df in (("truncated", trunc_df), ("future_perturbed", pert_df)):
            if full_df["action"].slice(0, k).to_list() != cand_df["action"].to_list():
                raise AssertionError(f"Lookahead detected ({label}) in action column at cut k={k}")
            for col in ("adj_account_value", "account_value", "in_trade", "fee"):
                a = full_df[col].slice(0, k).to_numpy().astype(np.float64)
                b = cand_df[col].to_numpy().astype(np.float64)
                if not np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True):
                    raise AssertionError(f"Lookahead detected ({label}) in {col} at cut k={k}")
            for col in ind_cols:
                a = full_df[col].slice(0, k).to_numpy().astype(np.float64)
                b = cand_df[col].to_numpy().astype(np.float64)
                if not np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True):
                    raise AssertionError(f"Lookahead detected ({label}) in indicator {col} at cut k={k}")

    return {
        "cut_points": cut_points,
        "indicators_checked": len(ind_cols),
        "modes": ["truncated", "future_perturbed"],
    }


def eval_determinism_repeated_runs() -> dict[str, Any]:
    """Verify repeated backtest executions produce bit-for-bit identical outputs."""
    iterations = 5
    checked = []
    for name, case in golden_cases().items():
        baseline = extract_golden_snapshot(run_backtest(case["backtest"], df=case["df"]))
        for run_idx in range(1, iterations):
            cand = extract_golden_snapshot(run_backtest(case["backtest"], df=case["df"]))
            if cand != baseline:
                raise AssertionError(
                    f"Non-deterministic output on {name} (iteration {run_idx}): {cand} != {baseline}"
                )
        checked.append(name)
    return {"strategies_checked": checked, "iterations_per_strategy": iterations}


def eval_determinism_numba_vs_python_callback() -> dict[str, Any]:
    """Verify Numba fast path and Python callback path produce identical results."""
    max_eq_diff = 0.0
    for name, case in golden_cases().items():
        res_numba = run_backtest(case["backtest"], df=case["df"], progress_callback=None)
        res_python = run_backtest(case["backtest"], df=case["df"], progress_callback=lambda _: None)

        if res_numba["df"]["action"].to_list() != res_python["df"]["action"].to_list():
            raise AssertionError(f"Action mismatch between Numba and Python callback on {name}")
        eq_a = res_numba["df"]["adj_account_value"].to_numpy().astype(np.float64)
        eq_b = res_python["df"]["adj_account_value"].to_numpy().astype(np.float64)
        diff = float(np.max(np.abs(eq_a - eq_b)))
        max_eq_diff = max(max_eq_diff, diff)
        if diff > 1e-12:
            raise AssertionError(f"Equity divergence ({diff}) between Numba and Python callback on {name}")
    return {"max_equity_diff": max_eq_diff}


def eval_edge_empty_dataframe() -> dict[str, Any]:
    """Verify empty DataFrame raises MissingData cleanly without network access."""
    empty_df = make_ohlcv([], freq_minutes=1)
    bt = {
        "freq": "1Min",
        "symbol": "OFFLINE_EMPTY",
        "exchange": "binanceus",
        "base_balance": 1000.0,
        "datapoints": [{"name": "sma5", "transformer": "sma", "args": [5]}],
        "enter": [["close", ">", "sma5"]],
        "exit": [["close", "<", "sma5"]],
    }
    with patch("fast_trade.run_backtest.get_kline", return_value=pl.DataFrame()):
        try:
            run_backtest(bt, df=empty_df)
        except MissingData:
            return {"raised": "MissingData", "offline_mocked_archive": True}
    raise AssertionError("Expected MissingData for empty DataFrame, but run_backtest succeeded")


def eval_edge_short_series() -> dict[str, Any]:
    """Verify series shorter than indicator lookback completes cleanly with zero trades."""
    df_short = make_ohlcv([100.0, 101.0, 102.0, 101.5, 103.0], freq_minutes=1, seed=11)
    bt = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.001,
        "exit_on_end": True,
        "datapoints": [{"name": "sma_30", "transformer": "sma", "args": [30]}],
        "enter": [["close", ">", "sma_30"]],
        "exit": [["close", "<", "sma_30"]],
    }
    res = run_backtest(bt, df=df_short)
    s = res["summary"]
    if s["num_of_enter_signals"] != 0 or s["num_of_exit_signals"] != 0:
        raise AssertionError(
            "Expected 0 enter/exit signals on short series, "
            f"got {s['num_of_enter_signals']}/{s['num_of_exit_signals']}"
        )
    if not math.isclose(s["equity_final"], 1000.0, abs_tol=1e-6):
        raise AssertionError(f"Expected equity_final=1000.0 on short series, got {s['equity_final']}")
    return {"bars": df_short.height, "equity_final": s["equity_final"]}


def eval_edge_constant_prices() -> dict[str, Any]:
    """Verify constant flat prices produce zero trades, zero return, and no division-by-zero."""
    df_const = make_ohlcv([100.0] * 100, freq_minutes=1, seed=12)
    bt = {
        "freq": "1Min",
        "base_balance": 2500.0,
        "comission": 0.001,
        "exit_on_end": True,
        "datapoints": [
            {"name": "sma_5", "transformer": "sma", "args": [5]},
            {"name": "sma_20", "transformer": "sma", "args": [20]},
        ],
        "enter": [["sma_5", ">", "sma_20"]],
        "exit": [["sma_5", "<", "sma_20"]],
    }
    res = run_backtest(bt, df=df_const)
    s = res["summary"]
    if s["num_of_enter_signals"] != 0 or not math.isclose(s["equity_final"], 2500.0, abs_tol=1e-6):
        raise AssertionError(f"Unexpected trades or equity drift on constant series: {s['equity_final']}")
    if not math.isclose(s["return_perc"], 0.0, abs_tol=1e-6):
        raise AssertionError(f"Expected return_perc=0.0 on constant series, got {s['return_perc']}")
    return {"equity_final": s["equity_final"], "return_perc": s["return_perc"]}


def eval_edge_zero_trade_strategy() -> dict[str, Any]:
    """Verify an impossible entry rule yields zero enters, zero fees, and unchanged equity."""
    t = np.arange(120, dtype=np.float64)
    df = make_ohlcv(100.0 + 10.0 * np.sin(t / 10.0), freq_minutes=1, seed=13)
    bt = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.002,
        "exit_on_end": False,
        "datapoints": [{"name": "sma_5", "transformer": "sma", "args": [5]}],
        "enter": [["close", ">", 1e9]],
        "exit": [["close", "<", 0]],
    }
    res = run_backtest(bt, df=df)
    s = res["summary"]
    if s["num_of_enter_signals"] != 0 or s["num_of_exit_signals"] != 0:
        raise AssertionError("Zero-trade strategy emitted enter/exit signals")
    if not math.isclose(s["total_fees"], 0.0, abs_tol=1e-9):
        raise AssertionError(f"Zero-trade strategy incurred fees: {s['total_fees']}")
    if not math.isclose(s["equity_final"], 1000.0, abs_tol=1e-6):
        raise AssertionError(f"Zero-trade strategy equity drifted: {s['equity_final']}")
    return {"equity_final": s["equity_final"], "total_fees": s["total_fees"]}


def eval_edge_nulls_and_nans() -> dict[str, Any]:
    """Verify interior NaN and Polars null values in close/volume do not crash or poison equity."""
    t = np.arange(160, dtype=np.float64)
    prices = 100.0 + 12.0 * np.sin(t / 10.0) + 0.05 * t
    bt = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.001,
        "exit_on_end": True,
        "datapoints": [
            {"name": "sma_5", "transformer": "sma", "args": [5]},
            {"name": "sma_15", "transformer": "sma", "args": [15]},
        ],
        "enter": [["sma_5", ">", "sma_15"]],
        "exit": [["sma_5", "<", "sma_15"]],
    }

    p_nan = prices.copy()
    p_nan[40] = np.nan
    df_nan = make_ohlcv(p_nan, freq_minutes=1, seed=14)
    res_nan = run_backtest(bt, df=df_nan)
    eq_nan = res_nan["df"]["adj_account_value"].to_numpy().astype(np.float64)
    bad_idx = np.where(~np.isfinite(eq_nan))[0].tolist()
    if any(i != 40 for i in bad_idx):
        raise AssertionError(f"NaN close at bar 40 propagated to other bars: {bad_idx}")
    if not math.isfinite(float(res_nan["summary"]["equity_final"])):
        raise AssertionError("NaN close produced non-finite equity_final")

    df_clean = make_ohlcv(prices, freq_minutes=1, seed=14)
    df_null = df_clean.with_columns(
        pl.when(pl.arange(0, pl.len()) == 40).then(None).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.arange(0, pl.len()) == 80).then(None).otherwise(pl.col("volume")).alias("volume"),
    )
    res_null = run_backtest(bt, df=df_null)
    eq_null = res_null["df"]["adj_account_value"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(eq_null)):
        raise AssertionError("Polars null poisoned adj_account_value with non-finite values")

    return {
        "nan_equity_final": res_nan["summary"]["equity_final"],
        "null_equity_final": res_null["summary"]["equity_final"],
    }


def eval_edge_high_volatility_trailing_stop() -> dict[str, Any]:
    """Verify extreme +/-35% single-bar jumps with trailing stop keep equity non-negative and finite."""
    rng = np.random.default_rng(999)
    n = 180
    shocks = rng.choice([-0.35, -0.15, -0.05, 0.05, 0.15, 0.35], size=n)
    prices = np.maximum(1.0, 100.0 * np.cumprod(1.0 + shocks * 0.4))
    df_hv = make_ohlcv(prices, freq_minutes=1, seed=999)
    bt = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.002,
        "trailing_stop_loss": 0.15,
        "exit_on_end": True,
        "datapoints": [
            {"name": "ema_5", "transformer": "ema", "args": [5]},
            {"name": "ema_12", "transformer": "ema", "args": [12]},
        ],
        "enter": [["ema_5", ">", "ema_12"]],
        "exit": [["ema_5", "<", "ema_12"]],
    }
    res = run_backtest(bt, df=df_hv)
    eq = res["df"]["adj_account_value"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(eq)):
        raise AssertionError("High-volatility run produced non-finite adj_account_value")
    if float(np.min(eq)) < 0.0:
        raise AssertionError(f"High-volatility run produced negative equity: {float(np.min(eq))}")
    tsl_count = int((res["df"]["action"] == "tsl").sum())
    if tsl_count == 0:
        raise AssertionError("Expected trailing_stop_loss ('tsl') to trigger under high volatility")
    return {
        "min_equity": round(float(np.min(eq)), 3),
        "equity_final": res["summary"]["equity_final"],
        "tsl_signals": tsl_count,
    }


def eval_invariant_polars_only_no_pandas() -> dict[str, Any]:
    """Verify pandas is never imported during fast-trade execution."""
    if "pandas" in sys.modules:
        raise AssertionError("pandas unexpectedly present in sys.modules")
    return {"polars_version": pl.__version__, "pandas_loaded": False}


def eval_perf_regression_10k_bars() -> dict[str, Any]:
    """Lightweight performance regression gate on a 10,000-bar synthetic 1m series."""
    rng = np.random.default_rng(7)
    n = 10_000
    returns = rng.normal(0.00005, 0.003, size=n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    df_10k = make_ohlcv(prices, freq_minutes=1, seed=7)
    bt = {
        "freq": "1Min",
        "base_balance": 10000.0,
        "comission": 0.001,
        "exit_on_end": True,
        "datapoints": [
            {"name": "sma_fast", "transformer": "sma", "args": [12]},
            {"name": "sma_slow", "transformer": "sma", "args": [36]},
            {"name": "rsi_14", "transformer": "rsi", "args": [14]},
        ],
        "enter": [["sma_fast", ">", "sma_slow"], ["rsi_14", "<", 65]],
        "exit": [["sma_fast", "<", "sma_slow"]],
    }

    # Warmup to exclude one-time Numba JIT compilation from steady-state measurement
    _ = run_backtest(bt, df=df_10k.slice(0, 200))

    timings_ms: list[float] = []
    last_trades = 0
    for _ in range(3):
        t0 = time.perf_counter()
        res = run_backtest(bt, df=df_10k)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        last_trades = int(res["summary"]["num_trades"])

    median_ms = statistics.median(timings_ms)
    bars_per_sec = round(n / (median_ms / 1000.0), 1)
    if median_ms > PERF_BUDGET_MS:
        raise AssertionError(
            f"10k-bar backtest exceeded perf budget: {median_ms:.2f}ms > {PERF_BUDGET_MS:.1f}ms"
        )
    return {
        "bars": n,
        "num_trades": last_trades,
        "runs_ms": [round(x, 2) for x in timings_ms],
        "median_ms": round(median_ms, 2),
        "budget_ms": PERF_BUDGET_MS,
        "bars_per_sec": bars_per_sec,
    }


EVAL_REGISTRY: list[tuple[str, str, Callable[[], dict[str, Any]]]] = [
    ("golden_sma_crossover", "golden", eval_golden_sma_crossover),
    ("golden_rsi_mean_revert", "golden", eval_golden_rsi_mean_revert),
    ("golden_zlema_momentum", "golden", eval_golden_zlema_momentum),
    ("causality_no_lookahead", "causality", eval_causality_no_lookahead),
    ("determinism_repeated_runs", "determinism", eval_determinism_repeated_runs),
    ("determinism_numba_vs_python_callback", "determinism", eval_determinism_numba_vs_python_callback),
    ("edge_empty_dataframe", "edge_cases", eval_edge_empty_dataframe),
    ("edge_short_series", "edge_cases", eval_edge_short_series),
    ("edge_constant_prices", "edge_cases", eval_edge_constant_prices),
    ("edge_zero_trade_strategy", "edge_cases", eval_edge_zero_trade_strategy),
    ("edge_nulls_and_nans", "edge_cases", eval_edge_nulls_and_nans),
    ("edge_high_volatility_trailing_stop", "edge_cases", eval_edge_high_volatility_trailing_stop),
    ("invariant_polars_only_no_pandas", "invariants", eval_invariant_polars_only_no_pandas),
    ("perf_regression_10k_bars", "performance", eval_perf_regression_10k_bars),
]


def run_all_evals(scorecard_path: Path | None = DEFAULT_SCORECARD_PATH) -> dict[str, Any]:
    """Run every registered offline eval, optionally writing the JSON scorecard."""
    suite_start = time.perf_counter()
    results: list[EvalResult] = []

    for name, category, fn in EVAL_REGISTRY:
        t0 = time.perf_counter()
        try:
            details = fn()
            elapsed = (time.perf_counter() - t0) * 1000.0
            results.append(
                EvalResult(
                    name=name,
                    category=category,
                    passed=True,
                    duration_ms=round(elapsed, 2),
                    details=details,
                )
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - t0) * 1000.0
            results.append(
                EvalResult(
                    name=name,
                    category=category,
                    passed=False,
                    duration_ms=round(elapsed, 2),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    total_ms = round((time.perf_counter() - suite_start) * 1000.0, 2)
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    scorecard = {
        "suite": "fast-trade-offline-evals",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "PASS" if passed == total else "FAIL",
        "passed": passed,
        "failed": total - passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "duration_ms": total_ms,
        "environment": {
            "python": platform.python_version(),
            "polars": pl.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "checks": [asdict(r) for r in results],
    }

    if scorecard_path is not None:
        scorecard_path.parent.mkdir(parents=True, exist_ok=True)
        with scorecard_path.open("w", encoding="utf-8") as handle:
            json.dump(scorecard, handle, indent=2)
            handle.write("\n")

    return scorecard


def print_scorecard(scorecard: dict[str, Any], scorecard_path: Path | None) -> None:
    """Print a compact, human-readable console summary."""
    print("=" * 72)
    print(f"fast-trade Offline Eval Scorecard — {scorecard['status']} ({scorecard['passed']}/{scorecard['total']})")
    print("=" * 72)
    for chk in scorecard["checks"]:
        mark = "PASS" if chk["passed"] else "FAIL"
        line = f"  [{mark}] {chk['category']:<11} {chk['name']:<38} {chk['duration_ms']:>7.2f} ms"
        if chk["error"]:
            line += f"  :: {chk['error']}"
        print(line)
    print("-" * 72)
    print(
        f"Summary: {scorecard['passed']}/{scorecard['total']} passed "
        f"({scorecard['pass_rate'] * 100:.1f}%) in {scorecard['duration_ms']:.2f} ms"
    )
    if scorecard_path is not None:
        print(f"Scorecard: {scorecard_path}")
    print("=" * 72)


def main() -> int:
    scorecard = run_all_evals(DEFAULT_SCORECARD_PATH)
    print_scorecard(scorecard, DEFAULT_SCORECARD_PATH)
    return 0 if scorecard["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
