#!/usr/bin/env python
"""Generate 100 YAML strategies per asset and benchmark complete backtests.

Use POLARS_MAX_THREADS=1 when comparing worker counts to avoid nested thread
pools. Process workers use spawn, load candles once, and return full summaries
without sending simulation frames over IPC. No network requests are made.

Example:
    POLARS_MAX_THREADS=1 python scripts/bench_backtest_batch.py \
        --data "$(ft archive-path)/benchmarks/batch_100_20261024/BTC-1Min.parquet" \
        --out "$(ft archive-path)/reports/batch_100_20261024/process_8" --mode process --workers 8

For multiple assets, pass --data a directory containing SYMBOL.parquet files.
Ten input files produce 1,000 strategy/asset backtests.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numba
import numpy as np
import polars as pl
import yaml

from fast_trade.run_backtest import prepare_new_backtest, run_backtest
from fast_trade.validate_backtest import validate_backtest


_CANDLES = {}


def generate_strategies(symbol: str, exchange: str, freq: str) -> list[dict]:
    """Four families, each with a deterministic 5 by 5 parameter grid."""
    strategies = []
    for family in ("ema_cross", "sma_cross", "rsi_reversion", "bollinger_reversion"):
        for i in range(5):
            for j in range(5):
                strategy = {
                    "name": f"{len(strategies) + 1:03d}_{family}_{i}_{j}",
                    "symbol": symbol,
                    "exchange": exchange,
                    "freq": freq,
                    "base_balance": 1000.0,
                    "comission": 0.001,
                    "exit_on_end": True,
                    "trailing_stop_loss": 0.0,
                    "lot_size": 1.0,
                    "rules": [],
                }
                if family in ("ema_cross", "sma_cross"):
                    transformer = family[:3]
                    strategy["datapoints"] = [
                        {"name": "fast", "transformer": transformer, "args": [5 + 4 * i]},
                        {"name": "slow", "transformer": transformer, "args": [30 + 20 * j]},
                    ]
                    strategy["enter"] = [["fast", ">", "slow"]]
                    strategy["exit"] = [["fast", "<", "slow"]]
                elif family == "rsi_reversion":
                    strategy["datapoints"] = [
                        {"name": "rsi", "transformer": "rsi", "args": [7 + 7 * i]},
                    ]
                    strategy["enter"] = [["rsi", "<", 20 + 5 * j]]
                    strategy["exit"] = [["rsi", ">", 80 - 5 * j]]
                else:
                    strategy["datapoints"] = [
                        {
                            "name": "bands", "transformer": "bbands",
                            # BBANDS(period, MA, column, std_multiplier).
                            "args": [10 + 10 * i, None, "close", 1.0 + 0.5 * j],
                        },
                    ]
                    strategy["enter"] = [["close", "<", "bands_bbands_bb_lower"]]
                    strategy["exit"] = [["close", ">", "bands_bbands_bb_middle"]]
                errors = validate_backtest(prepare_new_backtest(strategy))
                if errors["has_error"]:
                    raise ValueError(errors)
                strategies.append(strategy)
    return strategies


def _initialize(data_paths: dict[str, str]):
    global _CANDLES
    _CANDLES = {symbol: pl.read_parquet(path) for symbol, path in data_paths.items()}
    if any(frame.is_empty() for frame in _CANDLES.values()):
        raise ValueError("Input candles must not be empty")


def _run_one(strategy: dict) -> dict:
    # Every trial includes chart preparation, indicators, actions, account
    # simulation, validation, trade-log construction, and all summary metrics.
    return run_backtest(strategy, _CANDLES[strategy["symbol"]], summary=True)["summary"]


def result_digest(summaries: list[dict]) -> str:
    """Check every result field except its inherently variable elapsed time."""
    values = [{k: v for k, v in summary.items() if k != "test_duration"} for summary in summaries]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def build_workload(data: Path, symbol: str, exchange: str, freq: str) -> tuple[dict[str, str], list[dict]]:
    """Pair every generated strategy with its own asset's local data."""
    if data.is_dir():
        data_paths = {path.stem: str(path) for path in sorted(data.glob("*.parquet"))}
    else:
        data_paths = {symbol: str(data)}
    if not data_paths:
        raise ValueError("No SYMBOL.parquet input files found")
    strategies = []
    for symbol in data_paths:
        variations = generate_strategies(symbol, exchange, freq)
        if len(data_paths) > 1:
            for strategy in variations:
                strategy["name"] = f"{symbol}_{strategy['name']}"
        strategies.extend(variations)
    return data_paths, strategies


def run_benchmark(args) -> dict:
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    data_paths, strategies = build_workload(args.data, args.symbol, args.exchange, args.freq)
    strategy_dir = args.strategies or output / "strategies"
    strategy_dir.mkdir(parents=True, exist_ok=True)
    for strategy in strategies:
        (strategy_dir / f"{strategy['name']}.yml").write_text(yaml.safe_dump(strategy, sort_keys=False))

    t0 = time.perf_counter()
    _initialize(data_paths)
    load_seconds = time.perf_counter() - t0

    # Capture JIT/cache initialization separately. Do not drop full summaries
    # or disable checks to improve the benchmark numbers.
    jit_warmup_seconds = 0.0
    if args.mode != "process":
        t0 = time.perf_counter()
        _run_one(strategies[0])
        jit_warmup_seconds = time.perf_counter() - t0
    # Spawned processes initialize their own kernels inside first_batch_seconds;
    # warming the parent would add an unused simulation and JIT initialization.

    pool = None
    t0 = time.perf_counter()
    if args.mode == "thread":
        pool = ThreadPoolExecutor(max_workers=args.workers)
    elif args.mode == "process":
        pool = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_initialize,
            initargs=(data_paths,),
        )

    def batch():
        return list(map(_run_one, strategies)) if pool is None else list(pool.map(_run_one, strategies))

    try:
        summaries = batch()
        first_batch_seconds = time.perf_counter() - t0
        digest = result_digest(summaries)
        seconds = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            summaries = batch()
            seconds.append(time.perf_counter() - t0)
            if result_digest(summaries) != digest:
                raise AssertionError("Backtest results changed between identical trials")
    finally:
        if pool is not None:
            pool.shutdown()

    bars_by_asset = {symbol: frame.height for symbol, frame in _CANDLES.items()}
    data_hashes = {symbol: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                   for symbol, path in data_paths.items()}
    timing = {
        "mode": args.mode,
        "workers": 1 if args.mode == "sequential" else args.workers,
        "polars_threads": pl.thread_pool_size(),
        "strategies": len(strategies),
        "assets": list(data_paths),
        "strategies_per_asset": 100,
        "bars_by_asset": bars_by_asset,
        "bars_per_strategy": next(iter(bars_by_asset.values())) if len(set(bars_by_asset.values())) == 1 else None,
        "total_bar_evaluations": sum(bars_by_asset[s["symbol"]] for s in strategies),
        "data_load_seconds": load_seconds,
        "jit_warmup_seconds": jit_warmup_seconds,
        "first_batch_seconds": first_batch_seconds,
        "first_batch_including_data_and_jit_seconds": load_seconds + jit_warmup_seconds + first_batch_seconds,
        "warm_batch_seconds": seconds,
        "warm_median_seconds": statistics.median(seconds),
        "backtests_per_second": len(strategies) / statistics.median(seconds),
        "summary_sha256_excluding_duration": digest,
        "all_repeats_match": True,
        "complete_summaries": True,
        "data_sha256": next(iter(data_hashes.values())) if len(data_hashes) == 1 else data_hashes,
        "versions": {
            "python": platform.python_version(), "polars": pl.__version__,
            "numpy": np.__version__, "numba": numba.__version__,
        },
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "logical_cpus": os.cpu_count(),
    }
    (output / "timing.json").write_text(json.dumps(timing, indent=2))
    (output / "summaries.yml").write_text(yaml.safe_dump(summaries, sort_keys=False))
    ranking = pl.DataFrame([{
        "name": s["strategy"]["name"], "symbol": s["strategy"]["symbol"], "return_perc": s["return_perc"],
        "num_trades": s["num_trades"], "equity_final": s["equity_final"],
        "max_drawdown_pct": s["drawdown_metrics"]["max_drawdown_pct"],
        "total_fees": s["total_fees"],
    } for s in summaries]).sort("return_perc", descending=True)
    ranking.write_csv(output / "ranking.csv")
    ranking.write_parquet(output / "ranking.parquet")
    print(json.dumps(timing), flush=True)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="OHLCV parquet with a date column, or a directory of SYMBOL.parquet files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategies", type=Path, help="Directory for generated YAML strategies (100 per asset)")
    parser.add_argument("--mode", choices=["sequential", "thread", "process"], default="sequential")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--exchange", default="hyperliquid")
    parser.add_argument("--freq", default="1Min")
    args = parser.parse_args()
    if args.repeat < 1 or args.workers < 1:
        parser.error("--repeat and --workers must be positive")
    run_benchmark(args)


if __name__ == "__main__":
    main()
