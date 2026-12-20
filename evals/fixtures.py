"""Deterministic, seeded OHLCV fixtures and golden strategies for offline evals."""

from __future__ import annotations

import datetime as dt
import hashlib
from typing import Any

import numpy as np
import polars as pl

BASE_START = dt.datetime(2025, 1, 1, 0, 0, 0)


def make_ohlcv(
    prices: np.ndarray | list[float],
    *,
    freq_minutes: int = 1,
    seed: int = 42,
    start: dt.datetime = BASE_START,
    volume_base: float = 100.0,
) -> pl.DataFrame:
    """Build a deterministic synthetic OHLCV Polars DataFrame from a close array."""
    rng = np.random.default_rng(seed)
    close = np.asarray(prices, dtype=np.float64)
    n = len(close)
    dates = [start + dt.timedelta(minutes=freq_minutes * i) for i in range(n)]
    if n == 0:
        return pl.DataFrame(
            schema={
                "date": pl.Datetime,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )

    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(close) * 0.002 + 0.01
    high = np.maximum(open_, close) + spread * (0.5 + 0.5 * rng.random(n))
    low = np.maximum(1e-6, np.minimum(open_, close) - spread * (0.5 + 0.5 * rng.random(n)))
    volume = volume_base + 50.0 * rng.random(n)
    return pl.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def hash_actions(actions: list[str]) -> str:
    """Stable SHA-256 digest of a bar-by-bar action sequence."""
    payload = ",".join(str(a) for a in actions).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_float_series(values: np.ndarray, decimals: int = 6) -> str:
    """Stable SHA-256 digest of a rounded float series."""
    formatted = ",".join(f"{float(v):.{decimals}f}" for v in values)
    return hashlib.sha256(formatted.encode("utf-8")).hexdigest()


def golden_cases() -> dict[str, dict[str, Any]]:
    """Return the canonical golden strategy fixtures (backtest config + Polars df)."""
    # 1. Trend-following SMA crossover on a 240-bar 1m oscillating uptrend
    t1 = np.arange(240, dtype=np.float64)
    p1 = 100.0 + 15.0 * np.sin(t1 / 14.0) + 0.08 * t1
    df1 = make_ohlcv(p1, freq_minutes=1, seed=101)
    bt1 = {
        "freq": "1Min",
        "base_balance": 1000.0,
        "comission": 0.001,
        "exit_on_end": True,
        "datapoints": [
            {"name": "sma_fast", "transformer": "sma", "args": [5]},
            {"name": "sma_slow", "transformer": "sma", "args": [15]},
        ],
        "enter": [["sma_fast", ">", "sma_slow"]],
        "exit": [["sma_fast", "<", "sma_slow"]],
        "rules": [["equity_final", ">", 0]],
    }

    # 2. Mean-reversion RSI + trailing stop loss on a 300-bar 5m series
    t2 = np.arange(300, dtype=np.float64)
    p2 = 200.0 + 35.0 * np.sin(t2 / 5.0) + 12.0 * np.cos(t2 / 13.0)
    df2 = make_ohlcv(p2, freq_minutes=5, seed=202)
    bt2 = {
        "freq": "5Min",
        "base_balance": 10000.0,
        "comission": 0.002,
        "exit_on_end": True,
        "datapoints": [
            {"name": "rsi_14", "transformer": "rsi", "args": [14]},
            {"name": "ema_10", "transformer": "ema", "args": [10]},
        ],
        "enter": [["rsi_14", "<", 40], ["close", "<", "ema_10"]],
        "exit": [["rsi_14", ">", 60]],
        "rules": [["num_of_enter_signals", ">", 0]],
    }

    # 3. Momentum ZLEMA with consecutive-bar lookback confirmation (250 bars, 15m)
    rng3 = np.random.default_rng(303)
    t3 = np.arange(250, dtype=np.float64)
    drift = np.where(t3 < 125, 0.0018, -0.0008)
    noise = rng3.normal(0.0, 0.004, size=250)
    wave = 0.012 * np.sin(t3 / 11.0)
    p3 = 500.0 * np.exp(np.cumsum(drift + noise) + wave)
    df3 = make_ohlcv(p3, freq_minutes=15, seed=303)
    bt3 = {
        "freq": "15Min",
        "base_balance": 5000.0,
        "comission": 0.0005,
        "exit_on_end": False,
        "datapoints": [
            {"name": "zlema_fast", "transformer": "zlema", "args": [9]},
            {"name": "zlema_slow", "transformer": "zlema", "args": [21]},
        ],
        "enter": [["zlema_fast", ">", "zlema_slow", 2]],
        "exit": [["zlema_fast", "<", "zlema_slow", 2]],
        "rules": [["num_of_enter_signals", ">", 0], ["total_tics", ">=", 250]],
    }

    return {
        "sma_crossover_golden": {"backtest": bt1, "df": df1},
        "rsi_mean_revert_golden": {"backtest": bt2, "df": df2},
        "zlema_momentum_golden": {"backtest": bt3, "df": df3},
    }


def extract_golden_snapshot(res: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic summary metrics and curve digests from a run_backtest result."""
    summary = res["summary"]
    df = res["df"]
    eq = df["adj_account_value"].to_numpy().astype(np.float64)
    actions = df["action"].to_list()
    n = len(eq)
    checkpoints = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    return {
        "total_tics": int(summary["total_tics"]),
        "num_trades": int(summary["num_trades"]),
        "num_of_enter_signals": int(summary["num_of_enter_signals"]),
        "num_of_exit_signals": int(summary["num_of_exit_signals"]),
        "num_of_hold_signals": int(summary["num_of_hold_signals"]),
        "equity_final": float(summary["equity_final"]),
        "equity_peak": float(summary["equity_peak"]),
        "max_drawdown": float(summary["max_drawdown"]),
        "return_perc": float(summary["return_perc"]),
        "buy_and_hold_perc": float(summary["buy_and_hold_perc"]),
        "total_fees": float(summary["total_fees"]),
        "win_perc": float(summary["win_perc"]),
        "loss_perc": float(summary["loss_perc"]),
        "sharpe_ratio": float(summary["sharpe_ratio"]),
        "rules_all": bool(summary["rules"]["all"]),
        "trade_df_height": int(res["trade_df"].height),
        "action_sha256": hash_actions(actions),
        "equity_curve_sha256": hash_float_series(eq, decimals=6),
        "equity_checkpoints": {str(i): round(float(eq[i]), 6) for i in checkpoints},
    }
