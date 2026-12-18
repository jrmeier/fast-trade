import datetime
import json
import os
from typing import Dict, List, Optional, Tuple, Union

from fast_trade.paths import archive_root
import polars as pl


def _atomic_write_parquet(df: pl.DataFrame, path: str) -> None:
    tmp_path = path + ".tmp"
    df.write_parquet(tmp_path)
    os.replace(tmp_path, path)


def _safe_read_parquet(path: str) -> Optional[pl.DataFrame]:
    try:
        return pl.read_parquet(path)
    except Exception:
        return None


def portfolio_paths(name: str, archive_path: Optional[str] = None) -> Dict[str, str]:
    base_root = archive_path or str(archive_root())
    base = os.path.join(base_root, "portfolio", name)
    os.makedirs(base, exist_ok=True)
    return {
        "base": base,
        "state": os.path.join(base, "state.json"),
        "trades": os.path.join(base, "trades.parquet"),
        "log": os.path.join(base, "portfolio.jsonl"),
        "pid": os.path.join(base, "runner.pid"),
    }


def load_state(path: str, default_state: dict) -> dict:
    if not os.path.exists(path):
        return default_state
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default_state


def save_state(path: str, state: dict) -> None:
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
    except Exception:
        pass


def append_log(path: str, record: Union[str, dict]) -> None:
    try:
        if isinstance(record, str):
            record = {"ts": datetime.datetime.utcnow().isoformat(), "message": record}
        elif isinstance(record, dict):
            record = dict(record)
            record.setdefault("ts", datetime.datetime.utcnow().isoformat())
        else:
            record = {"ts": datetime.datetime.utcnow().isoformat(), "message": str(record)}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def append_trades(trades_path: str, rows: List[dict]) -> None:
    if not rows:
        return
    df = pl.DataFrame(rows)
    if os.path.exists(trades_path):
        existing = _safe_read_parquet(trades_path)
        if existing is None:
            merged = df
        else:
            merged = pl.concat([existing, df], how="diagonal_relaxed")
        _atomic_write_parquet(merged, trades_path)
    else:
        _atomic_write_parquet(df, trades_path)


def apply_action(
    state: dict,
    action: str,
    price: float,
    lot_size_perc: float,
    max_lot_size: float,
) -> Tuple[dict, Optional[dict], str]:
    cash_bal = float(state.get("cash", 0.0))
    position_qty = float(state.get("position_qty", 0.0))
    avg_price = float(state.get("avg_price", 0.0))

    executed = None
    action_out = action

    if action in ["e", "ae"] and position_qty <= 0.0 and price > 0:
        notional = cash_bal * lot_size_perc
        if max_lot_size > 0:
            notional = min(notional, max_lot_size)
        qty = notional / price if price else 0.0
        if qty > 0:
            cash_bal -= qty * price
            position_qty = qty
            avg_price = price
            executed = {"side": "BUY", "qty": qty, "price": price, "notional": qty * price}
        else:
            action_out = "h"
    elif action in ["x", "ax", "tsl"] and position_qty > 0.0 and price > 0:
        cash_bal += position_qty * price
        executed = {"side": "SELL", "qty": position_qty, "price": price, "notional": position_qty * price}
        position_qty = 0.0
        avg_price = 0.0
    else:
        action_out = "h"

    equity = cash_bal + position_qty * price
    state = {**state}
    state["cash"] = round(cash_bal, 8)
    state["position_qty"] = round(position_qty, 8)
    state["avg_price"] = round(avg_price, 8)
    state["equity"] = round(equity, 8)

    return state, executed, action_out
