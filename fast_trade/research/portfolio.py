"""Funded, daily open-to-open swing research on aligned, validated panels."""

from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np
import polars as pl


def _random_return(prices, positions, earliest, round_trip, seed):
    """Shuffle realized (asset, duration) pairs and uniformly allocate spare days to gaps."""
    if not positions:
        return 0.0
    rng = np.random.default_rng(seed)
    assets, entries, exits = np.asarray(positions)[rng.permutation(len(positions))].T
    durations = exits - entries
    idle = prices.shape[1] - 1 - earliest - durations.sum()
    # Stars and bars: each separator marks a trade, each star an idle interval.
    count = len(assets)
    separators = np.sort(rng.choice(idle + count, count, replace=False))
    exits = earliest + separators - np.arange(count) + durations.cumsum()
    factors = prices[assets, exits] / prices[assets, exits - durations] * round_trip
    return float((factors.prod() - 1) * 100)


def _sharpe(marks, capital):
    daily = marks[1:] / marks[:-1] - 1
    if daily.size:
        daily[0] = marks[1] / capital - 1
    volatility = daily.std(ddof=1) if daily.size > 1 else 0.0
    # Constant returns can leave floating-point noise after dividing adjacent marks.
    return float(sqrt(365) * daily.mean() / volatility) if volatility > 1e-12 else 0.0


def simulate(
    panel: dict[str, pl.DataFrame],
    flags: dict[str, np.ndarray],
    candidate: dict,
    start: int,
    stop: int,
    fee: float,
    slippage: float,
    capital: float,
    seed: int,
) -> tuple[dict, list[dict], list[dict]]:
    """Start flat on [start, stop), allowing a decision from start - 1 if available.

    Exit before processing the previous close's signal, including on a rollover.
    Candidate stop_loss is a fraction in [0, 1), disabled when omitted or zero.
    Starting on entry day, a close at or below entry_price * (1 - stop_loss)
    triggers an exit at the next open. Entry price includes slippage, excludes
    fees, and the stop does not cap losses from overnight gaps.
    Equity marks use raw opens after fills. Drawdown is a positive loss magnitude.
    Both Sharpe ratios use 365 days, zero cash yield and initial costs in day one.
    Buy and hold spans the first through last evaluation opens without rebalancing.
    The random control is retrospective, conditioned on realized exposure.
    """
    horizon = candidate["horizon"]
    stop_loss = candidate.get("stop_loss", 0)
    if isinstance(stop_loss, bool) or not isinstance(stop_loss, Real) or not 0 <= stop_loss < 1:
        raise ValueError("stop_loss must be a fraction in [0, 1)")
    if not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not (0 <= fee < 1 and 0 <= slippage < 1 and isfinite(capital) and capital > 0):
        raise ValueError("invalid costs or capital")
    if not panel or not 0 <= start < stop:
        raise ValueError("expected assets and a nonempty evaluation interval")

    assets = sorted(panel)
    length = panel[assets[0]].height
    n = stop - start
    earliest = int(start == 0)
    prices = np.empty((len(assets), n))
    closes = np.empty((len(assets), n - 1)) if stop_loss else None
    winners = np.full(n, -1, dtype=int)
    for i, asset in enumerate(assets):
        frame = panel[asset]
        signals = flags[asset]
        if frame.height != length or stop > length or signals.shape != (length,) or signals.dtype != np.bool_:
            raise ValueError("expected matching panel and boolean signal lengths covering the interval")
        prices[i] = frame["open"].slice(start, n).to_numpy()
        if closes is not None:
            closes[i] = frame["close"].slice(start, n - 1).to_numpy()
        # Last open is liquidation only. First alphabetical signal wins.
        if n > earliest + 1:
            decisions = signals[start + earliest - 1:stop - 2]
            slots = winners[earliest:-1]
            slots[(slots == -1) & decisions] = i
    if not np.isfinite(prices).all() or prices.min() <= 0:
        raise ValueError("expected finite positive opens")
    if closes is not None and (not np.isfinite(closes).all() or (closes <= 0).any()):
        raise ValueError("expected finite positive closes")

    dates = np.datetime_as_string(panel[assets[0]]["date"].slice(start, n).to_numpy(), unit="D").tolist()
    buy = (1 + slippage) * (1 + fee)
    sell = (1 - slippage) * (1 - fee)
    cash = float(capital)
    marks = np.empty(n)
    positions = []
    trades = []
    available = 0
    exposed = 0
    for entry in np.flatnonzero(winners >= 0).tolist():
        if entry < available:
            continue
        asset = int(winners[entry])
        end = min(entry + int(horizon), n - 1)
        opens = prices[asset]
        entry_price = float(opens[entry] * (1 + slippage))
        if closes is not None:
            threshold = entry_price * (1 - stop_loss)
            for day in range(entry, end):
                if closes[asset, day] <= threshold:
                    end = day + 1
                    break
        marks[available:entry] = cash
        quantity = cash / (opens[entry] * buy)
        if not isfinite(quantity) or quantity <= 0:
            raise ValueError("position size outside numeric range")
        marks[entry:end] = quantity * opens[entry:end]
        proceeds = quantity * opens[end] * sell
        if not isfinite(proceeds) or proceeds <= 0:
            raise ValueError("proceeds outside numeric range")
        trades.append({
            "asset": assets[asset],
            "entry_date": dates[entry],
            "exit_date": dates[end],
            "entry_price": entry_price,
            "exit_price": float(opens[end] * (1 - slippage)),
            "quantity": float(quantity),
            "pnl": float(proceeds - cash),
            "return_pct": float((proceeds / cash - 1) * 100),
        })
        positions.append((asset, entry, end))
        exposed += end - entry
        cash = float(proceeds)
        available = end
    marks[available:] = cash

    peaks = np.maximum.accumulate(np.maximum(marks, capital))
    total = (cash / capital - 1) * 100
    hold_marks = np.mean(prices / prices[:, :1], axis=0) * capital
    if n > 1:
        hold_marks /= buy
        hold_marks[-1] *= sell
    hold = (hold_marks[-1] / capital - 1) * 100
    metrics = {
        "return_pct": float(total),
        "drawdown_pct": float((1 - np.min(marks / peaks)) * 100),
        "sharpe": _sharpe(marks, capital),
        "excess_pct": float(total - hold),
        "trades": len(trades),
        "exposure_pct": 100.0 * exposed / max(n - 1, 1),
        "expectancy_pct": sum(t["return_pct"] for t in trades) / len(trades) if trades else 0.0,
        "buy_hold_pct": float(hold),
        "buy_hold_sharpe": _sharpe(hold_marks, capital),
        "random_pct": _random_return(prices, positions, earliest, sell / buy, seed),
    }
    if not all(map(isfinite, metrics.values())) or not np.isfinite(marks).all():
        raise ValueError("nonfinite simulation result")
    equity = [{"date": date, "equity": value} for date, value in zip(dates, marks.tolist())]
    return metrics, trades, equity
