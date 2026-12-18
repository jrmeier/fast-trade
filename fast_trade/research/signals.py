"""Close-time swing rules and descriptive event studies on validated aligned panels."""

from operator import index

import numpy as np
import polars as pl


def _period(value: int) -> int:
    if isinstance(value, bool) or index(value) < 1:
        raise ValueError("periods must be positive integers")
    return index(value)


def _rsi(close: pl.Series, period: int) -> pl.Series:
    """Cutler RSI (simple rolling sums), with flat windows neutral."""
    change = close.diff()
    gains = change.clip(lower_bound=0).rolling_sum(period)
    total = change.abs().rolling_sum(period)
    return (100 * gains / total).fill_nan(50.0)


def signals(panel: dict[str, pl.DataFrame], candidate: dict) -> dict[str, np.ndarray]:
    """Flag decisions at close, with incomplete windows false.

    Pullback and reversion use a strict RSI threshold. Pullback additionally
    requires close above its trend SMA. Breakouts clear the previous lookback
    highs. Compression also requires the prior mean fractional candle range
    over lookback bars to be below its longer trend-window counterpart.
    Momentum requires a positive lookback return. Rotation takes the strongest
    positive return (alphabetical tie break). Cross-asset gates momentum on
    the alphabetically first asset closing above its own trend SMA.
    """
    family = candidate["family"]
    lookback = _period(candidate["lookback"])
    trend = _period(candidate["trend"])
    names = sorted(panel)
    if not names:
        raise ValueError("empty panel")

    if family in ("momentum", "rotation", "cross_asset"):
        returns = np.stack([panel[name]["close"].pct_change(lookback).to_numpy() for name in names])
        flags = returns > 0
        if family == "rotation":
            flags &= np.arange(len(names))[:, None] == returns.argmax(axis=0)
        elif family == "cross_asset":
            reference = panel[names[0]]["close"]
            flags &= (reference > reference.rolling_mean(trend)).fill_null(False).to_numpy()
        return dict(zip(names, flags))

    result = {}
    for name in names:
        frame = panel[name]
        close = frame["close"]
        if family in ("pullback", "reversion"):
            flag = _rsi(close, lookback) < candidate["threshold"]
            if family == "pullback":
                flag &= close > close.rolling_mean(trend)
        elif family in ("breakout", "compression"):
            flag = close > frame["high"].shift(1).rolling_max(lookback)
            if family == "compression":
                ranges = ((frame["high"] - frame["low"]) / close).shift(1)
                flag &= ranges.rolling_mean(lookback) < ranges.rolling_mean(trend)
        else:
            raise ValueError(f"unknown signal family {family!r}")
        result[name] = flag.fill_null(False).to_numpy()
    return result


def _summary(values: np.ndarray) -> dict:
    return {
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else None,
        "p05": float(np.quantile(values, 0.05)) if values.size else None,
        "win_rate": float((values > 0).mean()) if values.size else None,
    }


def _comparison(values: np.ndarray, selected: np.ndarray) -> dict:
    events = _summary(values[selected])
    baseline = _summary(values)
    excess = events["mean"] - baseline["mean"] if events["n"] else None
    return {"conditional": events, "unconditional": baseline, "excess_mean": excess}


def _interval(values: np.ndarray, selected: np.ndarray, block: int, seed: int) -> list[float] | None:
    """Paired circular block bootstrap of excess, drawing all assets together."""
    days = len(values)
    if days < 4 * block or selected.any(axis=1).sum() < 2:
        return None
    # Reduce each date to sufficient statistics before resampling blocks.
    daily = np.column_stack((np.where(selected, values, 0).sum(axis=1), selected.sum(axis=1),
                             values.sum(axis=1)))
    cumulative = np.vstack((np.zeros(3), np.tile(daily, (2, 1)).cumsum(axis=0)))
    lengths = np.full((days + block - 1) // block, block)
    lengths[-1] = days - block * (len(lengths) - 1)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(10):
        starts = rng.integers(days, size=(100, len(lengths)))
        sums, counts, totals = (cumulative[starts + lengths] - cumulative[starts]).sum(axis=1).T
        valid = counts > 0
        draws.extend(sums[valid] / counts[valid] - totals[valid] / values.size)
    if len(draws) < 950:
        return None
    return np.quantile(draws, [0.025, 0.975]).tolist()


def study(panel: dict[str, pl.DataFrame], flags: dict[str, np.ndarray], horizons, fee: float,
          slippage: float, seed: int) -> list[dict]:
    """Compare flagged asset-days with all asset-days having complete open pairs.

    For decision t, buy at open t+1 and sell at open t+1+h. Fees apply
    to slipped notionals on both sides. All returns are fractions. Regimes
    use each asset's trailing 20-bar return at decision time. Confidence
    intervals are exploratory and do not adjust for multiple comparisons.
    """
    if not panel or panel.keys() != flags.keys():
        raise ValueError("panel and flags must contain the same nonempty universe")
    if not (0 <= fee < 1 and 0 <= slippage < 1):
        raise ValueError("per-side costs must be fractions in [0, 1)")
    names = sorted(panel)
    opens = np.column_stack([panel[name]["open"].to_numpy() for name in names]).astype(float)
    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("opens must be positive and finite")
    masks = [np.asarray(flags[name]) for name in names]
    if any(mask.dtype != bool or mask.shape != (len(opens),) for mask in masks):
        raise ValueError("expected one boolean flag per decision date")
    decisions = np.column_stack(masks)
    momentum = np.column_stack([panel[name]["close"].pct_change(20).to_numpy() for name in names])
    regimes = {"up": momentum > 0, "flat_or_down": momentum <= 0, "unknown": np.isnan(momentum)}
    factor = (1 - fee) * (1 - slippage) / ((1 + fee) * (1 + slippage))
    rows = []
    for horizon in horizons:
        h = _period(horizon)
        days = max(0, len(opens) - h - 1)
        values = factor * opens[h + 1:] / opens[1:days + 1] - 1
        selected = decisions[:days]
        block = 2 * h
        interval = _interval(values, selected, block, seed)
        warnings = []
        if not days:
            warnings.append("No complete forward windows")
        if not selected.any():
            warnings.append("No complete signal events")
        elif selected.sum() < 30:
            warnings.append("Fewer than 30 events")
        if decisions[days:].any():
            warnings.append("Excluded signals without a complete exit")
        if h > 1:
            warnings.append("Forward windows overlap")
        if interval is None:
            warnings.append("Insufficient dates or events for block bootstrap")
        breakdown = {}
        for label, mask in regimes.items():
            subset = mask[:days]
            breakdown[label] = _comparison(values[subset], selected[subset])
        rows.append({
            "horizon": h,
            **_comparison(values, selected),
            "block_length": block,
            "excess_ci95": interval,
            "regimes": breakdown,
            "warnings": warnings,
        })
    return rows
