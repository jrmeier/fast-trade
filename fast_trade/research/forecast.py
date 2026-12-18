"""Daily cross-sectional selection from monthly pooled return forecasts."""

from datetime import timedelta

import numpy as np
import polars as pl

from fast_trade.ml.daily_expected_return import forecast_expected_returns


def ranked_signals(panel: dict[str, pl.DataFrame], candidate: dict, cfg: dict) -> dict[str, np.ndarray]:
    """Flag at most one asset per close, breaking exact ties alphabetically.

    Threshold is in percentage points of net return from the next open to
    the open horizon days later. Monthly ridge fits use only labels matured
    before the month starts. Unavailable forecasts never qualify.
    """
    names = sorted(panel)
    if not names or panel[names[0]].is_empty():
        raise ValueError("expected a nonempty panel")
    dates = panel[names[0]]["date"]
    if any(not dates.equals(panel[name]["date"]) for name in names[1:]):
        raise ValueError("panel dates must be aligned")
    threshold = candidate["threshold"] / 100
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    config = {
        "model": "ridge",
        "pooled": True,
        "horizon_days": candidate["horizon"],
        "fee_rate": cfg["fee"],
        "slippage_rate": cfg["slippage"],
        "training_days": cfg["training_days"],
        "random_seed": cfg["seed"],
    }
    days = dates.cast(pl.Date)
    forecasts, _ = forecast_expected_returns(
        panel, config, days[0].isoformat(), (days[-1] + timedelta(days=1)).isoformat()
    )
    # The forecaster returns every requested row in date, asset order.
    scores = forecasts["predicted_net_return"].to_numpy().reshape(len(days), len(names))
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    winners = scores.argmax(axis=1)
    eligible = scores.max(axis=1) > threshold
    return {name: eligible & (winners == i) for i, name in enumerate(names)}
