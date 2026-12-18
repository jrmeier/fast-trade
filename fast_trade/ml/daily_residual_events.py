"""Causal daily cross-asset residual reversal events; no execution or PnL model."""

import numpy as np
import polars as pl

from fast_trade.ml.weekly_portfolio import DailyPanel, build_panel


SCHEMA = {'date': pl.Date, 'asset': pl.String, 'residual_z': pl.Float64,
          'raw_return_z': pl.Float64, 'volume_pass': pl.Boolean,
          'entry_score': pl.Float64, 'exit_signal': pl.Boolean,
          'status': pl.String, 'raw_status': pl.String}


def _nondegenerate(values, scale):
    # Suppress roundoff-only variance, including exactly fitted return series.
    sd = float(np.std(values, ddof=1))
    tolerance = 32 * np.finfo(float).eps * max(1., float(np.max(np.abs(scale))))
    return sd if np.isfinite(sd) and sd > tolerance else None


def build_residual_events(frames: dict[str, pl.DataFrame], lookback=60,
                          volume_window=20, z_threshold=2.0) -> pl.DataFrame:
    """Return one row per common daily close and asset, sorted by date/asset.

    OLS includes an intercept and uses exactly ``lookback`` prior returns,
    ending yesterday. The market is the equal-weight mean of OTHER assets.
    Current residuals use the training residual sample SD (ddof=1, not n-2).
    Raw control z-scores use the same prior window's own-return mean/sample SD.
    Volume passes at >= the preceding ``volume_window`` volumes' median.

    Invalid/gapped OHLCV is rejected by build_panel, never filled or dropped.
    Warm-up and numerically degenerate scores are null with explicit status;
    unavailable exits and volume tests are null, not affirmative signals.
    A caller must execute after the decision close (normally next open).
    """
    if len(frames) < 2:
        raise ValueError('At least two assets are required')
    if (isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or lookback < 3
            or isinstance(volume_window, bool) or not isinstance(volume_window, (int, np.integer))
            or volume_window < 1 or not np.isfinite(z_threshold) or z_threshold <= 0):
        raise ValueError('Require lookback >= 3, volume_window >= 1 and positive finite z_threshold')
    panel: DailyPanel = build_panel(frames)
    volumes = np.column_stack([
        frames[a]['volume'].to_numpy()[np.isin(
            frames[a]['date'].to_numpy().astype('datetime64[D]'), panel.dates)] for a in panel.assets])
    returns = np.full(panel.closes.shape, np.nan)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        returns[1:] = panel.closes[1:] / panel.closes[:-1] - 1
    # Explicit exclusion avoids subtracting a large own return from a pooled sum.
    markets = np.column_stack([
        np.mean(returns[:, np.arange(len(panel.assets)) != a], axis=1) for a in range(len(panel.assets))])
    rows = []
    for t, day in enumerate(panel.dates):
        for a, asset in enumerate(panel.assets):
            volume_pass = (bool(volumes[t, a] >= np.median(volumes[t - volume_window:t, a]))
                           if t >= volume_window else None)
            row = dict(date=day.astype(object), asset=asset, residual_z=None, raw_return_z=None,
                       volume_pass=volume_pass, entry_score=None, exit_signal=None,
                       status='insufficient_history', raw_status='insufficient_history')
            if t >= lookback + 1:
                x, y = markets[t - lookback:t, a], returns[t - lookback:t, a]
                row.update(status='nonfinite_window', raw_status='nonfinite_window')
                if np.isfinite(y).all() and np.isfinite(returns[t, a]):
                    raw_sd = _nondegenerate(y, y)
                    row['raw_status'] = 'degenerate_raw_variance'
                    if raw_sd is not None:
                        raw_z = float((returns[t, a] - y.mean()) / raw_sd)
                        if np.isfinite(raw_z):
                            row.update(raw_return_z=raw_z, raw_status='available')
                    if np.isfinite(x).all() and np.isfinite(markets[t, a]):
                        row['status'] = 'degenerate_market_variance'
                        if _nondegenerate(x, x) is not None:
                            xc, yc = x - x.mean(), y - y.mean()
                            beta = np.dot(xc, yc) / np.dot(xc, xc)
                            residual_sd = _nondegenerate(yc - beta * xc, y)
                            row['status'] = 'degenerate_residual_variance'
                            if residual_sd is not None:
                                z = float((returns[t, a] - y.mean()
                                           - beta * (markets[t, a] - x.mean())) / residual_sd)
                                row['status'] = 'nonfinite_score'
                                if np.isfinite(z):
                                    row.update(residual_z=z, exit_signal=bool(z >= 0), status='available')
                                    if z <= -z_threshold and volume_pass:
                                        row['entry_score'] = -z
            rows.append(row)
    return pl.DataFrame(rows, schema=SCHEMA)
