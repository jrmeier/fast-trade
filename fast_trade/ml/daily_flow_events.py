"""Prespecified absorption mechanism diagnostics, using qualified native flow units."""
from datetime import timedelta

import numpy as np
import polars as pl

from fast_trade.ml.daily_flow_features import build_flow_features

POLICIES = ('absorption', 'confirmed_buying', 'sellshock', 'price_only', 'cash')


def build_events(daily: pl.DataFrame, delay: int = 0) -> pl.DataFrame:
    """Preserve source dates; missing physical days and excluded days break histories."""
    if daily.select((pl.col('available_at') != pl.col('day') + pl.duration(days=2)).fill_null(True).any()).item():
        raise ValueError('This event protocol requires uniform source-day + 2-day availability')
    if daily.select(pl.struct('asset', 'day').is_duplicated().any()).item():
        raise ValueError('Duplicate asset/day')
    pieces = []
    for asset in sorted(daily['asset'].unique()):
        frame = daily.filter(pl.col('asset') == asset).sort('day')
        days = frame['day'].to_list()
        cuts = [0] + [i for i in range(1, len(days)) if days[i] - days[i - 1] != timedelta(days=1)]
        cuts.append(len(days))
        for lo, hi in zip(cuts, cuts[1:]):
            pieces.append(build_flow_features(frame.slice(lo, hi - lo), delay))
    features = pl.concat(pieces).join(daily.select('asset', pl.col('day').alias('source_day'), 'quote_volume'),
                                      on=['asset', 'source_day']).sort('asset', 'source_day')
    result = []
    for asset in sorted(features['asset'].unique()):
        history, previous = [], None
        for row in features.filter(pl.col('asset') == asset).iter_rows(named=True):
            day = row['source_day']
            if previous is not None and day - previous != timedelta(days=1):
                history = []
            previous = day
            if not row['feature_valid']:
                history = []
                continue
            if len(history) >= 60:
                prior = history[-60:]
                flow = np.array([x['flow_surprise_20'] for x in prior])
                ret = np.array([x['binance_return_1'] for x in prior])
                vol = np.array([x['quote_volume'] for x in prior])
                f, r, v = row['flow_surprise_20'], row['binance_return_1'], row['quote_volume']
                low, high = np.quantile(flow, [.2, .8])
                up, liquid = r >= np.median(ret), v >= np.median(vol)
                low_rank = 1 - float(np.mean(flow < f))
                high_rank = float(np.mean(flow <= f))
                result.append(dict(
                    asset=asset, source_day=day, date=row['date'], available_at=row['available_at'],
                    flow_surprise=f, source_return=r, quote_volume=v, flow_q20=float(low), flow_q80=float(high),
                    return_median=float(np.median(ret)), volume_median=float(np.median(vol)),
                    absorption=bool(f <= low and up and liquid),
                    confirmed_buying=bool(f >= high and up and liquid),
                    sellshock=bool(f <= low and not up and liquid), price_only=bool(up and liquid), cash=False,
                    low_severity=1 + low_rank, high_severity=1 + high_rank,
                    price_severity=1 + float(np.mean(ret <= r))))
            history.append(row)
    if not result:
        raise ValueError('No full 60-day feature histories')
    return pl.DataFrame(result).sort('date', 'asset')


def common_events(events, panel):
    """Same cross-asset eligible calendar for every policy; retain authentic dates."""
    if set(events['asset'].unique()) - set(panel.assets):
        raise ValueError('Event asset absent from price panel')
    if events.select(pl.struct('asset', 'date').is_duplicated().any()).item():
        raise ValueError('Duplicate event asset/decision date')
    dates = events.group_by('date').agg(pl.col('asset').n_unique().alias('n'))
    dates = dates.filter(pl.col('n') == len(panel.assets)).select('date')
    return events.join(dates, on='date').filter(
        pl.col('date').is_between(panel.dates[0].astype(object), panel.dates[-1].astype(object)))


def event_scores(events, panel, policy):
    if policy not in POLICIES:
        raise ValueError('Unknown policy')
    scores = np.full(panel.opens.shape, np.nan)
    severity = ('high_severity' if policy == 'confirmed_buying' else
                'price_severity' if policy == 'price_only' else 'low_severity')
    for row in events.filter(pl.col(policy)).iter_rows(named=True):
        i = int((np.datetime64(row['date']) - panel.dates[0]).astype(int))
        if 0 <= i < len(panel.dates):
            scores[i, panel.assets.index(row['asset'])] = row[severity]
    return scores


def conditional_events(events, panel, policy, horizon, start, stop, fee, slippage=.0002):
    """All asset-events, including overlapping events; net assumes identical costs."""
    result = []
    for row in events.filter(pl.col(policy)).iter_rows(named=True):
        entry = int((np.datetime64(row['date']) - panel.dates[0]).astype(int)) + 1
        end = entry + horizon
        if entry < 0 or end >= len(panel.dates):
            continue
        if not (np.datetime64(start) <= panel.dates[entry] and panel.dates[end] < np.datetime64(stop)):
            continue
        a = panel.assets.index(row['asset'])
        gross = panel.opens[end, a] / panel.opens[entry, a] - 1
        net = (1 + gross) * (1 - slippage) * (1 - fee) / ((1 + slippage) * (1 + fee)) - 1
        result.append(dict(asset=row['asset'], source_day=str(row['source_day']), decision_date=str(row['date']),
                           entry_date=str(panel.dates[entry]), exit_date=str(panel.dates[end]),
                           gross_return=float(gross), net_return=float(net)))
    return result


def conditional_summary(rows, start, stop, draws=2000, seed=20261028):
    """Resample calendar blocks jointly across assets, preserving event clustering."""
    count = int((np.datetime64(stop) - np.datetime64(start)).astype(int))
    if count <= 0 or not isinstance(draws, int) or draws <= 0:
        raise ValueError('Require a positive window and integer bootstrap draw count')
    sums, counts = np.zeros(count), np.zeros(count)
    for row in rows:
        i = int((np.datetime64(row['entry_date']) - np.datetime64(start)).astype(int))
        if not 0 <= i < count or not np.isfinite([row['net_return'], row['gross_return']]).all():
            raise ValueError('Invalid event date or return')
        sums[i] += row['net_return']
        counts[i] += 1
    interval = None
    finite, undefined, executed = 0, 0, 0
    if count >= 28:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, count - 27, size=(draws, int(np.ceil(count / 28))))
        indexes = (starts[:, :, None] + np.arange(28)).reshape(draws, -1)[:, :count]
        totals = counts[indexes].sum(axis=1)
        finite, undefined, executed = int((totals > 0).sum()), int((totals == 0).sum()), draws
        means = sums[indexes].sum(axis=1)[totals > 0] / totals[totals > 0]
        if len(means):
            interval = np.quantile(means, [.025, .975]).tolist()
    return dict(events=len(rows), mean_gross_return=float(np.mean([r['gross_return'] for r in rows])) if rows else None,
                mean_net_return=float(np.mean([r['net_return'] for r in rows])) if rows else None,
                net_mean_95pct_calendar_block_interval=interval,
                bootstrap_requested_draws=draws, bootstrap_executed_draws=executed,
                bootstrap_finite_draws=finite, bootstrap_undefined_draws=undefined,
                bootstrap_status=('conditional_on_positive_resampled_event_count' if finite else
                                  'no_defined_resampled_means' if executed else 'insufficient_calendar_window'),
                bootstrap_note='Zero-event draws have undefined means and are excluded from the interval. '
                               'Descriptive conditional interval; not a calibrated prediction or selection-adjusted.')
