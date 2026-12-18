"""Fixed four-session feasibility pilot on locally cross-checked minute prices.

This computes past-only monthly session estimates and their cost hurdle. It does
not simulate a funded portfolio or treat missing future bars as tradable cash.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import polars as pl


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def monthly_estimates(sessions, first_month='2025-04', last_month='2025-10', fee=.009, slippage=.0002):
    """Use only sessions ending strictly before each monthly fit; common date mask."""
    result = []
    first, last = np.datetime64(first_month, 'M'), np.datetime64(last_month, 'M')
    for month in np.arange(first, last + np.timedelta64(1, 'M')):
        fit = month.astype('datetime64[D]')
        lower = fit - np.timedelta64(90, 'D')
        eligible = [r for r in sessions if lower <= np.datetime64(r['day'])
                    and np.datetime64(r['day']) + np.timedelta64(1, 'D') < fit]
        by_day = {}
        for row in eligible:
            by_day.setdefault(row['day'], {})[row['session_hour']] = row['gross_return']
        complete = {day: values for day, values in by_day.items() if set(values) == {0, 6, 12, 18}}
        estimates = []
        for hour in (0, 6, 12, 18):
            gross = np.array([values[hour] for values in complete.values()])
            mean_gross = float(gross.mean()) if len(gross) else None
            mean_net = (float(((1 + gross) * (1 - fee) * (1 - slippage)
                              / ((1 + fee) * (1 + slippage)) - 1).mean()) if len(gross) else None)
            # Closed-form equal per-side fee at which this sample mean breaks even.
            ratio = (1 + mean_gross) * (1 - slippage) / (1 + slippage) if mean_gross is not None else None
            hurdle = (ratio - 1) / (ratio + 1) if ratio is not None else None
            estimates.append(dict(hour=hour, mean_gross_return=mean_gross, mean_net_return=mean_net,
                                  break_even_equal_fee_each_side=hurdle))
        chosen = None
        if len(complete) >= 45:
            best = max(estimates, key=lambda r: (r['mean_net_return'], -r['hour']))
            if best['mean_net_return'] > 0:
                chosen = best['hour']
        result.append(dict(fit_date=str(fit), training_days=len(complete),
                           earliest_training_day=min(complete) if complete else None,
                           latest_training_day=max(complete) if complete else None,
                           session_estimates=estimates, selected_session_hour=chosen,
                           status='insufficient_support' if len(complete) < 45 else
                           'cash_cost_hurdle' if chosen is None else 'positive_training_estimate'))
    return result


def qualify_sessions(minutes, reference):
    """Require dense valid minute days and exact daily OHLC agreement; no repairs."""
    if minutes['date'].dtype != pl.Datetime('us'):
        raise ValueError('Require naive UTC microsecond datetime labels under the archive contract')
    timestamps = minutes['date'].to_numpy()
    if np.isnat(timestamps).any() or not np.all(np.diff(timestamps) > np.timedelta64(0, 'us')):
        raise ValueError('Minute timestamps must be sorted, unique and present')
    prices = minutes.select('open', 'high', 'low', 'close', 'volume').to_numpy()
    valid = np.isfinite(prices).all(axis=1) & (prices[:, :4] > 0).all(axis=1) & (prices[:, 4] >= 0)
    valid &= (prices[:, 1] >= np.maximum(prices[:, 0], prices[:, 3]))
    valid &= (prices[:, 2] <= np.minimum(prices[:, 0], prices[:, 3]))
    valid &= timestamps == timestamps.astype('datetime64[m]').astype('datetime64[us]')
    days = timestamps.astype('datetime64[D]')
    ref = {np.datetime64(r['date'].date()): r for r in reference.iter_rows(named=True)}
    calendar = np.arange(np.datetime64('2025-01-01'), np.datetime64('2025-10-25'))
    audits, accepted = [], set()
    for day in calendar:
        indexes = np.flatnonzero(days == day)
        reasons = []
        if len(indexes) != 1440:
            reasons.append('not_1440_minutes')
        if not valid[indexes].all():
            reasons.append('invalid_minute_ohlcv_or_clock')
        comparison = ref.get(day)
        delta_volume = None
        if comparison is None:
            reasons.append('missing_daily_reference')
        elif len(indexes):
            aggregate = [prices[indexes[0], 0], prices[indexes, 1].max(), prices[indexes, 2].min(),
                         prices[indexes[-1], 3]]
            if aggregate != [comparison[k] for k in ('open', 'high', 'low', 'close')]:
                reasons.append('daily_price_mismatch')
            delta_volume = float(prices[indexes, 4].sum() - comparison['volume'])
        if not reasons:
            accepted.add(day)
        audits.append(dict(day=str(day), minutes=len(indexes), eligible=not reasons,
                           reasons=reasons, minute_volume_minus_daily_reference=delta_volume))
    sessions = []
    for day in sorted(accepted):
        for hour in (0, 6, 12, 18):
            # Requiring eligible exit day is a retrospective data gate, not an entry signal.
            entry = day.astype('datetime64[h]') + np.timedelta64(hour, 'h')
            end = entry + np.timedelta64(6, 'h')
            if end.astype('datetime64[D]') not in accepted:
                continue
            i, j = np.searchsorted(timestamps, [entry, end])
            if (j >= len(timestamps) or timestamps[i] != entry or timestamps[j] != end
                    or j - i != 360 or not valid[i:j + 1].all()):
                continue
            sessions.append(dict(day=str(day), session_hour=hour, entry=str(entry), exit=str(end),
                                 gross_return=float(prices[j, 0] / prices[i, 0] - 1)))
    return audits, sessions


def check_deadline():
    if datetime.now(timezone.utc) >= datetime(2026, 10, 31, 0, 54, 23, tzinfo=timezone.utc):
        raise TimeoutError('Campaign deadline expired')


def main(output):
    check_deadline()
    output.mkdir(parents=True, exist_ok=False)
    from fast_trade.paths import archive_root
    root = archive_root()
    sources = [root / 'coinbase/BTC-USD.parquet',
               root / 'reports/weekly_target_72h_20261028/20261028T011621Z-monthly-returns/inputs/BTC.parquet']
    names = ['minute_snapshot.parquet', 'daily_reference.parquet']
    pins = []
    for source, name in zip(sources, names):
        before = sha(source)
        shutil.copyfile(source, output / name)
        if before != sha(output / name) or before != sha(source):
            raise ValueError('Source changed while freezing')
        pins.append(dict(source=str(source), snapshot=name, sha256=before))
    shutil.copyfile(__file__, output / Path(__file__).name)
    write(output / 'prespec.json', dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), input_pins=pins,
        source_sha256=sha(output / Path(__file__).name), sessions_hours=[0, 6, 12, 18], holding_hours=6,
        training_days=90, minimum_complete_training_days=45, first_fit='2025-04-01', last_fit='2025-10-01',
        fee_each_side=.009, slippage_each_side=.0002,
        model='Monthly maximum of four past-only net session means, positive estimate required; otherwise cash.',
        falsifier='No session clears primary costs, or insufficient complete training days. No target promotion.',
        quality='Only 2025 days with1440 valid minutes and exact frozen daily OHLC agreement. '
                'Legacy archive has a suspicious2024 row; no repair. Volume discrepancies logged and volume unused.',
        limitations='Retrospective complete-bar eligibility is not observable in advance. '
                    'No funded PnL, maker fills or receipt-time certification. This is a fee-hurdle pilot.',
        environment=dict(python=sys.version, numpy=np.__version__, polars=pl.__version__)))
    check_deadline()
    audits, sessions = qualify_sessions(pl.read_parquet(output / names[0]), pl.read_parquet(output / names[1]))
    write(output / 'day_quality.json', audits)
    write(output / 'session_observations.json', sessions)
    check_deadline()
    estimates = monthly_estimates(sessions)
    write(output / 'monthly_estimates.json', estimates)
    check_deadline()
    write(output / 'completion.json', dict(
        status='completed', eligible_days=sum(r['eligible'] for r in audits), observed_sessions=len(sessions),
        supported_fit_months=sum(r['status'] != 'insufficient_support' for r in estimates),
        primary_positive_estimate_months=sum(r['selected_session_hour'] is not None for r in estimates),
        conclusion='Training cost-hurdle diagnostic only; no held-out trading or confidence claim.'))
    print((output / 'completion.json').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output.resolve())
