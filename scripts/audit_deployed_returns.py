"""Audit frozen campaign ledgers without selecting or changing their strategies.

Calendar return includes cash waiting time. Deployed return divides net P&L by
entry-budget dollar-days and multiplies by seven; it is arithmetic normalization,
not a compounded return or a promise of calendar income. Block intervals are
descriptive, conditional on a selected policy, and NOT adjusted for its selection.
"""

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def deployed_ratio(pnl, dollar_days):
    return float(7 * pnl / dollar_days) if dollar_days > 0 else None


def block_ratio_interval(weekly_pnl, weekly_dollar_days, block_weeks=4,
                         repetitions=5000, seed=20261028):
    """Resample paired adjacent calendar-week blocks, including zero-exposure weeks.

    Resampling the numerator separately would destroy its dependence on exposure.
    Samples with no invested capital have undefined ratios and remain counted.
    No confidence claim is supported when the original window is too short.
    """
    pnl, dollars = np.asarray(weekly_pnl, float), np.asarray(weekly_dollar_days, float)
    if (pnl.ndim != 1 or pnl.shape != dollars.shape or not np.isfinite(pnl).all()
            or not np.isfinite(dollars).all() or (dollars < 0).any()
            or not isinstance(block_weeks, int) or block_weeks < 1
            or not isinstance(repetitions, int) or repetitions < 1):
        raise ValueError('Require paired finite weekly series and positive integer resampling sizes')
    report = dict(block_weeks=block_weeks, repetitions=repetitions, seed=seed,
                  interval_95pct=None, undefined_repetitions=0, finite_repetitions=0)
    if len(pnl) < 2 * block_weeks or dollars.sum() == 0:
        return dict(report, status='insufficient_exposure_or_calendar_blocks')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(pnl) - block_weeks + 1,
                          size=(repetitions, int(np.ceil(len(pnl) / block_weeks))))
    indexes = (starts[:, :, None] + np.arange(block_weeks)).reshape(repetitions, -1)[:, :len(pnl)]
    denominator = dollars[indexes].sum(axis=1)
    finite = denominator > 0
    report.update(undefined_repetitions=int((~finite).sum()), finite_repetitions=int(finite.sum()),
                  status='descriptive_not_selection_adjusted')
    if finite.any():
        ratios = 7 * pnl[indexes].sum(axis=1)[finite] / denominator[finite]
        report['interval_95pct'] = np.quantile(ratios, [.025, .975]).tolist()
    return report


def analyze_ledgers(daily, trades, capital=1500., initial_cash=None):
    """Reconcile closed trades to daily exposure and net equity before diagnostics."""
    initial_cash = capital if initial_cash is None else initial_cash
    if not daily or not np.isfinite([capital, initial_cash]).all() or min(capital, initial_cash) <= 0:
        raise ValueError('Require a nonempty closed evaluation ledger and positive capital')
    days = np.array([date.fromisoformat(r['date']) for r in daily], dtype='datetime64[D]')
    if not np.all(np.diff(days) == np.timedelta64(1, 'D')):
        raise ValueError('Daily ledger must be a dense sorted calendar')
    equity = np.array([initial_cash, *[r['equity_usd'] for r in daily]], float)
    exposure = np.array([r['position_cost_usd'] for r in daily], float)
    if not np.isfinite(equity).all() or not np.isfinite(exposure).all() or (exposure < 0).any():
        raise ValueError('Invalid equity or exposure')
    expected_exposure = np.zeros(len(days))
    cash_changes = np.zeros(len(days))
    expected_assets = [None] * len(days)
    previous_exit = days[0]
    pnl, capital_days = [], []
    for trade in trades:
        entry, exit_day = (np.datetime64(date.fromisoformat(trade[k])) for k in ('entry_date', 'exit_date'))
        holding_days = int((exit_day - entry) / np.timedelta64(1, 'D'))
        budget, profit = float(trade['budget_usd']), float(trade['net_pnl_usd'])
        if (entry < days[0] or exit_day > days[-1] or entry < previous_exit or holding_days <= 0
                or holding_days != trade['holding_days'] or not np.isfinite([budget, profit]).all()
                or budget <= 0 or budget + profit < 0):
            raise ValueError('Invalid, overlapping or unclosed trade')
        active = (days >= entry) & (days < exit_day)
        expected_exposure[active] = budget
        for i in np.flatnonzero(active):
            expected_assets[i] = trade['asset']
        pnl.append(profit)
        capital_days.append(budget * holding_days)
        cash_changes[int((entry - days[0]) / np.timedelta64(1, 'D'))] -= budget
        cash_changes[int((exit_day - days[0]) / np.timedelta64(1, 'D'))] += budget + profit
        previous_exit = exit_day
    if (not np.allclose(expected_exposure, exposure, rtol=1e-10, atol=1e-7)
            or expected_assets != [r['asset'] for r in daily]
            or not np.isclose(sum(pnl), equity[-1] - initial_cash, rtol=1e-10, atol=1e-7)):
        raise ValueError('Trade and daily ledgers do not reconcile')
    expected_cash = initial_cash + np.cumsum(cash_changes)
    if (expected_cash < -1e-7).any():
        raise ValueError('Trade ledger spends unavailable cash')
    for i, row in enumerate(daily):
        if ('cash_usd' in row and not np.isclose(row['cash_usd'], expected_cash[i], rtol=1e-10, atol=1e-7)
                or row['asset'] is None
                and not np.isclose(equity[i + 1], expected_cash[i], rtol=1e-10, atol=1e-7)):
            raise ValueError('Daily cash or flat equity disagrees with realized trade cash flows')
    increments = np.diff(equity)
    week_ids = (days.astype(np.int64) + 3) // 7
    weeks = []
    for week in np.unique(week_ids):
        rows = week_ids == week
        weeks.append(dict(week_start=str(np.datetime64(int(week * 7 - 3), 'D')),
                          observed_days=int(rows.sum()), net_pnl_usd=float(increments[rows].sum()),
                          deployed_dollar_days=float(exposure[rows].sum())))
    full_weeks = [w for w in weeks if w['observed_days'] == 7]
    total_pnl, deployed_days = sum(pnl), sum(capital_days)
    years = {}
    for year in np.unique(days.astype('datetime64[Y]').astype(str)):
        rows = days.astype('datetime64[Y]').astype(str) == year
        year_pnl, year_days = float(increments[rows].sum()), float(exposure[rows].sum())
        years[year] = dict(net_marked_pnl_usd=year_pnl, deployed_dollar_days=year_days,
                           weekly_equivalent_deployed_return=deployed_ratio(year_pnl, year_days))
    by_asset = {}
    for asset in sorted({t['asset'] for t in trades}):
        rows = [t for t in trades if t['asset'] == asset]
        profit = sum(t['net_pnl_usd'] for t in rows)
        dollars = sum(t['budget_usd'] * t['holding_days'] for t in rows)
        by_asset[asset] = dict(trades=len(rows), net_pnl_usd=profit, deployed_dollar_days=dollars,
                               weekly_equivalent_deployed_return=deployed_ratio(profit, dollars))
    ordered = sorted(trades, key=lambda t: t['net_pnl_usd'], reverse=True)
    positives = [t for t in ordered if t['net_pnl_usd'] > 0]
    gross_profit = sum(t['net_pnl_usd'] for t in positives)
    removal = []
    for count in (1, 2, 5):
        removed = positives[:count]
        if removed:
            removed_pnl = sum(t['net_pnl_usd'] for t in removed)
            removal.append(dict(positive_trades_removed=len(removed), net_pnl_remaining_usd=total_pnl - removed_pnl,
                                fraction_of_gross_profit_removed=removed_pnl / gross_profit))
    return dict(
        trade_cap_usd=capital, starting_cash_usd=initial_cash,
        reconciliation='Entry/exit cash flows, daily cash when present, flat equity, assets and exposure reconciled. '
                       'Invested equity marks require trusted market prices for independent valuation.',
        completed_trades=len(trades), net_pnl_usd=total_pnl, deployed_dollar_days=deployed_days,
        weekly_equivalent_deployed_return=deployed_ratio(total_pnl, deployed_days),
        full_calendar_weeks=len(full_weeks),
        mean_full_calendar_week_return=(float(np.mean([w['net_pnl_usd'] / capital for w in full_weeks]))
                                        if full_weeks else None),
        mean_calendar_week_pnl_usd=(float(np.mean([w['net_pnl_usd'] for w in full_weeks]))
                                    if full_weeks else None),
        gross_profitable_trade_pnl_usd=gross_profit,
        win_fraction=float(np.mean(np.array(pnl) > 0)) if pnl else None,
        concentration_removal_diagnostic=removal,
        concentration_note='Hindsight arithmetic removal only; neither a tradable filter nor a funded-path resimulation.',
        biggest_profitable_trades=positives[:5], by_calendar_year=years, by_asset=by_asset,
        block_intervals=[block_ratio_interval([w['net_pnl_usd'] for w in weeks],
                                              [w['deployed_dollar_days'] for w in weeks], block)
                         for block in (2, 4, 8, 13)],
        weekly_pairs=weeks,
    )


def audit_campaign(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'audit_deployed_returns.py')
    inputs, reports = {}, []
    for directory in sorted((run / 'evaluation').iterdir()):
        result_path = directory / 'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        if result.get('status') != 'completed':
            continue
        inputs[str(result_path)] = digest(result_path)
        ledgers = {}
        for name in ('daily.json', 'trades.json'):
            path = directory / name
            checksum = digest(path)
            if result['artifacts'][name] != checksum:
                raise ValueError(f'Frozen artifact changed: {path}')
            inputs[str(path)] = checksum
            ledgers[name] = json.loads(path.read_text())
        report = analyze_ledgers(ledgers['daily.json'], ledgers['trades.json'], result['evaluation']['capital_usd'],
                                 result['evaluation'].get('starting_cash_usd'))
        if not np.isclose(report['mean_full_calendar_week_return'], result['evaluation']['mean_weekly_return']):
            raise ValueError('Calendar return disagrees with original report')
        report.update(candidate=directory.name, model_config=result['candidate']['model_config'],
                      original_qualification=result['evaluation']['qualification'],
                      max_marked_drawdown=result['evaluation']['max_marked_drawdown'])
        reports.append(report)
    if not reports:
        raise ValueError('No completed candidate ledgers found')
    write(output / 'audit.json', dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_run=str(run),
        definition='7 * net PnL / sum(entry budget including costs * days held); excludes idle cash time.',
        limitations=['Arithmetic normalization, not compounded or calendar income.',
                     'Block intervals condition on already selected policies and are not selection-adjusted.',
                     'Partial calendar weeks retained in paired resampling; all cash weeks retained.',
                     'All historical periods have already been inspected; this is not new holdout evidence.',
                     'Per-year ratios use marked PnL; opening/closing cash-day gains can have zero same-day exposure.'],
        inputs_sha256=inputs, audit_source_sha256=digest(output / 'audit_deployed_returns.py'), reports=reports))
    print(json.dumps([dict(candidate=r['candidate'], deployed_return=r['weekly_equivalent_deployed_return'],
                           block4_interval=r['block_intervals'][1]['interval_95pct']) for r in reports]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    audit_campaign(args.run, args.output)
