import copy
from datetime import date, timedelta

import numpy as np
import pytest

from scripts.audit_deployed_returns import analyze_ledgers, block_ratio_interval


def ledger():
    daily = [dict(date=str(date(2024, 1, 1) + timedelta(days=i)), equity_usd=1500 + 3 * min(i + 1, 7),
                  position_cost_usd=1500 if i < 7 else 0, asset='BTC' if i < 7 else None)
             for i in range(70)]
    trades = [dict(asset='BTC', entry_date='2024-01-01', exit_date='2024-01-08', holding_days=7,
                   budget_usd=1500, net_pnl_usd=21)]
    return daily, trades


def test_cash_time_and_deployed_time_are_distinct():
    report = analyze_ledgers(*ledger())
    assert report['weekly_equivalent_deployed_return'] == pytest.approx(.014)
    assert report['mean_full_calendar_week_return'] == pytest.approx(.0014)
    assert report['deployed_dollar_days'] == 10500
    assert report['concentration_removal_diagnostic'][0]['net_pnl_remaining_usd'] == 0


@pytest.mark.parametrize('fault', ['exposure', 'pnl', 'gap', 'overlap', 'asset', 'unclosed'])
def test_inconsistent_ledger_rejected(fault):
    daily, trades = copy.deepcopy(ledger())
    if fault == 'exposure':
        daily[0]['position_cost_usd'] += 1
    elif fault == 'pnl':
        trades[0]['net_pnl_usd'] += 1
    elif fault == 'gap':
        daily.pop(2)
    elif fault == 'overlap':
        trades.append(trades[0].copy())
    elif fault == 'asset':
        daily[0]['asset'] = 'ETH'
    else:
        trades[0]['exit_date'] = '2025-01-01'
    with pytest.raises(ValueError):
        analyze_ledgers(daily, trades)


def test_block_resampling_keeps_pnl_exposure_pairs_and_undefined_samples():
    dollars = np.zeros(60)
    dollars[30:34] = 1500
    result = block_ratio_interval(dollars * .02 / 7, dollars)
    assert result['interval_95pct'] == pytest.approx([.02, .02])
    assert result['undefined_repetitions'] > 0
    assert result['finite_repetitions'] + result['undefined_repetitions'] == 5000
    assert result == block_ratio_interval(dollars * .02 / 7, dollars)


def test_no_trades_return_is_undefined():
    daily, _ = ledger()
    for row in daily:
        row.update(equity_usd=1500, position_cost_usd=0, asset=None)
    report = analyze_ledgers(daily, [])
    assert report['weekly_equivalent_deployed_return'] is None
    assert report['mean_full_calendar_week_return'] == 0
    assert all(r['interval_95pct'] is None for r in report['block_intervals'])


def test_idle_reserves_do_not_dilute_ticket_return():
    daily, trades = ledger()
    for row in daily:
        row['equity_usd'] += 8500
    report = analyze_ledgers(daily, trades, initial_cash=10000)
    assert report['net_pnl_usd'] == 21
    assert report['weekly_equivalent_deployed_return'] == pytest.approx(.014)
    assert report['mean_full_calendar_week_return'] == pytest.approx(.0014)


def test_compensated_flat_equity_jump_rejected():
    daily, trades = ledger()
    daily[20]['equity_usd'] += 100
    with pytest.raises(ValueError, match='flat equity'):
        analyze_ledgers(daily, trades)


def test_held_cash_and_unfunded_trades_rejected():
    daily, trades = ledger()
    daily[0]['cash_usd'] = 100
    with pytest.raises(ValueError, match='Daily cash'):
        analyze_ledgers(daily, trades)
    daily, trades = ledger()
    for row in daily:
        row['equity_usd'] -= 500
    with pytest.raises(ValueError, match='unavailable cash'):
        analyze_ledgers(daily, trades, initial_cash=1000)
