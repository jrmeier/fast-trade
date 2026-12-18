from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.weekly_portfolio import (
    block_mean_interval, build_panel, prediction_scores, qualification, simulate_opportunities,
)


def frame(prices, first=date(2024, 1, 1)):
    prices = np.asarray(prices, float)
    return pl.DataFrame(dict(date=[first + timedelta(days=i) for i in range(len(prices))],
                             open=prices, high=prices * 1.01, low=prices * .99,
                             close=prices, volume=np.full(len(prices), 1000.)))


def test_best_prior_forecast_executes_next_open_with_physical_accounting():
    panel = build_panel({'A': frame([100, 110, 120, 130, 140, 150, 160]),
                         'B': frame([200, 210, 220, 230, 240, 250, 260])})
    scores = np.full(panel.opens.shape, np.nan)
    scores[0] = [.01, .05]
    result, _, trades, daily = simulate_opportunities(
        panel, scores, 3, .02, '2024-01-01', '2024-01-08', fee=.009, slippage=.001)
    assert len(trades) == 1
    trade = trades[0]
    assert (trade['asset'], trade['decision_date'], trade['entry_date'], trade['exit_date']) == (
        'B', '2024-01-01', '2024-01-02', '2024-01-05')
    quantity = 1500 / (210 * 1.001 * 1.009)
    proceeds = quantity * 240 * .999 * .991
    assert trade['quantity'] == pytest.approx(quantity)
    assert result['total_net_pnl_usd'] == pytest.approx(proceeds - 1500)
    assert result['gross_fees_usd'] == pytest.approx(quantity * .009 * (210 * 1.001 + 240 * .999))
    assert daily[-1]['cash_usd'] == pytest.approx(proceeds)
    assert daily[-1]['asset'] is None
    assert all(row['cash_usd'] >= 0 for row in daily)


def test_close_stop_observes_close_then_exits_at_gapped_next_open():
    data = frame([100, 100, 95, 70, 100, 100, 100, 100])
    panel = build_panel({'A': data})
    scores = np.full(panel.opens.shape, np.nan)
    scores[0, 0] = .1
    result, _, trades, _ = simulate_opportunities(
        panel, scores, 5, 0., '2024-01-01', '2024-01-09', fee=0, slippage=0, close_stop=.04)
    assert trades[0]['exit_date'] == '2024-01-04'
    assert trades[0]['exit_fill_price'] == 70
    assert trades[0]['exit_reason'] == 'close_stop_next_open'
    assert result['total_net_pnl_usd'] == pytest.approx(-450)
    assert trades[0]['net_return'] < -.04  # no fictional guaranteed stop fill


def test_cash_weeks_partial_weeks_and_daily_deltas_reconcile():
    panel = build_panel({'A': frame(np.arange(100, 130))})
    scores = np.full(panel.opens.shape, np.nan)
    scores[0, 0] = .1
    report, weeks, trades, daily = simulate_opportunities(
        panel, scores, 3, 0., '2024-01-01', '2024-01-31', fee=0, slippage=0)
    assert len(weeks) == 4
    assert [w['net_pnl_usd'] for w in weeks[1:]] == [0, 0, 0]
    assert report['mean_weekly_return'] == pytest.approx(trades[0]['net_pnl_usd'] / 1500 / 4)
    assert sum(w['net_pnl_usd'] for w in weeks) + report['partial_week_net_pnl_usd'] == pytest.approx(
        report['total_net_pnl_usd'])
    assert sum(report['net_pnl_by_year'].values()) == pytest.approx(report['total_net_pnl_usd'])
    assert report['intraday_drawdown_upper_bound'] >= report['max_marked_drawdown']


def test_no_topup_after_losses_breach_minimum_position():
    panel = build_panel({'A': frame([100, 100, 50, 50, 100, 100, 100, 100])})
    result, _, trades, daily = simulate_opportunities(
        panel, np.ones(panel.opens.shape), 1, 0., '2024-01-01', '2024-01-09', fee=0, slippage=0)
    assert len(trades) == 1
    assert result['total_net_pnl_usd'] == -750
    assert all(row['asset'] is None for row in daily[2:])
    assert 'insufficient_trades' in qualification(result)['failures']


def test_same_open_sale_can_fund_next_position_and_cooldown_delays_it():
    panel = build_panel({'A': frame(np.full(14, 100.))})
    scores = np.ones(panel.opens.shape)
    _, _, trades, _ = simulate_opportunities(
        panel, scores, 3, 0., '2024-01-01', '2024-01-15', fee=0, slippage=0)
    assert trades[0]['exit_date'] == trades[1]['entry_date']
    _, _, delayed, _ = simulate_opportunities(
        panel, scores, 3, 0., '2024-01-01', '2024-01-15', fee=0, slippage=0, cooldown_days=1)
    assert np.datetime64(delayed[1]['entry_date']) - np.datetime64(delayed[0]['exit_date']) == np.timedelta64(1, 'D')


def test_panel_and_prediction_alignment_are_explicit_without_filling():
    a = frame(np.full(12, 100.))
    b = frame(np.full(10, 200.), date(2024, 1, 3))
    panel = build_panel({'B': b, 'A': a})
    assert panel.assets == ('A', 'B')
    assert panel.dates[0] == np.datetime64('2024-01-03')
    predictions = pl.DataFrame(dict(date=[date(2024, 1, 4)], asset=['B'], predicted_net_return=[.05]))
    scores = prediction_scores(panel, predictions)
    assert scores[1, 1] == .05
    assert np.isfinite(scores).sum() == 1
    with pytest.raises(ValueError, match='Duplicate'):
        prediction_scores(panel, pl.concat([predictions, predictions]))
    with pytest.raises(ValueError, match='Unknown'):
        prediction_scores(panel, predictions.with_columns(pl.lit('C').alias('asset')))
    with pytest.raises(ValueError, match='calendar'):
        build_panel({'A': a.filter(pl.col('date') != date(2024, 1, 5))})
    with pytest.raises(ValueError, match='OHLCV'):
        build_panel({'A': a.with_columns(pl.lit(1.).alias('high'))})


def test_future_scores_cannot_change_earlier_trades_or_equity():
    panel = build_panel({'A': frame(np.arange(100., 150.)), 'B': frame(np.arange(200., 250.))})
    scores = np.ones(panel.opens.shape)
    first = simulate_opportunities(panel, scores, 3, .02, '2024-01-01', '2024-02-20')[3]
    scores[25:] = [-10, 10]
    second = simulate_opportunities(panel, scores, 3, .02, '2024-01-01', '2024-02-20')[3]
    assert first[:26] == second[:26]


def test_block_interval_is_deterministic_and_constant_returns_have_zero_width():
    assert block_mean_interval([.02] * 100) == pytest.approx([.02, .02])
    values = np.arange(100) / 10000
    assert block_mean_interval(values) == block_mean_interval(values)
    assert block_mean_interval([1, 2]) is None


def test_intraday_labels_and_partial_window_boundaries_are_rejected():
    panel = build_panel({'A': frame(np.full(14, 100.))})
    predictions = pl.DataFrame(dict(date=[datetime(2024, 1, 2, 23, 59)],
                                    asset=['A'], predicted_net_return=[.05]))
    with pytest.raises(ValueError, match='midnight'):
        prediction_scores(panel, predictions)
    with pytest.raises(ValueError):
        simulate_opportunities(panel, np.ones(panel.opens.shape), 1, 0.,
                               '2024-01-01T12:00', '2024-01-08T12:00')
    with pytest.raises(ValueError):
        simulate_opportunities(panel, np.ones(panel.opens.shape), 1, 0., '2023-12-31', '2024-01-15')


def test_net_liquidation_marks_reserve_exit_costs_and_expose_budget_block():
    panel = build_panel({'A': frame(np.full(14, 100.))})
    scores = np.full(panel.opens.shape, np.nan)
    scores[0] = 1
    report, _, trades, daily = simulate_opportunities(panel, scores, 7, .5, '2024-01-01', '2024-01-15')
    assert daily[1]['equity_usd'] == pytest.approx(1500 + trades[0]['net_pnl_usd'])
    assert daily[1]['gross_equity_usd'] > daily[1]['equity_usd']
    assert report['blocked_by_budget_days'] == 0
    assert report['first_underfunded_date'] is None


def test_exit_signal_is_known_at_close_and_executes_following_open():
    panel = build_panel({'A': frame(np.arange(100., 114.))})
    scores = np.full(panel.opens.shape, np.nan)
    scores[0] = 1
    exits = np.zeros(panel.opens.shape, bool)
    exits[2] = True
    _, _, trades, _ = simulate_opportunities(panel, scores, 7, .5, '2024-01-01', '2024-01-15', exit_signals=exits)
    assert trades[0]['entry_date'] == '2024-01-02'
    assert trades[0]['exit_date'] == '2024-01-04'
    assert trades[0]['exit_reason'] == 'close_signal_next_open'


def test_qualification_cannot_ignore_configured_exposure_requirement():
    report = dict(completed_trades=60, full_calendar_weeks=104, exposure_fraction=.01,
                  intraday_drawdown_upper_bound=.1, mean_weekly_return=.03, net_pnl_by_year={'2024': 100})
    result = qualification(report, minimum_exposure=.1)
    assert not result['meets_observed_requirements']
    assert result['failures'] == ['insufficient_exposure']


def test_explicit_default_bankroll_preserves_all_results():
    panel = build_panel({'A': frame(np.arange(100., 130.))})
    args = (panel, np.ones(panel.opens.shape), 3, 0., '2024-01-01', '2024-01-31')
    assert simulate_opportunities(*args) == simulate_opportunities(*args, initial_cash=1500.)
    assert simulate_opportunities(*args, capital=2000.) == simulate_opportunities(
        *args, capital=2000., initial_cash=2000.)


def test_reserve_keeps_fixed_tickets_and_calendar_denominator_with_account_pnl():
    panel = build_panel({'A': frame(np.arange(100., 125.), date(2023, 12, 27))})
    args = (panel, np.ones(panel.opens.shape), 2, 0., '2023-12-28', '2024-01-21')
    baseline, base_weeks, base_trades, base_daily = simulate_opportunities(*args, fee=.001)
    report, weeks, trades, daily = simulate_opportunities(*args, initial_cash=5000., fee=.001)
    assert trades == base_trades
    assert [w['net_pnl_usd'] for w in weeks] == pytest.approx([w['net_pnl_usd'] for w in base_weeks])
    assert all(t['budget_usd'] == 1500 for t in trades)
    assert report['starting_cash_usd'] == 5000
    assert report['trade_cap_usd'] == report['capital_usd'] == 1500
    assert report['target_weekly_pnl_usd'] == 30
    for row, base in zip(daily, base_daily):
        assert row['equity_usd'] - base['equity_usd'] == pytest.approx(3500)
        assert row['cash_usd'] - base['cash_usd'] == pytest.approx(3500)
    assert daily[0]['equity_usd'] < 5000  # entry costs in first daily increment
    assert report['total_net_pnl_usd'] == pytest.approx(baseline['total_net_pnl_usd'])
    assert report['total_net_pnl_usd'] == pytest.approx(sum(t['net_pnl_usd'] for t in trades))
    assert daily[-1]['cash_usd'] == pytest.approx(5000 + report['total_net_pnl_usd'])
    assert report['full_week_net_pnl_usd'] + report['partial_week_net_pnl_usd'] == pytest.approx(
        report['total_net_pnl_usd'])
    assert sum(report['net_pnl_by_year'].values()) == pytest.approx(report['total_net_pnl_usd'])
    for year, pnl in report['net_pnl_by_year'].items():
        increments = np.diff([5000, *[r['equity_usd'] for r in daily]])
        assert pnl == pytest.approx(sum(v for r, v in zip(daily, increments) if r['date'].startswith(year)))
    for week in weeks:
        assert week['return_on_allocation'] == pytest.approx(week['net_pnl_usd'] / 1500)
    assert report['max_marked_drawdown_usd'] == pytest.approx(baseline['max_marked_drawdown_usd'])
    assert report['max_marked_drawdown'] < baseline['max_marked_drawdown']
    assert report['drawdown_on_trade_cap'] == pytest.approx(baseline['drawdown_on_trade_cap'])
    assert 'without improving deployed trade risk' in report['bankroll_note']


def test_reserve_funds_more_losses_without_deposits_or_raising_ticket_cap():
    panel = build_panel({'A': frame([100, 100, 50, 25, 12.5, 6.25, 6.25, 6.25])})
    args = (panel, np.ones(panel.opens.shape), 1, 0., '2024-01-01', '2024-01-09')
    small, _, small_trades, _ = simulate_opportunities(*args, fee=0, slippage=0)
    report, _, trades, daily = simulate_opportunities(*args, fee=0, slippage=0, initial_cash=3000.)
    assert len(small_trades) == 1
    assert small['first_underfunded_date'] == '2024-01-03'
    assert [t['budget_usd'] for t in trades] == [1500, 1500, 1500]
    assert report['first_underfunded_date'] == '2024-01-05'
    assert daily[-1]['cash_usd'] == 750
    assert report['total_net_pnl_usd'] == -2250
    assert report['max_marked_drawdown_usd'] == 2250
    assert report['max_marked_drawdown'] == .75
    assert report['drawdown_on_trade_cap'] == 1.5
    assert report['intraday_drawdown_on_trade_cap_upper_bound'] == pytest.approx(
        report['intraday_drawdown_upper_bound_usd'] / 1500)
    for row in daily:
        assert row['cash_usd'] >= 0
        assert row['position_cost_usd'] <= 1500
        assert row['equity_usd'] == row['cash_usd'] + row['position_market_value_usd']
    for trade in trades:
        prior_pnl = sum(t['net_pnl_usd'] for t in trades if t['exit_date'] <= trade['entry_date'])
        assert trade['budget_usd'] == min(1500, 3000 + prior_pnl)


@pytest.mark.parametrize('initial_cash', [500., 1000., 1200.])
def test_smaller_bankroll_can_stay_cash_or_fund_a_smaller_ticket(initial_cash):
    panel = build_panel({'A': frame(np.full(7, 100.))})
    report, weeks, trades, daily = simulate_opportunities(
        panel, np.ones(panel.opens.shape), 1, 0., '2024-01-01', '2024-01-08',
        fee=0, slippage=0, initial_cash=initial_cash)
    assert report['total_net_pnl_usd'] == 0
    assert report['max_marked_drawdown'] == 0
    assert weeks[0]['net_pnl_usd'] == 0
    assert daily[-1]['cash_usd'] == initial_cash
    if initial_cash < 1000:
        assert not trades
        assert report['blocked_by_budget_days'] == 7
    else:
        assert trades
        assert all(t['budget_usd'] == initial_cash for t in trades)


@pytest.mark.parametrize('initial_cash', [0., -1., np.nan, np.inf, -np.inf])
def test_invalid_initial_cash_is_rejected(initial_cash):
    panel = build_panel({'A': frame(np.full(7, 100.))})
    with pytest.raises(ValueError, match='budget'):
        simulate_opportunities(panel, np.ones(panel.opens.shape), 1, 0., '2024-01-01', '2024-01-08',
                               initial_cash=initial_cash)
