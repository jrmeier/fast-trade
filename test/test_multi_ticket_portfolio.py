from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.multi_ticket_portfolio import simulate_multi_ticket
from fast_trade.ml.weekly_portfolio import build_panel, simulate_opportunities


def panel(days=24, assets=('A', 'B', 'C', 'D'), start=date(2025, 12, 22), varied=False):
    frames = {}
    for j, asset in enumerate(assets):
        opens = 100 + (np.sin(np.arange(days) * 1.7 + j) * 25 if varied else np.zeros(days))
        closes = opens * (1 + .1 * np.cos(np.arange(days) + j)) if varied else opens
        frames[asset] = pl.DataFrame(dict(
            date=[start + timedelta(days=i) for i in range(days)], open=opens,
            close=closes, high=np.maximum(opens, closes) * 1.05,
            low=np.minimum(opens, closes) * .95, volume=np.ones(days)))
    return build_panel(frames)


def run(p, scores, **kwargs):
    return simulate_multi_ticket(p, scores, kwargs.pop('horizon', 3), .1,
                                 str(p.dates[0]), str(p.dates[-1] + np.timedelta64(1, 'D')), **kwargs)


@pytest.mark.parametrize('rules', [{}, {'cooldown_days': 2}, {'close_stop': .05},
                                  {'close_take': .04}, {'signals': True}, {'initial_cash': 1050.}])
def test_single_exact_legacy_multiyear_gaps_and_fees(rules):
    p = panel(varied=True)
    scores = np.tile([.4, .3, .2, .1], (len(p.dates), 1))
    scores[3:6] = np.nan
    rules = rules.copy()
    if rules.pop('signals', False):
        signals = np.zeros_like(scores, dtype=bool)
        signals[::3] = True
        rules['exit_signals'] = signals
    expected = simulate_opportunities(p, scores, 3, .1, str(p.dates[0]),
                                      str(p.dates[-1] + np.timedelta64(1, 'D')), **rules)
    actual = run(p, scores, max_positions=1, **rules)
    assert actual[1] == expected[1]
    assert actual[2] == expected[2]
    assert [{k: row[k] for k in expected[3][0]} for row in actual[3]] == expected[3]
    assert {k: actual[0][k] for k in expected[0]} == expected[0]
    assert [{k: row[k] for k in expected[1][0]} for row in actual[1]] == expected[1]
    assert set(actual[0]['net_pnl_by_year']) == {'2025', '2026'}


def test_simultaneous_exits_and_independent_cash_ledger():
    p = panel(varied=True)
    scores = np.tile([.4, .3, .2, .1], (len(p.dates), 1))
    report, weeks, trades, daily = run(p, scores, initial_cash=5000.)
    assert len(daily[1]['positions']) == 3
    assert daily[1]['cash_usd'] == 500
    assert {t['exit_date'] for t in trades[:3]} == {str(p.dates[4])}
    assert report['maximum_capital_used_usd'] == 4500
    assert report['absolute_weekly_target_usd'] == 30
    cash = 5000.
    factor = .9998 * .991
    for row in daily:
        exiting = [t for t in trades if t['exit_date'] == row['date']]
        entering = [t for t in trades if t['entry_date'] == row['date']]
        cash += sum(t['budget_usd'] + t['net_pnl_usd'] for t in exiting)
        cash -= sum(t['budget_usd'] for t in entering)
        assert row['cash_usd'] == pytest.approx(cash)
        assert cash >= -1e-8
        assert row['equity_usd'] == pytest.approx(cash + sum(x['gross_mark_usd'] for x in row['positions']) * factor)
        assert len({x['asset'] for x in row['positions']}) == len(row['positions']) <= 3
        for pos in row['positions']:
            i = int(np.flatnonzero(p.dates == np.datetime64(row['date']))[0])
            assert pos['gross_mark_usd'] == pytest.approx(pos['quantity'] * p.closes[i, p.assets.index(pos['asset'])])
    assert not daily[-1]['positions']
    assert report['total_net_pnl_usd'] == pytest.approx(sum(t['net_pnl_usd'] for t in trades))
    assert all(w['return_on_account'] == w['net_pnl_usd'] / 5000 for w in weeks)


def test_held_top_score_skipped_ties_missing_forecasts_and_score_delay():
    p = panel(days=10)
    scores = np.full(p.opens.shape, np.nan)
    scores[0, 0] = .9
    scores[1] = [.9, .5, .5, .5]
    _, _, trades, daily = run(p, scores, initial_cash=5000., fee=0, slippage=0)
    assert not daily[0]['positions']
    assert [x['asset'] for x in daily[1]['positions']] == ['A']
    assert [x['asset'] for x in daily[2]['positions']] == ['A', 'B', 'C']
    assert [t['entry_date'] for t in trades] == [str(p.dates[1]), str(p.dates[2]), str(p.dates[2])]
    assert all(np.datetime64(t['entry_date']) == np.datetime64(t['decision_date']) + np.timedelta64(1, 'D') for t in trades)
    assert daily[6]['flat_reason'] == 'no_forecast'
    # A delayed forecast is used only on the following day, never backfilled.
    delayed = np.full_like(scores, np.nan)
    delayed[2] = scores[0]
    assert run(p, delayed, initial_cash=5000.)[2][0]['entry_date'] == str(p.dates[3])


@pytest.mark.parametrize('cash,count,costs', [(5000, 3, [1500, 1500, 1500]),
                                            (2500, 2, [1500, 1000]), (2499, 1, [1500]), (999, 0, [])])
def test_insufficient_cash_no_leverage(cash, count, costs):
    p = panel()
    scores = np.full(p.opens.shape, .2)
    _, _, _, daily = run(p, scores, initial_cash=cash)
    assert len(daily[1]['positions']) == count
    assert [x['cost_usd'] for x in daily[1]['positions']] == costs


def test_per_asset_cooldown_and_close_signal_simultaneous_exits():
    p = panel(days=14)
    scores = np.full(p.opens.shape, .2)
    signals = np.zeros_like(scores, dtype=bool)
    signals[1, :3] = True
    _, _, trades, daily = run(p, scores, initial_cash=5000., horizon=4,
                              cooldown_days=3, exit_signals=signals, fee=0, slippage=0)
    assert [t['exit_reason'] for t in trades[:3]] == ['close_signal_next_open'] * 3
    assert [x['asset'] for x in daily[2]['positions']] == ['D']
    assert [x['asset'] for x in daily[4]['positions']] == ['D']
    assert [x['asset'] for x in daily[5]['positions']] == ['A', 'B', 'D']


@pytest.mark.parametrize('rule,reason', [('close_stop', 'close_stop_next_open'),
                                       ('close_take', 'close_take_next_open')])
def test_multi_close_exit_rule_fills_next_open(rule, reason):
    p = panel(varied=True)
    scores = np.full(p.opens.shape, .2)
    _, _, trades, _ = run(p, scores, initial_cash=5000., horizon=6, **{rule: .01})
    assert any(t['exit_reason'] == reason for t in trades)
    for t in trades:
        i = int(np.flatnonzero(p.dates == np.datetime64(t['exit_date']))[0])
        assert t['exit_fill_price'] == pytest.approx(p.opens[i, p.assets.index(t['asset'])] * .9998)


@pytest.mark.parametrize('kwargs', [{'max_positions': x} for x in (0, 4, 1.5, True, np.nan, np.inf)] +
                         [{k: np.inf} for k in ('capital', 'initial_cash', 'fee', 'slippage',
                                               'horizon', 'cooldown_days', 'close_take', 'close_stop',
                                               'minimum_trade', 'weekly_target')])
def test_invalid_parameters(kwargs):
    p = panel()
    with pytest.raises(ValueError):
        run(p, np.full(p.opens.shape, .2), **kwargs)


def test_all_assets_cooldown_and_below_threshold():
    p = panel(assets=('A', 'B', 'C'))
    scores = np.full(p.opens.shape, .2)
    _, _, _, daily = run(p, scores, initial_cash=5000., cooldown_days=2)
    assert daily[4]['flat_reason'] == 'cooldown'
    assert daily[5]['flat_reason'] == 'cooldown'
    assert len(daily[6]['positions']) == 3
    scores[:] = .01
    assert run(p, scores)[3][1]['flat_reason'] == 'below_threshold'


def test_invalid_score_signal_shapes_and_nonfinite_threshold():
    p = panel()
    scores = np.full(p.opens.shape, .2)
    with pytest.raises(ValueError):
        run(p, scores[:, :2])
    with pytest.raises(ValueError):
        run(p, scores, exit_signals=scores)
    with pytest.raises(ValueError):
        simulate_multi_ticket(p, scores, 3, np.nan, str(p.dates[0]), str(p.dates[-1]))
