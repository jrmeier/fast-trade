from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.daily_forecast import prepare, simulate, weekly_score, year_masks
from fast_trade.ml.legacy_evolution.evaluation import score_candidate


def frame(days=1100):
    price = 100 * np.exp(.0003 * np.arange(days) + .05 * np.sin(np.arange(days) / 8))
    return pl.DataFrame({
        'date': [datetime(2018, 1, 1) + timedelta(days=i) for i in range(days)],
        'open': price, 'high': price * 1.02, 'low': price * .98,
        'close': price * 1.001, 'volume': 1000 + 100 * np.cos(np.arange(days) / 13),
    })


def test_forward_targets_use_following_open_and_matured_labels():
    data = frame()
    features, labels, maturity = prepare(data, 3, .006, .0002, .02)
    opens = data['open'].to_numpy()
    expected = opens[104] / opens[101] * .994 * .9998 / (1.006 * 1.0002) - 1
    assert labels[100] == (expected >= 1.02**(3 / 7) - 1)
    assert maturity[100] == np.datetime64('2018-04-15')
    assert np.isnan(labels[-4:]).all()
    dates = data['date'].to_numpy().astype('datetime64[D]')
    train, calibration, test = year_masks(dates, maturity, np.isfinite(labels), 2020)
    assert maturity[train].max() < dates[calibration].min()
    assert maturity[calibration].max() < np.datetime64('2020-01-01')
    assert dates[test].min() >= np.datetime64('2020-01-01')
    changed = data.with_columns(pl.when(pl.int_range(pl.len()) > 200)
                                .then(pl.col('close') * 10).otherwise(pl.col('close')).alias('close'))
    later_features, _, _ = prepare(changed, 3, .006, .0002, .02)
    np.testing.assert_allclose(features[:201], later_features[:201], equal_nan=True)


def test_execution_is_next_open_and_self_financing_after_fees():
    data = frame()
    probabilities = np.full(len(data), np.nan)
    probabilities[30] = .8
    start, stop = str(data['date'][31].date()), str(data['date'][50].date())
    report, weeks, trades, daily = simulate(data, probabilities, 3, .7, start, stop)
    assert len(trades) == 1
    trade = trades[0]
    assert trade['entry_date'] == str(data['date'][31].date())
    assert trade['exit_date'] == str(data['date'][34].date())
    expected = 1500 / (data['open'][31] * 1.0002 * 1.006) * data['open'][34] * .9998 * .994
    assert trade['budget_usd'] == 1500
    assert report['total_net_pnl_usd'] == pytest.approx(expected - 1500)
    assert not daily[-1]['position_open']
    assert all(w['return_on_allocation'] == pytest.approx(w['net_pnl_usd'] / 1500) for w in weeks)


def test_abstention_counts_cash_weeks_and_cannot_win_search():
    data = frame()
    report, weeks, trades, daily = simulate(data, np.zeros(len(data)), 3, .7,
                                           '2018-01-01', '2019-01-01')
    assert report['mean_weekly_return'] == 0
    assert report['target_week_fraction'] == 0
    assert report['abstention_fraction'] == 1
    assert report['full_calendar_weeks'] >= 51
    assert weekly_score(report) <= -1e6


def test_bankrupt_churner_cannot_beat_a_solvent_candidate():
    policy = {'weights': {'return_perc': .5, 'market_adjusted_return': .5,
                          'drawdown_metrics.max_drawdown_pct': -.25},
              'constraints': {'min_trades': 5, 'max_drawdown_pct': 30}}
    ruined = {'equity_final': 0, 'num_trades': 16538, 'return_perc': 0,
              'buy_and_hold_perc': 1, 'drawdown_metrics': {'max_drawdown_pct': -100}}
    good = {'equity_final': 1100, 'num_trades': 10, 'return_perc': 10,
            'buy_and_hold_perc': 1, 'drawdown_metrics': {'max_drawdown_pct': -5}}
    bad_score, rejected = score_candidate({'is': ruined, 'oos': ruined}, policy, 1000, bonus=100000)
    good_score, accepted = score_candidate({'is': good, 'oos': good}, policy, 1000)
    assert bad_score < -1e6 < good_score
    assert not rejected['feasible'] and accepted['feasible']


def test_risk_penalty_uses_drawdown_magnitude():
    policy = {'weights': {'drawdown_metrics.max_drawdown_pct': -1}, 'constraints': {}}
    good = dict(equity_final=1100, num_trades=10, buy_and_hold_perc=1,
                drawdown_metrics={'max_drawdown_pct': -5})
    worse = {**good, 'drawdown_metrics': {'max_drawdown_pct': -20}}
    a, _ = score_candidate({'is': good, 'oos': good}, policy, 1000)
    b, _ = score_candidate({'is': worse, 'oos': worse}, policy, 1000)
    assert a > b


@pytest.mark.parametrize('model_name', ['logistic_1', 'ridge_return_10', 'knn_25', 'svm_1',
                                        'gaussian_nb', 'regime_prior', 'trees_2_20',
                                        'extra_4_20', 'forest_4_20'])
def test_all_model_families_produce_finite_scores(model_name):
    from fast_trade.ml.daily_forecast import make_model, raw_scores
    rng = np.random.default_rng(17)
    x = rng.normal(size=(300, 7))
    y = (x[:, 0] + rng.normal(size=300) > 0).astype(int)
    model = make_model(model_name, 17).fit(x, y)
    scores = raw_scores(model, x[:20])
    assert scores.shape == (20, 1)
    assert np.isfinite(scores).all()


def test_every_feature_family_is_causal():
    from fast_trade.ml.daily_forecast import feature_matrix
    data = frame()
    changed = data.with_columns(pl.when(pl.int_range(pl.len()) > 200)
                                .then(pl.col('close') * 10).otherwise(pl.col('close')).alias('close'))
    for family in ('base', 'momentum', 'reversion', 'volatility', 'volume', 'calendar', 'all'):
        before, after = feature_matrix(data, family), feature_matrix(changed, family)
        np.testing.assert_allclose(before[:201], after[:201], equal_nan=True)
