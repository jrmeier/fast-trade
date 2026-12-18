"""Boundary cases for daily forecasts, flow events and funded simulations."""
from datetime import date, datetime
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from fast_trade.ml import daily_expected_return as expected
from fast_trade.ml import daily_flow_events as flow
from fast_trade.ml import daily_forecast as forecast
from fast_trade.ml import weekly_portfolio as weekly
from fast_trade.ml.multi_ticket_portfolio import simulate_multi_ticket
from test.test_daily_flow_events import fixture as flow_history
from test.test_daily_forecast import frame as bars


def estimate(frames, external=None, start='2018-04-01', **options):
    return expected.forecast_expected_returns(
        frames, {'model': 'ridge', **options}, start, '2018-04-03', external)


@pytest.mark.parametrize('options, message', [
    ({'start': datetime(2018, 4, 1, 12)}, 'timezone-free midnight'),
    ({'start': '2018-04-03'}, 'start must precede stop'),
    ({'deadline_utc': '2000-01-01T00:00:00Z'}, 'deadline expired'),
    ({'min_training_dates': 0}, 'min_training_dates'),
    ({'btc_asset': 'missing'}, 'btc_asset'),
    ({'external_columns': ['close']}, 'unique new feature names'),
    ({'external_columns': ['signal']}, 'require an external feature table'),
])
def test_estimate_rejects_invalid_request(options, message):
    error = TimeoutError if 'deadline_utc' in options else ValueError
    with pytest.raises(error, match=message):
        estimate({'A': bars(100)}, **options)


def test_estimate_requires_named_assets_and_numeric_bars():
    with pytest.raises(ValueError, match='keyed by asset name'):
        estimate({'': bars(1)})
    with pytest.raises(ValueError, match='nonempty daily'):
        estimate({'A': bars(0)})
    with pytest.raises(ValueError, match='numeric OHLCV'):
        estimate({'A': bars(1).with_columns(volume=pl.lit('unknown'))})


def test_external_eligibility_requires_typed_metadata():
    external = pl.DataFrame(dict(asset=['A'], date=[date(2018, 4, 1)], source_day=[date(2018, 3, 31)],
                                 available_at=[date(2018, 4, 2)], feature_valid=[True]))
    frames = {'A': bars(100)}
    with pytest.raises(ValueError, match='availability metadata'):
        estimate(frames, external.drop('available_at'))
    with pytest.raises(ValueError, match='nonnull Date'):
        estimate(frames, external.with_columns(source_day=pl.lit(None, dtype=pl.Date)))
    with pytest.raises(ValueError, match='must be boolean'):
        estimate(frames, external.with_columns(feature_valid=pl.lit(1)))


@pytest.mark.parametrize('failure', [True, False])
def test_per_asset_estimate_audits_fit_and_prediction_failures(monkeypatch, failure):
    model = Mock()
    if failure:
        model.fit.side_effect = np.linalg.LinAlgError('singular')
    else:
        model.fit.return_value.predict.return_value = [np.inf, .01]
    monkeypatch.setattr(expected, '_model', lambda name, seed: model)
    rows, audits = estimate({'active': bars(100), 'expired': bars(40)}, pooled=False)
    assert [a['asset'] for a in audits] == ['active']
    assert rows['asset'].to_list() == ['active', 'active']
    if failure:
        assert audits[0]['error'] == 'singular'
        assert rows['status'].to_list() == ['fit_failed', 'fit_failed']
        assert rows['predicted_net_return'].null_count() == 2
    else:
        assert audits[0]['status'] == 'ok'
        assert rows['status'].to_list() == ['nonfinite_prediction', 'ok']
        assert rows['predicted_net_return'].to_list() == [None, .01]


def test_events_require_unique_days_and_full_prior_history():
    history = flow_history(80)
    with pytest.raises(ValueError, match='Duplicate asset/day'):
        flow.build_events(pl.concat([history, history.head(1)]))
    with pytest.raises(ValueError, match='No full 60-day'):
        flow.build_events(history)


@pytest.fixture
def panel():
    return weekly.build_panel({'A': bars(6)})


def test_common_events_require_unique_known_decisions(panel):
    event = pl.DataFrame({'asset': ['A'], 'date': [date(2018, 1, 1)]})
    with pytest.raises(ValueError, match='absent from price panel'):
        flow.common_events(event.with_columns(asset=pl.lit('B')), panel)
    with pytest.raises(ValueError, match='Duplicate event'):
        flow.common_events(pl.concat([event, event]), panel)
    with pytest.raises(ValueError, match='Unknown policy'):
        flow.event_scores(event, panel, 'unknown')


def test_conditional_events_need_observed_exits_strictly_before_stop(panel):
    events = bars(6).select(pl.col('date').cast(pl.Date)).with_columns(
        asset=pl.lit('A'), absorption=pl.lit(True), source_day=pl.col('date') - pl.duration(days=1))
    rows = flow.conditional_events(events, panel, 'absorption', 2, '2018-01-03', '2018-01-06', 0)
    assert [(r['entry_date'], r['exit_date']) for r in rows] == [('2018-01-03', '2018-01-05')]
    with pytest.raises(ValueError, match='integer bootstrap'):
        flow.conditional_summary(rows, '2018-01-03', '2018-01-06', draws=0)
    with pytest.raises(ValueError, match='Invalid event date'):
        flow.conditional_summary(rows, '2018-01-04', '2018-01-06')


def test_forecast_requires_dense_bars_valid_costs_and_two_classes():
    with pytest.raises(ValueError, match='dense'):
        forecast.prepare(bars(366).filter(pl.col('date') != datetime(2018, 2, 1)), 3, 0, 0, 0)
    with pytest.raises(ValueError, match='horizon or costs'):
        forecast.prepare(bars(365), 3, 1, 0, 0)
    with pytest.raises(ValueError, match='Insufficient history for 2019'):
        forecast.forecast(bars(), 3, 'ridge_return_10', [2019], 0, 0, 0)
    with pytest.raises(ValueError, match='Both target classes required before 2020'):
        forecast.forecast(bars(), 3, 'ridge_return_10', [2020], 0, 0, 1)


def test_ridge_calibration_precedes_forecast_and_includes_unmatured_tail():
    probabilities, labels, (audit,) = forecast.forecast(bars(1096), 3, 'ridge_return_10', [2020], .001, .0002, 0)
    assert audit['maximum_training_label_date'] == '2019-07-04'
    assert audit['maximum_calibration_label_date'] == '2019-12-31'
    assert audit['test_first_date'] == '2020-01-01'
    assert np.isnan(probabilities[:730]).all()
    assert np.all((probabilities[730:] >= 0) & (probabilities[730:] <= 1))
    assert np.isnan(labels[-4:]).all()


def test_weekly_score_caps_return_and_penalizes_losses():
    report = dict(completed_trades=30, full_calendar_weeks=52, mean_weekly_return=.1,
                  target_week_fraction=.5, max_marked_drawdown=.1, losing_week_fraction=.25)
    assert forecast.weekly_score(report) == pytest.approx(.02 + .01 - .025 - .005)


def test_panels_require_overlapping_assets():
    with pytest.raises(ValueError, match='At least one asset'):
        weekly.build_panel({})
    with pytest.raises(ValueError, match='do not overlap'):
        weekly.build_panel({'A': bars(2), 'B': bars(4).tail(2)})


def test_predictions_align_midnight_and_reject_invalid_dates(panel):
    prediction = pl.DataFrame(dict(date=[datetime(2018, 1, 2)], asset=['A'], predicted_net_return=[.1]))
    scores = weekly.prediction_scores(panel, prediction)
    np.testing.assert_equal(scores[:, 0], [np.nan, .1, np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(ValueError, match='predicted_net_return'):
        weekly.prediction_scores(panel, prediction.drop('predicted_net_return'))
    with pytest.raises(ValueError, match='daily date label'):
        weekly.prediction_scores(panel, prediction.with_columns(date=pl.lit(2)))


def test_below_threshold_is_distinct_from_missing_signal(panel):
    scores = np.zeros_like(panel.opens)
    args = (panel, scores, 1, .5, '2018-01-01', '2018-01-07')
    with pytest.raises(ValueError, match='boolean matrix'):
        weekly.simulate_opportunities(*args, exit_signals=scores)
    report, _, trades, days = weekly.simulate_opportunities(*args)
    assert not trades
    assert [d['flat_reason'] for d in days] == ['no_forecast', *['below_threshold'] * 4, 'terminal_horizon']
    assert report['no_signal_days'] == 5


@pytest.mark.parametrize('simulate', [weekly.simulate_opportunities, simulate_multi_ticket])
def test_portfolio_rejects_nonfinite_equity_even_with_finite_prices(simulate):
    extreme = bars(3).with_columns(high=pl.lit(1e308), close=pl.lit(1e308))
    panel = weekly.build_panel({'A': extreme})
    with np.errstate(over='ignore'), pytest.raises(AssertionError, match='nonfinite or insolvent'):
        simulate(panel, np.ones_like(panel.opens), 1, .5, '2018-01-01', '2018-01-04')


def test_daily_simulation_requires_matching_predictions():
    with pytest.raises(ValueError, match='predictions'):
        forecast.simulate(bars(6), np.ones(5), 1, .5, '2018-01-01', '2018-01-07')


@pytest.mark.parametrize('simulate', [forecast.simulate, weekly.simulate_opportunities, simulate_multi_ticket])
def test_simulation_cannot_report_open_position_after_exit_index_overflow(panel, simulate):
    # Adding a positive entry index to this horizon wraps the scheduled exit to a negative index.
    source, scores = (bars(6), np.ones(6)) if simulate is forecast.simulate else (panel, np.ones_like(panel.opens))
    with np.errstate(over='ignore'), pytest.raises(AssertionError, match='must end flat'):
        simulate(source, scores, np.iinfo(np.intp).max, .5, '2018-01-01', '2018-01-07')


def test_common_events_keep_only_complete_dates_inside_panel():
    panel = weekly.build_panel({'A': bars(3), 'B': bars(3)})
    events = pl.DataFrame({
        'asset': ['A', 'B', 'A', 'A', 'B'],
        'date': [date(2018, 1, day) for day in (1, 1, 2, 4, 4)],
    })
    assert flow.common_events(events, panel).sort('asset').equals(events.head(2))
