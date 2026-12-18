from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.daily_flow_events import build_events, event_scores, conditional_events, conditional_summary
from fast_trade.ml.weekly_portfolio import build_panel, simulate_opportunities


def fixture(n=200):
    rows = []
    for i in range(n):
        day = date(2020, 1, 1) + timedelta(days=i)
        rows.append(dict(asset='BTC', day=day, available_at=day + timedelta(days=2), eligible=True,
                         status='valid', close=100. + i, base_volume=100., quote_volume=10000.,
                         trade_count=100, buy_base_volume=50., buy_quote_volume=5000. + 100 * np.sin(i),
                         zero_volume_minutes=0))
    return pl.DataFrame(rows)


def test_prior_history_causal_dates_delay_and_units():
    daily = fixture()
    events = build_events(daily)
    assert events['source_day'][0] == date(2020, 1, 1) + timedelta(days=80)
    assert events['date'][0] == events['source_day'][0] + timedelta(days=1)
    delayed = build_events(daily, 1)
    assert delayed['date'][0] == events['date'][0] + timedelta(days=1)
    changed = daily.with_columns(pl.when(pl.col('day') >= date(2020, 5, 1)).then(1.)
                                 .otherwise(pl.col('close')).alias('close'))
    assert build_events(changed).filter(pl.col('source_day') < date(2020, 5, 1)).equals(
        events.filter(pl.col('source_day') < date(2020, 5, 1)))
    scaled = daily.with_columns(pl.col('quote_volume') * 100, pl.col('buy_quote_volume') * 100)
    assert np.allclose(build_events(scaled)['flow_surprise'], events['flow_surprise'])
    current = daily.with_columns(pl.when(pl.col('day') == events['source_day'][0]).then(9000.)
                                 .otherwise(pl.col('buy_quote_volume')).alias('buy_quote_volume'))
    assert build_events(current)['flow_q20'][0] == events['flow_q20'][0]


@pytest.mark.parametrize('missing', [True, False])
def test_gap_breaks_history(missing):
    daily = fixture(250)
    gap = date(2020, 4, 10)
    daily = daily.filter(pl.col('day') != gap) if missing else daily.with_columns(
        (pl.col('day') != gap).alias('eligible'))
    events = build_events(daily)
    after = events.filter(pl.col('source_day') > gap)
    assert after['source_day'][0] == gap + timedelta(days=81)


def test_nextopen_funded_costs_and_rank():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(10)]
    frame = pl.DataFrame(dict(date=days, open=[100.] * 10, high=[102.] * 10,
                              low=[98.] * 10, close=[101.] * 10, volume=[1.] * 10))
    panel = build_panel({'ETH': frame, 'BTC': frame})
    events = pl.DataFrame([dict(asset=a, source_day=days[0], date=days[1], absorption=True,
                                low_severity=2.) for a in ('ETH', 'BTC')])
    scores = event_scores(events, panel, 'absorption')
    report, _, trades, _ = simulate_opportunities(panel, scores, 3, 0., str(days[0]), '2020-01-11')
    assert len(trades) == 1
    assert trades[0]['asset'] == 'BTC'
    assert trades[0]['entry_date'] == str(days[2])
    assert trades[0]['exit_date'] == str(days[5])
    expected = (1 - .0002) * (1 - .009) / ((1 + .0002) * (1 + .009)) - 1
    assert trades[0]['net_return'] == pytest.approx(expected)
    rows = conditional_events(events, panel, 'absorption', 3, str(days[0]), '2020-01-11', .009)
    assert rows[0]['net_return'] == pytest.approx(expected)
    assert report['total_net_pnl_usd'] == pytest.approx(1500 * expected)


def test_sparse_event_intervals_disclose_undefined_draws():
    rows = [dict(entry_date='2020-06-01', gross_return=.04, net_return=.02)]
    result = conditional_summary(rows, '2020-01-01', '2021-01-01')
    assert result['net_mean_95pct_calendar_block_interval'] == pytest.approx([.02, .02])
    assert result['bootstrap_undefined_draws'] > 0
    assert result['bootstrap_finite_draws'] + result['bootstrap_undefined_draws'] == 2000
    assert result['bootstrap_status'] == 'conditional_on_positive_resampled_event_count'
    empty = conditional_summary([], '2020-01-01', '2021-01-01')
    assert empty['bootstrap_undefined_draws'] == 2000
    assert empty['net_mean_95pct_calendar_block_interval'] is None
    short = conditional_summary([], '2020-01-01', '2020-01-14')
    assert short['bootstrap_executed_draws'] == 0


def test_later_arriving_history_is_rejected_by_fixed_lag_protocol():
    daily = fixture().with_columns(pl.when(pl.col('day') == date(2020, 2, 1))
                                   .then(pl.col('available_at') + pl.duration(days=120))
                                   .otherwise(pl.col('available_at')).alias('available_at'))
    with pytest.raises(ValueError, match='uniform'):
        build_events(daily)
