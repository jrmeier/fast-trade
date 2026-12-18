from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from scripts.probe_session_fee_hurdle import monthly_estimates, qualify_sessions
from scripts import probe_session_fee_hurdle as pilot


def test_monthly_fit_is_matured_common_calendar_and_cost_adjusted():
    sessions = [dict(day=str(date(2025, 1, 1) + timedelta(days=i)), session_hour=h,
                     gross_return=.004 if h == 12 else .001)
                for i in range(150) for h in (0, 6, 12, 18)]
    primary = monthly_estimates(sessions, last_month='2025-04')
    assert primary[0]['selected_session_hour'] is None
    assert primary[0]['training_days'] == 89
    assert primary[0]['latest_training_day'] == '2025-03-30'
    free = monthly_estimates(sessions, last_month='2025-04', fee=0)
    assert free[0]['selected_session_hour'] == 12
    for row in sessions:
        if row['day'] >= '2025-03-31':
            row['gross_return'] = 10
    assert primary == monthly_estimates(sessions, last_month='2025-04')


def test_short_history_abstains():
    sessions = [dict(day='2025-03-15', session_hour=h, gross_return=.05) for h in (0, 6, 12, 18)]
    result = monthly_estimates(sessions, last_month='2025-04')
    assert result[0]['status'] == 'insufficient_support'


def test_price_qualification_rejects_bad_days_and_preserves_session_timing():
    n = 2880
    opens = 100 + np.arange(n) / 10000
    minutes = pl.DataFrame(dict(date=[datetime(2025, 1, 1) + timedelta(minutes=i) for i in range(n)],
                                open=opens, high=opens + .01, low=opens - .01, close=opens, volume=np.ones(n)))
    daily = minutes.group_by_dynamic('date', every='1d').agg(
        pl.col('open').first(), pl.col('high').max(), pl.col('low').min(), pl.col('close').last(),
        pl.col('volume').sum())
    audits, sessions = qualify_sessions(minutes, daily)
    assert sum(a['eligible'] for a in audits) == 2
    assert len(sessions) == 7
    assert sessions[0]['entry'] == '2025-01-01T00'
    assert sessions[0]['exit'] == '2025-01-01T06'
    assert sessions[0]['gross_return'] == pytest.approx(opens[360] / opens[0] - 1)
    bad = daily.with_columns(pl.when(pl.col('date').dt.day() == 1).then(1.)
                             .otherwise(pl.col('open')).alias('open'))
    audits, sessions = qualify_sessions(minutes, bad)
    assert sum(a['eligible'] for a in audits) == 1
    assert all(r['day'] == '2025-01-02' for r in sessions)


def test_qualification_crossing_deadline_does_not_start_forecasts(tmp_path, monkeypatch):
    script = tmp_path / 'scripts/probe_session_fee_hurdle.py'
    script.parent.mkdir()
    script.write_text('# isolated test source\n')
    for relative in ('coinbase/BTC-USD.parquet',
                     'reports/weekly_target_72h_20261028/20261028T011621Z-monthly-returns/inputs/BTC.parquet'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({'x': [1]}).write_parquet(path)
    state = {'expired': False}

    def cutoff():
        if state['expired']:
            raise TimeoutError('Campaign deadline expired')

    def slow(*args):
        state['expired'] = True
        return [], []

    monkeypatch.setenv('ARCHIVE_PATH', str(tmp_path))
    monkeypatch.setattr(pilot, '__file__', str(script))
    monkeypatch.setattr(pilot, 'check_deadline', cutoff)
    monkeypatch.setattr(pilot, 'qualify_sessions', slow)
    output = tmp_path / 'output'
    with pytest.raises(TimeoutError, match='deadline'):
        pilot.main(output)
    assert (output / 'day_quality.json').exists()
    assert not (output / 'monthly_estimates.json').exists()
    assert not (output / 'completion.json').exists()
