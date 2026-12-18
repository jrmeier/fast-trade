from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fast_trade.ml.daily_residual_events import build_residual_events


def frame(returns, volumes=None, start=0):
    closes = 100 * np.cumprod(np.r_[1., 1 + np.asarray(returns)])
    return pl.DataFrame({'date': [date(2024, 1, 1) + timedelta(days=start + i) for i in range(len(closes))],
                         'open': closes, 'high': closes * 1.01, 'low': closes * .99, 'close': closes,
                         'volume': np.full(len(closes), 100.) if volumes is None else volumes})


def data(n=85):
    rng = np.random.default_rng(42)
    return {a: frame(rng.normal(0, .025, n)) for a in ('A', 'B', 'C')}


def row(events, t, asset='A'):
    return events.filter((pl.col('date') == date(2024, 1, 1) + timedelta(days=t))
                         & (pl.col('asset') == asset)).row(0, named=True)


def test_hand_ols_and_raw_control_exclude_current_point():
    frames = data()
    events = build_residual_events(frames)
    returns = {a: f['close'].to_numpy()[1:] / f['close'].to_numpy()[:-1] - 1 for a, f in frames.items()}
    t = 70
    y = returns['A'][t - 61:t - 1]
    x = (returns['B'] + returns['C']) / 2
    design = np.column_stack([np.ones(60), x[t - 61:t - 1]])
    intercept, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    sd = np.std(y - design @ np.array([intercept, beta]), ddof=1)
    expected = (returns['A'][t - 1] - intercept - beta * x[t - 1]) / sd
    actual = row(events, t)
    assert actual['residual_z'] == pytest.approx(expected)
    assert actual['raw_return_z'] == pytest.approx((returns['A'][t - 1] - y.mean()) / y.std(ddof=1))
    # A large same-day own shock changes neither peer return nor the training fit.
    changed = dict(frames)
    changed['A'] = frames['A'].with_columns([
        pl.when(pl.col('date') == actual['date']).then(pl.col(c) * .8).otherwise(pl.col(c)).alias(c)
        for c in ('open', 'high', 'low', 'close')])
    shock = row(build_residual_events(changed), t)
    new_return = changed['A']['close'][t] / changed['A']['close'][t - 1] - 1
    assert shock['residual_z'] == pytest.approx((new_return - intercept - beta * x[t - 1]) / sd)
    assert shock['entry_score'] == pytest.approx(-shock['residual_z'])
    assert shock['exit_signal'] is False


def test_future_prices_and_volume_cannot_change_earlier_rows():
    frames = data()
    cutoff = date(2024, 3, 12)
    changed = {a: f.with_columns([
        pl.when(pl.col('date') > cutoff).then(pl.col(c) * 1.5).otherwise(pl.col(c)).alias(c)
        for c in ('open', 'high', 'low', 'close', 'volume')]) for a, f in frames.items()}
    assert_frame_equal(build_residual_events(frames).filter(pl.col('date') <= cutoff),
                       build_residual_events(changed).filter(pl.col('date') <= cutoff))


def test_volume_uses_only_prior_days_and_equality_passes():
    frames = data()
    volumes = np.full(86, 100.)
    volumes[66:70] = [1., 3., 5., 7.]
    volumes[70] = 4.
    frames['A'] = frames['A'].with_columns(pl.Series('volume', volumes))
    result = build_residual_events(frames, volume_window=4)
    assert row(result, 70)['volume_pass'] is True
    volumes[70] = 3.5  # Below prior median 4, but above median including today 3.5.
    frames['A'] = frames['A'].with_columns(pl.Series('volume', volumes))
    assert row(build_residual_events(frames, volume_window=4), 70)['volume_pass'] is False
    assert row(result, 3)['volume_pass'] is None


def test_warmup_and_degenerate_windows_are_explicit():
    frames = data()
    events = build_residual_events(frames)
    for t in (0, 59, 60):
        r = row(events, t)
        assert r['status'] == 'insufficient_history'
        assert r['residual_z'] is r['entry_score'] is r['exit_signal'] is None
    assert row(events, 61)['status'] == 'available'
    same = {'A': frames['A'], 'B': frames['A']}
    assert row(build_residual_events(same), 61)['status'] == 'degenerate_residual_variance'
    constant = {'A': frame(np.zeros(85)), 'B': frame(np.zeros(85))}
    r = row(build_residual_events(constant), 61)
    assert r['status'] == 'degenerate_market_variance'
    assert r['raw_status'] == 'degenerate_raw_variance'
    assert r['residual_z'] is r['raw_return_z'] is r['exit_signal'] is None


def test_calendar_intersection_and_missing_observations():
    frames = data()
    frames['B'] = frames['B'].slice(5, 77)
    events = build_residual_events(frames)
    assert events.height == 77 * 3
    assert events['date'].min() == date(2024, 1, 6)
    assert row(events, 65)['status'] == 'insufficient_history'
    assert row(events, 66)['status'] == 'available'
    frames['B'] = frames['B'].filter(pl.col('date') != date(2024, 2, 1))
    with pytest.raises(ValueError, match='calendar'):
        build_residual_events(frames)


@pytest.mark.parametrize('column,value', [('close', None), ('volume', float('nan')), ('volume', 0.)])
def test_invalid_data_rejected(column, value):
    frames = data()
    frames['B'] = frames['B'].with_columns(
        pl.when(pl.col('date') == date(2024, 2, 1)).then(pl.lit(value)).otherwise(pl.col(column)).alias(column))
    with pytest.raises(ValueError):
        build_residual_events(frames)


@pytest.mark.parametrize('kwargs', [{'lookback': 2}, {'lookback': 3.5}, {'volume_window': 0},
                                    {'z_threshold': 0}, {'z_threshold': float('nan')}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        build_residual_events(data(), **kwargs)


def test_requires_peers():
    with pytest.raises(ValueError, match='two assets'):
        build_residual_events({'A': frame([.01, .02])})


def test_entry_and_exit_gates_and_short_volume_history():
    events = build_residual_events(data(), z_threshold=.1)
    available = events.filter(pl.col('status') == 'available').to_dicts()
    assert any(r['exit_signal'] for r in available)
    assert any(r['entry_score'] is not None for r in available)
    for r in available:
        assert r['exit_signal'] == (r['residual_z'] >= 0)
        expected = -r['residual_z'] if r['residual_z'] <= -.1 and r['volume_pass'] else None
        assert r['entry_score'] == expected
    unavailable_volume = build_residual_events(data(), volume_window=100)
    assert unavailable_volume['entry_score'].null_count() == unavailable_volume.height
    assert row(unavailable_volume, 61)['status'] == 'available'


def test_constant_own_return_does_not_produce_residual_signal():
    frames = data()
    frames['A'] = frame(np.full(85, .01))
    r = row(build_residual_events(frames), 70)
    assert r['status'] == 'degenerate_residual_variance'
    assert r['raw_status'] == 'degenerate_raw_variance'
    assert r['entry_score'] is r['raw_return_z'] is None
