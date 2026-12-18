from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.daily_expected_return import FEATURES, _prepare, forecast_expected_returns


def bars(n=210, offset=0, scale=1.):
    t = np.arange(offset, offset + n)
    close = scale * (100 + .1 * t + 3 * np.sin(t / 7))
    opened = close * (1 + .003 * np.cos(t))
    return pl.DataFrame({'date': [date(2024, 1, 1) + timedelta(days=int(i)) for i in t],
                         'open': opened, 'high': np.maximum(close, opened) * 1.01,
                         'low': np.minimum(close, opened) * .99, 'close': close,
                         'volume': np.full(n, 100.)})


def config(**kwargs):
    return dict(model='ridge', horizon_days=3, training_days=90, pooled=True,
                fee_rate=.001, slippage_rate=.002, random_seed=42, **kwargs)


@pytest.mark.parametrize('model', ['ridge', 'huber', 'extra_trees', 'boosted'])
def test_future_prices_cannot_change_past(model):
    frames = {'BTCUSDT': bars(), 'ETHUSDT': bars(scale=2)}
    cfg = config()
    cfg['model'] = model
    before, _ = forecast_expected_returns(frames, cfg, '2024-04-01', '2024-06-01')
    changed = {a: f.with_columns(*[
        pl.when(pl.col('date') >= date(2024, 5, 15)).then(pl.col(c) * 1.5).otherwise(pl.col(c)).alias(c)
        for c in ['open', 'high', 'low', 'close']]) for a, f in frames.items()}
    after, _ = forecast_expected_returns(changed, cfg, '2024-04-01', '2024-06-01')
    assert before.filter(pl.col('date') < date(2024, 5, 15)).equals(
        after.filter(pl.col('date') < date(2024, 5, 15)))
    assert before['predicted_net_return'].null_count() == 0


def test_monthly_purge_chronology_and_midmonth_start():
    frames = {'BTCUSDT': bars(), 'ETHUSDT': bars(scale=2)}
    result, audits = forecast_expected_returns(frames, config(), '2024-04-15', '2024-06-01')
    data = _prepare(frames, 3, .001, .002)
    assert len(audits) == 2
    for audit in audits:
        fit = date.fromisoformat(audit['fit_date'])
        eligible = data.filter((pl.col('date') >= fit - timedelta(days=90)) &
                               (pl.col('date') < fit) & (pl.col('maturity') < fit)).drop_nulls(FEATURES)
        assert audit['training_rows'] == eligible.height
        assert audit['maximum_target_maturity'] < audit['fit_date']
        assert audit['last_training_date'] == str(fit - timedelta(days=5))
        assert audit['feature_names'] == FEATURES
    assert result['date'].min() == date(2024, 4, 15)
    assert result['date'].max() == date(2024, 5, 31)
    assert result['fit_date'][0] == date(2024, 4, 1)
    full, _ = forecast_expected_returns(frames, config(), '2024-04-01', '2024-06-01')
    assert result.equals(full.filter(pl.col('date') >= date(2024, 4, 15)))


def test_cost_math_and_target_maturity():
    frame = bars(50)
    data = _prepare({'BTC': frame}, 3, .01, .02)
    expected = frame['open'][4] / frame['open'][1] * .99 * .98 / (1.01 * 1.02) - 1
    assert data['target'][0] == pytest.approx(expected)
    assert data['maturity'][0] == date(2024, 1, 5)
    assert data['target'].tail(4).null_count() == 4
    zero = _prepare({'BTC': frame}, 3, 0., 0.)
    assert zero['target'][0] == pytest.approx(frame['open'][4] / frame['open'][1] - 1)


def test_relative_and_btc_features_use_exact_date_no_filling():
    btc, eth = bars(80), bars(80, offset=10, scale=2.)
    data = _prepare({'BTC': btc, 'ETH': eth}, 3, 0., 0.)
    day = date(2024, 2, 15)
    rows = data.filter(pl.col('date') == day)
    assert rows['relative_momentum_7'].sum() == pytest.approx(0., abs=1e-12)
    btc_momentum = btc['close'][45] / btc['close'][38] - 1
    assert rows['btc_momentum_7'].to_list() == pytest.approx([btc_momentum] * 2)
    late = data.filter((pl.col('asset') == 'ETH') & (pl.col('date') >= date(2024, 3, 21)))
    assert late.height > 0
    assert late['btc_momentum_7'].null_count() == late.height
    forecasts, _ = forecast_expected_returns({'BTC': btc, 'ETH': eth}, config(), '2024-03-21', '2024-03-31')
    assert set(forecasts['status']) == {'invalid_features'}
    assert forecasts['predicted_net_return'].null_count() == forecasts.height


def test_per_asset_and_invalid_rows_retained():
    cfg = config()
    cfg['pooled'] = False
    preds, audits = forecast_expected_returns({'AAA': bars(), 'BBB': bars(30, 90)}, cfg,
                                              '2024-04-01', '2024-05-01')
    assert len(audits) == 2
    assert {a['asset'] for a in audits} == {'AAA', 'BBB'}
    assert set(preds.filter(pl.col('asset') == 'AAA')['status']) == {'ok'}
    b = preds.filter(pl.col('asset') == 'BBB')
    assert b.height == 29
    assert b['predicted_net_return'].null_count() == 29
    assert set(b['status']) == {'invalid_features', 'insufficient_training'}
    assert _prepare({'AAA': bars()}, 3, 0, 0)['btc_available'].sum() == 0


@pytest.mark.parametrize('bad', [
    lambda f: f.reverse(),
    lambda f: f.filter(pl.col('date') != date(2024, 1, 10)),
    lambda f: f.with_columns(pl.lit(float('nan')).alias('close')),
    lambda f: f.with_columns(pl.lit(0.).alias('volume')),
    lambda f: f.with_columns((pl.col('close') * .5).alias('high')),
    lambda f: f.with_columns(pl.lit(None).alias('date')),
])
def test_reject_invalid_bars(bad):
    with pytest.raises(ValueError):
        forecast_expected_returns({'BTC': bad(bars())}, config(), '2024-04-01', '2024-05-01')


def test_empty_forecast_and_config_validation():
    result, audits = forecast_expected_returns({'BTC': bars()}, config(), '2025-01-01', '2025-02-01')
    assert result.height == 0 and audits == []
    assert result.schema['predicted_net_return'] == pl.Float64
    for key, value in [('model', 'classifier'), ('horizon_days', 0), ('pooled', 'yes'),
                       ('fee_rate', float('nan')), ('training_days', 1.5), ('random_seed', -1)]:
        cfg = config()
        cfg[key] = value
        with pytest.raises(ValueError):
            forecast_expected_returns({'BTC': bars()}, cfg, '2024-04-01', '2024-05-01')


def test_scaler_fit_uses_only_chronological_matured_rows(monkeypatch):
    from sklearn.preprocessing import StandardScaler

    frames = {'BTC': bars()}
    captured = []
    original = StandardScaler.fit

    def record(self, x, y=None, **kwargs):
        captured.append(x.copy())
        return original(self, x, y, **kwargs)

    monkeypatch.setattr(StandardScaler, 'fit', record)
    _, audits = forecast_expected_returns(frames, config(), '2024-04-15', '2024-06-01')
    data = _prepare(frames, 3, .001, .002)
    assert len(captured) == 2
    for actual, audit in zip(captured, audits):
        fit = date.fromisoformat(audit['fit_date'])
        expected = data.filter((pl.col('date') >= fit - timedelta(days=90)) &
                               (pl.col('date') < fit) & (pl.col('maturity') < fit)).drop_nulls(FEATURES)
        np.testing.assert_array_equal(actual, expected.select(FEATURES).to_numpy())


def test_current_high_low_and_volume_do_not_affect_features():
    frame = bars()
    changed = frame.with_columns((pl.col('high') * 2).alias('high'),
                                 (pl.col('low') / 2).alias('low'),
                                 (pl.col('volume') * 3).alias('volume'))
    original = _prepare({'BTC': frame}, 3, 0, 0)
    altered = _prepare({'BTC': changed}, 3, 0, 0)
    assert original.select(FEATURES).equals(altered.select(FEATURES))


def test_hyphen_btc_alias_and_pooled_unique_date_requirement():
    prepared = _prepare({'BTC-USD': bars()}, 3, 0, 0)
    assert prepared['btc_available'][28] == 1
    assert prepared['btc_available'][0] == 0
    frames = {f'asset_{i}': bars() for i in range(7)}
    cfg = config(min_training_dates=30)
    cfg['training_days'] = 9
    predictions, audits = forecast_expected_returns(frames, cfg, '2024-03-01', '2024-03-05')
    assert audits[0]['training_rows'] >= 30
    assert audits[0]['unique_training_dates'] < 30
    assert audits[0]['status'] == 'insufficient_training'
    assert predictions['predicted_net_return'].null_count() == len(predictions)


def external_table():
    frame = bars()
    return frame.select('date').with_columns(
        pl.lit('BTC').alias('asset'), (pl.col('date') - pl.duration(days=1)).alias('source_day'),
        (pl.col('date') + pl.duration(days=1)).alias('available_at'),
        (pl.col('date') != date(2024, 4, 5)).alias('feature_valid'),
        pl.Series('flow_test', np.sin(np.arange(len(frame)) / 11)))


def test_external_features_share_eligibility_and_are_causal():
    frames, table = {'BTC': bars()}, external_table()
    cfg = config()
    baseline, audit = forecast_expected_returns(frames, cfg, '2024-04-01', '2024-06-01', table)
    cfg['external_columns'] = ['flow_test']
    enriched, audits = forecast_expected_returns(frames, cfg, '2024-04-01', '2024-06-01', table)
    assert baseline['status'].equals(enriched['status'])
    assert enriched.filter(pl.col('date') == date(2024, 4, 5))['status'][0] == 'invalid_features'
    assert audits[0]['feature_names'] == FEATURES + ['flow_test']
    assert audit[0]['training_rows'] == audits[0]['training_rows']
    changed = table.with_columns(pl.when(pl.col('date') >= date(2024, 5, 15))
                                 .then(100.).otherwise(pl.col('flow_test')).alias('flow_test'))
    after, _ = forecast_expected_returns(frames, cfg, '2024-04-01', '2024-06-01', changed)
    assert enriched.filter(pl.col('date') < date(2024, 5, 15)).equals(
        after.filter(pl.col('date') < date(2024, 5, 15)))


def test_external_availability_cannot_arrive_after_decision_or_without_lag():
    table = external_table()
    for wrong in [table.with_columns((pl.col('date') + pl.duration(days=2)).alias('available_at')),
                  table.with_columns(pl.col('date').alias('available_at')),
                  table.with_columns(pl.col('date').alias('source_day'))]:
        with pytest.raises(ValueError, match='timing contract'):
            forecast_expected_returns({'BTC': bars()}, config(), '2024-04-01', '2024-05-01', wrong)
    with pytest.raises(ValueError, match='Duplicate'):
        forecast_expected_returns({'BTC': bars()}, config(), '2024-04-01', '2024-05-01', pl.concat([table, table]))
