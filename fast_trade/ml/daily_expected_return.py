"""Monthly return regression using local daily bars and strictly matured labels.

Decisions occur after close on d; entry is open[d+1], exit open[d+1+h].
Forecast windows are [start, stop). Fees and slippage apply multiplicatively
on both sides. Features use closes only, including same-date peer closes.
"""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FEATURES = ['momentum_1', 'momentum_7', 'momentum_28', 'volatility_14',
            'relative_momentum_7', 'relative_momentum_28', 'btc_momentum_7',
            'btc_momentum_28', 'btc_available']
SCHEMA = {'date': pl.Date, 'asset': pl.String, 'predicted_net_return': pl.Float64,
          'fit_date': pl.Date, 'training_rows': pl.Int64, 'status': pl.String}


def _day(value):
    if isinstance(value, datetime):
        if value.time() != datetime.min.time() or value.tzinfo is not None:
            raise ValueError('Dates must be timezone-free midnight daily dates')
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError('Dates must be ISO dates, Date, or midnight Datetime')


def _validate(frame):
    required = ['date', 'open', 'high', 'low', 'close', 'volume']
    if not isinstance(frame, pl.DataFrame) or not set(required) <= set(frame.columns) or not frame.height:
        raise ValueError('Require nonempty daily date/open/high/low/close/volume frames')
    dates = [_day(d) for d in frame['date'].to_list()]
    if any(b - a != timedelta(days=1) for a, b in zip(dates, dates[1:])):
        raise ValueError('Require sorted unique dense daily dates')
    try:
        values = frame.select(required[1:]).to_numpy().astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError('Require numeric OHLCV') from exc
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Require finite positive OHLCV')
    o, h, lo, c, _ = values.T
    if np.any((lo > np.minimum(o, c)) | (h < np.maximum(o, c)) | (lo > h)):
        raise ValueError('Invalid OHLC relationships')
    return pl.DataFrame({'date': dates, 'open': o, 'close': c})


def _prepare(frames, horizon, fee, slippage, btc_asset=None):
    """Build causal features and forward labels separately; never fit transforms here."""
    parts = []
    for asset, original in sorted(frames.items()):
        frame = _validate(original)
        c = pl.col('close')
        frame = frame.with_columns(
            *[(c / c.shift(n) - 1).alias(f'momentum_{n}') for n in (1, 7, 28)],
            c.pct_change().rolling_std(14).alias('volatility_14'),
            (pl.col('open').shift(-(horizon + 1)) / pl.col('open').shift(-1)
             * (1 - fee) * (1 - slippage) / ((1 + fee) * (1 + slippage)) - 1).alias('target'),
            pl.col('date').shift(-(horizon + 1)).alias('maturity'),
            pl.lit(asset).alias('asset'))
        parts.append(frame)
    data = pl.concat(parts)
    peers = data.group_by('date').agg(
        *[pl.col(f'momentum_{n}').mean().alias(f'peer_{n}') for n in (7, 28)])
    data = data.join(peers, on='date', how='left').with_columns(
        *[(pl.col(f'momentum_{n}') - pl.col(f'peer_{n}')).alias(f'relative_momentum_{n}') for n in (7, 28)])
    if btc_asset is None:
        btc_asset = next((a for a in ('BTCUSDT', 'BTCUSD', 'BTC', 'BTC/USDT', 'BTC/USD', 'BTC-USD', 'BTC-USDT')
                          if a in frames), None)
    if btc_asset is not None:
        if btc_asset not in frames:
            raise ValueError('btc_asset must name an input asset')
        btc = data.filter(pl.col('asset') == btc_asset).select(
            'date', *[pl.col(f'momentum_{n}').alias(f'btc_momentum_{n}') for n in (7, 28)])
        data = data.join(btc, on='date', how='left').with_columns(
            pl.all_horizontal(pl.col('btc_momentum_7').is_finite(), pl.col('btc_momentum_28').is_finite())
            .fill_null(False).cast(pl.Float64).alias('btc_available'))
    else:
        data = data.with_columns(*[pl.lit(0.).alias(n) for n in
                                   ('btc_momentum_7', 'btc_momentum_28', 'btc_available')])
    return data.sort(['date', 'asset'])


def _model(name, seed):
    if name == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=10.))
    if name == 'huber':
        return make_pipeline(StandardScaler(), HuberRegressor(alpha=0.01, max_iter=300, tol=1e-5))
    if name == 'extra_trees':
        return ExtraTreesRegressor(n_estimators=64, max_depth=6, min_samples_leaf=10,
                                   n_jobs=1, random_state=seed)
    if name == 'boosted':
        return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, max_depth=4,
                                             min_samples_leaf=10, l2_regularization=1.,
                                             early_stopping=False, random_state=seed)
    raise ValueError('model must be ridge, huber, extra_trees, or boosted')


def _check_deadline(config):
    if config.get('deadline_utc') is not None:
        deadline = datetime.fromisoformat(config['deadline_utc'].replace('Z', '+00:00'))
        if datetime.now(timezone.utc) >= deadline:
            raise TimeoutError('Campaign deadline expired before next monthly fit')


def forecast_expected_returns(frames: dict[str, pl.DataFrame], config: dict,
                              start: str, stop: str, external_features: pl.DataFrame | None = None
                              ) -> tuple[pl.DataFrame, list[dict]]:
    """Return daily net-return estimates and one audit per month/model group.

    Config requires ``model``; defaults: horizon_days=3, training_days=730,
    pooled=True, fee_rate=.009, slippage_rate=.0002, random_seed=0,
    min_training_rows=30. Optional btc_asset overrides common BTC symbol detection.
    Each month fits at its first day even when start is midmonth. Training
    decision dates lie in [fit_date-training_days, fit_date), and exit dates
    must be strictly before fit_date. Invalid feature rows are retained with
    null predictions. Invalid input bars/config raise ValueError. Only supplied
    asset/date rows are forecast; no calendar rows or missing prices are filled.

    Optional external_features must have date/asset, source_day, available_at and
    feature_valid. Its declared availability must precede the decision bar end.
    All variants share its feature_valid mask, including a price-only model with
    config external_columns=[]; this supports matched-population ablations.
    """
    first, last = _day(start), _day(stop)
    _check_deadline(config)
    if first >= last:
        raise ValueError('start must precede stop')
    if not frames or any(not isinstance(a, str) or not a for a in frames):
        raise ValueError('Require nonempty frames keyed by asset name')
    name = config.get('model')
    horizon, days = config.get('horizon_days', 3), config.get('training_days', 730)
    minimum, seed = config.get('min_training_rows', 30), config.get('random_seed', 0)
    pooled = config.get('pooled', True)
    for key, value in [('horizon_days', horizon), ('training_days', days), ('min_training_rows', minimum)]:
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(pooled) is not bool or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('pooled must be boolean and random_seed an unsigned 32-bit integer')
    minimum_dates = config.get('min_training_dates', 1)
    if type(minimum_dates) is not int or minimum_dates < 1:
        raise ValueError('min_training_dates must be a positive integer')
    fee, slip = config.get('fee_rate', .009), config.get('slippage_rate', .0002)
    if any(not isinstance(v, (int, float)) or not np.isfinite(v) or not 0 <= v < 1 for v in (fee, slip)):
        raise ValueError('fee_rate and slippage_rate must be finite in [0, 1)')
    _model(name, seed)  # Validate even when there are no requested decision rows.
    data = _prepare(frames, horizon, fee, slip, config.get('btc_asset'))
    columns = list(FEATURES)
    external_columns = config.get('external_columns', [])
    if (not isinstance(external_columns, list) or len(set(external_columns)) != len(external_columns)
            or any(not isinstance(c, str) or c in data.columns for c in external_columns)):
        raise ValueError('external_columns must be unique new feature names')
    if external_features is not None:
        required = {'date', 'asset', 'source_day', 'available_at', 'feature_valid', *external_columns}
        if not required <= set(external_features.columns):
            raise ValueError('External features require source and availability metadata')
        for key in ('date', 'source_day', 'available_at'):
            if external_features.schema[key] != pl.Date or external_features[key].null_count():
                raise ValueError('External dates must be nonnull Date labels')
        if external_features.select('date', 'asset').unique().height != len(external_features):
            raise ValueError('Duplicate external decision date and asset')
        if external_features.schema['feature_valid'] != pl.Boolean:
            raise ValueError('External feature_valid must be boolean')
        if external_features.filter(
                (pl.col('source_day') >= pl.col('date'))
                | (pl.col('available_at') > pl.col('date') + pl.duration(days=1))
                | (pl.col('available_at') < pl.col('source_day') + pl.duration(days=2))).height:
            raise ValueError('External source/availability exceeds the declared conservative timing contract')
        selected = external_features.select('date', 'asset', 'feature_valid', *external_columns)
        data = data.join(selected, on=['date', 'asset'], how='left').sort(['date', 'asset'])
        external_valid = data['feature_valid'].fill_null(False).to_numpy()
        columns.extend(external_columns)
    else:
        if external_columns:
            raise ValueError('external_columns require an external feature table')
        external_valid = np.ones(len(data), bool)
    x = data.select(columns).to_numpy()
    y = data['target'].to_numpy()
    dates = data['date'].to_numpy()
    maturity = data['maturity'].to_numpy()
    assets = data['asset'].to_numpy()
    valid = np.isfinite(x).all(axis=1) & external_valid
    requested = (dates >= np.datetime64(first)) & (dates < np.datetime64(last))
    months = np.unique(dates[requested].astype('datetime64[M]'))
    predictions, audits = [], []
    for month in months:
        fit = month.astype('datetime64[D]')
        lower = fit - np.timedelta64(days, 'D')
        test_month = requested & (dates.astype('datetime64[M]') == month)
        for group in ([None] if pooled else sorted(frames)):
            _check_deadline(config)
            members = np.ones(len(data), dtype=bool) if group is None else assets == group
            test = test_month & members
            if not test.any():
                continue
            train = members & valid & np.isfinite(y) & (dates >= lower) & (dates < fit) & (maturity < fit)
            count = int(train.sum())
            unique_dates = len(np.unique(dates[train]))
            status = 'ok' if count >= max(2, minimum) and unique_dates >= minimum_dates else 'insufficient_training'
            model = None
            error = None
            values = {}
            if status == 'ok':
                try:
                    with threadpool_limits(limits=1):
                        model = _model(name, seed).fit(x[train], y[train])
                        indexes = np.flatnonzero(test & valid)
                        if len(indexes):
                            values = dict(zip(indexes, model.predict(x[indexes])))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    status, error = 'fit_failed', str(exc)
            audits.append(dict(
                fit_date=str(fit), asset=group, model=name, pooled=pooled, training_start=str(lower),
                training_stop_exclusive=str(fit), maturity_cutoff_exclusive=str(fit),
                first_training_date=str(dates[train].min()) if count else None,
                last_training_date=str(dates[train].max()) if count else None,
                maximum_target_maturity=str(maturity[train].max()) if count else None,
                training_rows=count, unique_training_dates=unique_dates, minimum_training_dates=minimum_dates,
                feature_names=columns, matched_external_eligibility=external_features is not None,
                status=status, error=error,
                training_rows_by_asset={a: int((train & (assets == a)).sum()) for a in sorted(frames)},
                forecast_start=str(dates[test].min()), forecast_stop_inclusive=str(dates[test].max())))
            for i in np.flatnonzero(test):
                row_status = status if valid[i] else 'invalid_features'
                prediction = values.get(i)
                if prediction is not None and not np.isfinite(prediction):
                    prediction, row_status = None, 'nonfinite_prediction'
                predictions.append(dict(date=dates[i].astype(object), asset=assets[i],
                                        predicted_net_return=float(prediction) if prediction is not None else None,
                                        fit_date=fit.astype(object), training_rows=count, status=row_status))
    return pl.DataFrame(predictions, schema=SCHEMA).sort(['date', 'asset']), audits
