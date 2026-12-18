"""Causal daily forecasts and fixed-budget, single-position spot simulations."""

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .classifier import build_classifier_features, DEFAULT_FEATURE_COLUMNS


def feature_matrix(frame, family):
    base = build_classifier_features(frame).select(DEFAULT_FEATURE_COLUMNS)
    c, volume = pl.col('close'), pl.col('volume')
    returns = c.pct_change()
    families = {
        'momentum': [(c / c.shift(n) - 1).alias(f'momentum_{n}') for n in (2, 3, 7, 14, 28, 56, 84)],
        'reversion': [((c - c.rolling_mean(n)) / c.rolling_std(n)).alias(f'price_z_{n}') for n in (10, 20, 60)],
        'volatility': [returns.rolling_std(n).alias(f'volatility_{n}') for n in (5, 10, 60)],
        'volume': [(volume / volume.rolling_mean(n) - 1).alias(f'volume_ratio_{n}') for n in (5, 14, 60)],
        'calendar': [((pl.col('date').dt.weekday() - 1) * 2 * np.pi / 7).sin().alias('weekday_sin'),
                     ((pl.col('date').dt.weekday() - 1) * 2 * np.pi / 7).cos().alias('weekday_cos'),
                     (pl.col('date').dt.month() * 2 * np.pi / 12).sin().alias('month_sin'),
                     (pl.col('date').dt.month() * 2 * np.pi / 12).cos().alias('month_cos')],
    }
    families['reversion'] += [((c - pl.col('low')) / (pl.col('high') - pl.col('low'))).alias('close_location')]
    families['volatility'] += [(returns.rolling_std(5) / returns.rolling_std(20)).alias('volatility_ratio')]
    families['volume'] += [(((c - pl.col('open')) / (pl.col('high') - pl.col('low')))
                            * volume / volume.rolling_mean(20)).alias('volume_pressure')]
    extra = []
    if family != 'base':
        extra = [x for group in families.values() for x in group] if family == 'all' else families[family]
    return np.column_stack([base.to_numpy(), frame.select(extra).to_numpy()]) if extra else base.to_numpy()


def prepare(frame, horizon, fee, slippage, weekly_target, feature_family='base'):
    dates = frame['date'].to_numpy().astype('datetime64[D]')
    values = frame.select('open', 'high', 'low', 'close', 'volume').to_numpy()
    if (len(dates) < 365 or len(np.unique(dates)) != len(dates)
            or not np.all(np.diff(dates) == np.timedelta64(1, 'D'))
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError('Require dense, real daily bars with positive finite OHLCV')
    if horizon < 1 or not 0 <= fee < 1 or not 0 <= slippage < 1:
        raise ValueError('Invalid horizon or costs')
    features = feature_matrix(frame, feature_family)
    opens = frame['open'].to_numpy()
    labels = np.full(len(frame), np.nan)
    maturity = np.full(len(frame), np.datetime64('NaT', 'D'), dtype='datetime64[D]')
    n = len(frame) - horizon - 1
    net = (opens[horizon + 1:] / opens[1:n + 1]
           * (1 - fee) * (1 - slippage) / ((1 + fee) * (1 + slippage)) - 1)
    labels[:n] = net >= (1 + weekly_target)**(horizon / 7) - 1
    maturity[:n] = dates[horizon + 1:]
    return features, labels, maturity


def year_masks(dates, maturity, valid, year, train_years=3, calibration_days=180):
    boundary = np.datetime64(f'{year}-01-01')
    cal = boundary - np.timedelta64(calibration_days, 'D')
    first = cal - np.timedelta64(365 * train_years, 'D')
    train = valid & (dates >= first) & (dates < cal) & (maturity < cal)
    calibration = valid & (dates >= cal) & (dates < boundary) & (maturity < boundary)
    test = valid & (dates >= boundary) & (dates < np.datetime64(f'{year + 1}-01-01'))
    return train, calibration, test


class RegimePrior:
    """Smoothed empirical target rates for trend/momentum/volatility states."""

    def fit(self, x, y):
        self.volatility_bins = np.quantile(x[:, 3], [1 / 3, 2 / 3])
        self.prior = float(np.mean(y))
        keys = self.keys(x)
        self.rates = {int(k): (y[keys == k].sum() + 20 * self.prior) / ((keys == k).sum() + 20)
                      for k in np.unique(keys)}
        return self

    def keys(self, x):
        return ((x[:, 5] > 1).astype(int) * 6 + (x[:, 1] > 0).astype(int) * 3
                + np.digitize(x[:, 3], self.volatility_bins))

    def predict_proba(self, x):
        p = np.array([self.rates.get(int(k), self.prior) for k in self.keys(x)])
        return np.column_stack([1 - p, p])


def make_model(name, seed):
    if name.startswith('logistic_'):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=float(name.split('_')[1]), max_iter=300, random_state=seed))
    if name.startswith('ridge_return_'):
        return make_pipeline(StandardScaler(), Ridge(alpha=float(name.split('_')[2])))
    if name.startswith('knn_'):
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(name.split('_')[1])))
    if name.startswith('svm_'):
        return make_pipeline(StandardScaler(), LinearSVC(
            C=float(name.split('_')[1]), max_iter=3000, dual=False, random_state=seed))
    if name == 'gaussian_nb':
        return GaussianNB()
    if name == 'regime_prior':
        return RegimePrior()
    kind, depth, leaf = name.split('_')
    if kind == 'trees':
        return HistGradientBoostingClassifier(max_iter=100, max_depth=int(depth),
                                              min_samples_leaf=int(leaf), random_state=seed)
    model = ExtraTreesClassifier if kind == 'extra' else RandomForestClassifier
    return model(n_estimators=96, max_depth=int(depth), min_samples_leaf=int(leaf),
                 random_state=seed, n_jobs=1)


def raw_scores(model, x):
    if hasattr(model, 'predict_proba'):
        p = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)
    if hasattr(model, 'decision_function'):
        return model.decision_function(x).reshape(-1, 1)
    return model.predict(x).reshape(-1, 1)


def forecast(frame, horizon, model_name, years, fee, slippage, weekly_target, seed=20261028,
             feature_family='base'):
    x, y, maturity = prepare(frame, horizon, fee, slippage, weekly_target, feature_family)
    dates = frame['date'].to_numpy().astype('datetime64[D]')
    finite_x = np.isfinite(x).all(axis=1)
    labeled = finite_x & np.isfinite(y)
    probabilities = np.full(len(frame), np.nan)
    fits = []
    for year in years:
        train, calibration, _ = year_masks(dates, maturity, labeled, year)
        _, _, test = year_masks(dates, maturity, finite_x, year)
        if train.sum() < 365 or calibration.sum() < 60 or not test.any():
            raise ValueError(f'Insufficient history for {year}')
        if len(np.unique(y[train])) < 2 or len(np.unique(y[calibration])) < 2:
            raise ValueError(f'Both target classes required before {year}')
        model = make_model(model_name, seed)
        target = y
        if model_name.startswith('ridge_return_'):
            opens = frame['open'].to_numpy()
            target = np.full(len(frame), np.nan)
            n = len(frame) - horizon - 1
            target[:n] = (opens[horizon + 1:] / opens[1:n + 1]
                          * (1 - fee) * (1 - slippage) / ((1 + fee) * (1 + slippage)) - 1)
        model.fit(x[train], target[train])
        calibrator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=seed))
        calibrator.fit(raw_scores(model, x[calibration]), y[calibration])
        probabilities[test] = calibrator.predict_proba(raw_scores(model, x[test]))[:, 1]
        fits.append(dict(year=year, train_rows=int(train.sum()), calibration_rows=int(calibration.sum()),
                         maximum_training_label_date=str(maturity[train].max()),
                         maximum_calibration_label_date=str(maturity[calibration].max()),
                         test_first_date=str(dates[test].min()), test_last_date=str(dates[test].max())))
    return probabilities, y, fits


def simulate(frame, probabilities, horizon, threshold, start, stop, capital=1500.,
             minimum_trade=1000., fee=.006, slippage=.0002, weekly_target=.02):
    """Prior close's forecast executes at next open; scheduled exits use later opens."""
    dates = frame['date'].to_numpy().astype('datetime64[D]')
    opens, closes = frame['open'].to_numpy(), frame['close'].to_numpy()
    indexes = np.flatnonzero((dates >= np.datetime64(start)) & (dates < np.datetime64(stop)))
    if not len(indexes) or len(probabilities) != len(frame) or capital < minimum_trade:
        raise ValueError('Invalid simulation window, predictions, or trade budget')
    cash, quantity, exit_index = capital, 0., -1
    entry = None
    trades, marks, daily = [], [capital], []
    for i in indexes:
        if quantity and i == exit_index:
            proceeds = quantity * opens[i] * (1 - slippage) * (1 - fee)
            cash += proceeds
            trades.append(dict(entry_date=str(dates[entry['index']]), exit_date=str(dates[i]),
                               budget_usd=entry['budget'], net_pnl_usd=proceeds - entry['budget'],
                               net_return=proceeds / entry['budget'] - 1,
                               forecast_probability=entry['probability']))
            quantity = 0.
        if (not quantity and i > 0 and np.isfinite(probabilities[i - 1])
                and probabilities[i - 1] >= threshold and i + horizon <= indexes[-1]
                and cash >= minimum_trade):
            budget = min(capital, cash)
            quantity = budget / (opens[i] * (1 + slippage) * (1 + fee))
            cash -= budget
            exit_index = i + horizon
            entry = dict(index=i, budget=budget, probability=float(probabilities[i - 1]))
        marks.append(cash + quantity * opens[i])
        equity = cash + quantity * closes[i]
        marks.append(equity)
        daily.append(dict(date=str(dates[i]), equity_usd=float(equity), position_open=bool(quantity)))
    if quantity:
        raise AssertionError('Simulation must end flat')
    equity = np.array([capital, *[d['equity_usd'] for d in daily]])
    weekdays = (dates[indexes].astype(np.int64) + 3) // 7
    weeks = []
    for week in np.unique(weekdays):
        rows = np.flatnonzero(weekdays == week)
        if len(rows) != 7:
            continue
        pnl = equity[rows[-1] + 1] - equity[rows[0]]
        weeks.append(dict(week_start=str(np.datetime64(int(week * 7 - 3), 'D')),
                          net_pnl_usd=float(pnl), return_on_allocation=float(pnl / capital),
                          meets_target=bool(pnl >= capital * weekly_target)))
    returns = np.array([w['return_on_allocation'] for w in weeks])
    marked = np.asarray(marks)
    dd = float((1 - marked / np.maximum.accumulate(marked)).max())
    hit = [t['net_return'] >= (1 + weekly_target)**(horizon / 7) - 1 for t in trades]
    report = dict(capital_usd=capital, target_weekly_pnl_usd=capital * weekly_target,
                  total_net_pnl_usd=float(equity[-1] - capital), completed_trades=len(trades),
                  full_calendar_weeks=len(weeks), mean_weekly_return=float(returns.mean()) if len(returns) else 0.,
                  median_weekly_return=float(np.median(returns)) if len(returns) else 0.,
                  target_week_fraction=float(np.mean(returns >= weekly_target)) if len(returns) else 0.,
                  losing_week_fraction=float(np.mean(returns < 0)) if len(returns) else 0.,
                  max_marked_drawdown=dd, target_event_hit_rate=float(np.mean(hit)) if hit else None,
                  mean_trade_probability=float(np.mean([t['forecast_probability'] for t in trades])) if trades else None,
                  abstention_fraction=float(np.mean([not d['position_open'] for d in daily])))
    return report, weeks, trades, daily


def weekly_score(report, target=.02, minimum_trades=30):
    if report['completed_trades'] < minimum_trades or report['full_calendar_weeks'] < 52:
        return -1e6 - max(0, minimum_trades - report['completed_trades'])
    # All full weeks, including weeks spent in cash, contribute to the target gap.
    return (min(report['mean_weekly_return'], target) + .02 * report['target_week_fraction']
            - .25 * report['max_marked_drawdown'] - .02 * report['losing_week_fraction'])
