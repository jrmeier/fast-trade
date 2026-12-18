#!/usr/bin/env python
"""Frozen chronological strategy routing on previously seen daily spot history.

This is a retrospective development experiment, not an independent holdout.
The CLI refuses to overwrite an experiment; each decision and its inputs are saved.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import resource
import time
import warnings

import numpy as np
import polars as pl
from scipy.stats import spearmanr
import yaml

from fast_trade.paths import archive_root
from fast_trade.ml.hmm_filter import FEATURE_COLUMNS, make_causal_features, fit_filter, filter_probabilities
from fast_trade.ml.regime_experts import (
    build_experts, episode_metrics, episode_equity_points, episode_all_equity_points,
)
from fast_trade.ml.regime_router import fit_predict, choose_expert, temporal_train_mask


DAY = np.timedelta64(1, 'D')
METHODS = ('mean', 'recent', 'trend_vol', 'hmm3', 'hmm4', 'ridge_raw', 'analog_raw', 'trees_raw',
           'ridge_hybrid3', 'analog_hybrid3', 'trees_hybrid3', 'trees_hybrid4', 'hmm3_forward', 'trees_forward3')
PRIMARY = 'trees_hybrid3'
CACHE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (Path, dt.date, dt.datetime)):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), indent=2, allow_nan=False))


def quarter_jobs(symbol, features, spec, out):
    """Each test row is filtered by a model fitted strictly before its quarter."""
    first, last = features['date'][0], features['date'][-1] + dt.timedelta(days=1)
    cursor = dt.datetime(first.year, (first.month - 1) // 3 * 3 + 1, 1)
    while cursor < last:
        month = cursor.month + 3
        end = dt.datetime(cursor.year + (month > 12), (month - 1) % 12 + 1, 1)
        lower = cursor - dt.timedelta(days=spec['hmm']['train_days'])
        train = features.filter((pl.col('date') >= lower) & (pl.col('date') < cursor))
        train = train.filter(pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in FEATURE_COLUMNS]))
        if len(train) >= spec['hmm']['minimum_rows']:
            test = features.filter((pl.col('date') >= cursor) & (pl.col('date') < min(end, last)))
            if len(test):
                for states in spec['hmm']['states']:
                    yield symbol, states, train, test, spec, out
        cursor = end


def occupancy_matrix(transition, horizon):
    """Mean next-1..H state probabilities, conditional on a present-state vector."""
    total, power = np.zeros_like(transition), np.eye(len(transition))
    for _ in range(horizon):
        power = power @ transition
        total += power
    return total / horizon


def fit_hmm_job(job):
    symbol, states, train, test, spec, out = job
    record = {'symbol': symbol, 'states': states, 'train_first': str(train['date'][0]),
              'train_last': str(train['date'][-1]), 'test_first': str(test['date'][0]),
              'test_last': str(test['date'][-1]), 'train_rows': len(train), 'test_rows': len(test)}
    config = spec['hmm']
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = fit_filter(train, n_states=states, seeds=config['seeds'],
                               n_iter=config['iterations'], tol=config['tolerance'])
            probabilities = filter_probabilities(model, test, continuation=True)
        transition = model.hmm.transmat_[np.ix_(model.state_order, model.state_order)]
        target = Path(out) / 'models' / f'{symbol}_{states}_{test["date"][0].date()}.pickle'
        with target.open('wb') as output:
            pickle.dump(model, output, protocol=5)
        record.update(status='fitted', selected_seed=model.seed, converged=model.converged,
                      iterations=model.iterations, train_log_likelihood=model.train_log_likelihood,
                      state_raw_means=model.raw_state_means, transition=transition,
                      seed_diagnostics=model.diagnostics.to_dicts(), warnings=[str(w.message) for w in caught],
                      model_path=str(target), model_sha256=sha(target))
    except RuntimeError as error:
        probabilities = np.full((len(test), states), 1 / states)
        transition = np.eye(states)
        record.update(status='uniform_fallback', error=str(error))
    frame = test.select('date').with_columns(
        *[pl.Series(f'hmm{states}_p{i}', probabilities[:, i]) for i in range(states)],
        pl.lit(float(record['status'] == 'fitted')).alias(f'hmm{states}_available'))
    for horizon in spec['horizons']:
        projected = probabilities @ occupancy_matrix(transition, horizon)
        frame = frame.with_columns(*[pl.Series(f'hmm{states}_forward{horizon}_{i}', projected[:, i])
                                     for i in range(states)])
    return symbol, states, frame, record


def window_starts(dates, horizon, offset, lower, upper):
    """A seeded offset, then adjacent full H-day episodes; never pad a short tail."""
    first = np.datetime64(lower, 'D') + int(offset) * DAY
    final = np.datetime64(upper, 'D')
    if first + horizon * DAY > final:
        return np.array([], dtype=np.int64)
    calendar = np.arange(first, final - (horizon - 1) * DAY, horizon * DAY)
    indexes = np.searchsorted(dates, calendar.astype('datetime64[us]'))
    if (indexes >= len(dates)).any() or not np.array_equal(dates[indexes], calendar):
        raise ValueError('Planned windows require exact retained daily dates')
    return indexes.astype(np.int64)


def initialize_worker(out):
    global CACHE
    CACHE = {'out': Path(out), 'assets': {}, 'labels': {}}


def cached_asset(symbol):
    if symbol not in CACHE['assets']:
        with (CACHE['out'] / 'cache' / f'{symbol}_bank.pickle').open('rb') as source:
            CACHE['assets'][symbol] = pickle.load(source)
    return CACHE['assets'][symbol]


def cached_labels(symbol, horizon, scenario='base'):
    key = symbol, horizon, scenario
    if key not in CACHE['labels']:
        CACHE['labels'][key] = np.load(CACHE['out'] / 'cache' / f'{symbol}_{horizon}_{scenario}.npy')
    return CACHE['labels'][key]


def label_job(job):
    symbol, horizon, scenario, costs = job
    bank = cached_asset(symbol)['bank']
    starts = np.arange(321, len(bank.frame) - horizon + 1, dtype=np.int64)
    metrics = episode_metrics(bank, starts, horizon, **costs)
    table = np.full((len(bank.frame), len(bank.names), 4), np.nan)
    table[starts] = metrics
    np.save(CACHE['out'] / 'cache' / f'{symbol}_{horizon}_{scenario}.npy', table)
    return {'symbol': symbol, 'horizon': horizon, 'scenario': scenario, 'origins': len(starts),
            'expert_episode_simulations': len(starts) * len(bank.names)}


def feature_matrix(bundle, name, horizon):
    context = bundle['context']
    raw = context.select(bundle['raw_columns']).to_numpy()
    if name == 'raw':
        return raw
    states = 4 if '4' in name else 3
    cols = [f'hmm{states}_forward{horizon}_{i}' if 'forward' in name else f'hmm{states}_p{i}'
            for i in range(states)]
    probabilities = context.select(cols).to_numpy()
    if name.startswith('hybrid') or name == 'forward_hybrid3':
        return np.c_[raw, probabilities, context[f'hmm{states}_available'].to_numpy()]
    return probabilities


def quadrant_prediction(train_x, train_y, query_x, trend_column, vol_column):
    columns = [trend_column, vol_column]
    medians = np.median(train_x[:, columns], axis=0)
    member = np.all((train_x[:, columns] > medians) == (query_x[:, columns] > medians), axis=1)
    return ((train_y[member].sum(axis=0) + 20 * train_y.mean(axis=0)) / (member.sum() + 20))[None]


def forecast_job(job):
    symbol, horizon, start, spec = job
    bundle, labels = cached_asset(symbol), cached_labels(symbol, horizon)
    bank = bundle['bank']
    candidates = np.arange(len(bank.frame), dtype=np.int64)
    eligible = temporal_train_mask(candidates, horizon, start, spec['routing']['lookback_days'])
    # Day 0 is Thursday in NumPy's epoch, so modulo 7 == 4 identifies Mondays.
    weekdays = bank.dates.astype('datetime64[D]').astype(np.int64) % 7 == 4
    eligible &= weekdays & bundle['eligible_origins'] & np.isfinite(labels[:, :, 0]).all(axis=1)
    selected = candidates[eligible]
    record = {'symbol': symbol, 'horizon': horizon, 'start': int(start),
              'date': str((bank.dates[0] + start * DAY).astype('datetime64[D]')), 'train_rows': len(selected),
              'train_start': None, 'last_training_label_close': None, 'status': 'fitted'}
    prediction = np.zeros((len(METHODS), len(bank.names)))
    if start == len(bank.frame):
        query_valid = np.isfinite(bundle['context'].select(bundle['raw_columns']).to_numpy()[start - 1]).all()
    else:
        query_valid = bundle['eligible_origins'][start]
    if len(selected) < spec['routing']['minimum_examples'] or not query_valid:
        record['status'] = 'cash_insufficient_features_or_history'
        return record, prediction
    record.update(train_start=str(bank.dates[selected[0]].astype('datetime64[D]')),
                  last_training_label_close=str(bank.dates[selected[-1] + horizon - 1].astype('datetime64[D]')))
    train_y = labels[selected, :, 0] - .5 * labels[selected, :, 1]
    matrices = {kind: feature_matrix(bundle, kind, horizon)
                for kind in ('raw', 'state3', 'state4', 'hybrid3', 'hybrid4', 'forward3', 'forward_hybrid3')}
    # Features are known at the prior CLOSE, including the historical HMM vintage.
    tx, qx = matrices['raw'][selected - 1], matrices['raw'][start - 1:start]
    for j, name in enumerate(METHODS):
        if name == 'recent':
            recent = selected + horizon >= start - 90
            prediction[j] = train_y[recent].mean(axis=0) if recent.any() else train_y.mean(axis=0)
        elif name == 'trend_vol':
            prediction[j] = quadrant_prediction(tx, train_y, qx, bundle['raw_columns'].index('momentum_20'),
                                                bundle['raw_columns'].index('realized_vol_20'))[0]
        else:
            if name == 'mean':
                algorithm, kind = 'mean', 'raw'
            elif name.startswith('hmm'):
                algorithm, kind = 'hmm', ('forward3' if name.endswith('forward') else 'state' + name[-1])
            else:
                algorithm, kind = name.split('_', 1)
                if kind == 'forward3':
                    kind = 'forward_hybrid3'
            matrix = matrices[kind]
            state_columns = np.arange(matrix.shape[1]) if algorithm == 'hmm' else None
            prediction[j] = fit_predict(algorithm, matrix[selected - 1], train_y, matrix[start - 1:start],
                                        state_columns=state_columns, seed=spec['seed'])[0]
    return record, prediction


def path_stats(points):
    flat = points.reshape(-1)
    peak = np.maximum.accumulate(np.r_[1., flat])[1:]
    return float(flat[-1]), float(np.max(1 - flat / peak))


def evaluate_schedule(job):
    symbol, horizon, offset_id, offset, decisions, spec = job
    bundle = cached_asset(symbol)
    bank = bundle['bank']
    starts = window_starts(bank.dates, horizon, offset, spec['evaluation_start'], spec['stop_exclusive'])
    policies = (*METHODS, 'cash', 'buy_hold', 'equal_mix', 'oracle_utility')
    summaries, episodes, nav_rows = [], [], []
    for scenario, costs in spec['cost_scenarios'].items():
        metrics = cached_labels(symbol, horizon, scenario)
        all_paths = [episode_all_equity_points(bank, int(start), horizon, **costs) for start in starts]
        # Oracle is chosen using BASE realized utility, and is explicitly nontradable.
        base = cached_labels(symbol, horizon)
        oracle_ids = np.argmax(base[starts, :, 0] - .5 * base[starts, :, 1], axis=1)
        for policy in policies:
            capital, peak, drawdown, trade_sum, exposure_sum = 1., 1., 0., 0., 0.
            for number, start in enumerate(starts):
                if policy == 'equal_mix':
                    points = all_paths[number].mean(axis=0)
                    trades = float(metrics[start, :, 2].sum())
                    exposure = float(metrics[start, :, 3].mean())
                    expert_id = -1
                else:
                    if policy == 'cash':
                        expert_id = 0
                    elif policy == 'buy_hold':
                        expert_id = 1
                    elif policy == 'oracle_utility':
                        expert_id = int(oracle_ids[number])
                    else:
                        expert_id = int(decisions[int(start)][METHODS.index(policy)])
                    points = all_paths[number][expert_id]
                    trades, exposure = metrics[start, expert_id, 2:]
                points = np.asarray(points).reshape(horizon, 4)
                end_equity, episode_dd = path_stats(points)
                if expert_id >= 0 and not np.allclose(
                        [np.log(end_equity), episode_dd], metrics[start, expert_id, :2], atol=1e-11, rtol=1e-10):
                    raise AssertionError('Native episode metrics disagree with event-ledger replay')
                realized_utility = np.log(end_equity) - .5 * episode_dd
                scaled = capital * points.reshape(-1)
                running_peak = np.maximum.accumulate(np.r_[peak, scaled])[1:]
                drawdown = max(drawdown, float(np.max(1 - scaled / running_peak)))
                peak, previous_capital = float(running_peak[-1]), capital
                capital *= end_equity
                trade_sum += trades
                exposure_sum += exposure
                episodes.append({'symbol': symbol, 'horizon': horizon, 'offset_id': offset_id,
                                 'offset_days': offset, 'scenario': scenario, 'policy': policy,
                                 'start_index': int(start), 'start_date': str(bank.dates[start].astype('datetime64[D]')),
                                 'expert_id': expert_id,
                                 'expert': bank.names[expert_id] if expert_id >= 0 else 'equal_mix',
                                 'net_return_pct': (end_equity - 1) * 100, 'max_drawdown_pct': episode_dd * 100,
                                 'utility': realized_utility, 'trades': trades, 'exposure_pct': exposure * 100,
                                 'ending_equity': capital})
                if offset_id == 0 and scenario == 'base':
                    nav_rows.extend({'symbol': symbol, 'horizon': horizon, 'policy': policy,
                                     'date': bank.frame['date'][int(start) + k],
                                     'equity': float(previous_capital * points[k, -1])}
                                    for k in range(horizon))
            summaries.append({'symbol': symbol, 'horizon': horizon, 'offset_id': offset_id,
                              'offset_days': offset, 'scenario': scenario, 'policy': policy,
                              'episodes': len(starts), 'first_date': str(bank.dates[starts[0]].astype('datetime64[D]')),
                              'last_date': str(bank.dates[starts[-1] + horizon - 1].astype('datetime64[D]')),
                              'net_return_pct': (capital - 1) * 100, 'max_drawdown_pct': drawdown * 100,
                              'trades': trade_sum, 'exposure_pct': exposure_sum / len(starts) * 100,
                              'final_equity': capital})
        # Hold once over the same full span; avoids mistaking repeated round-trip costs for alpha.
        total_horizon = int(starts[-1] - starts[0]) + horizon
        points = episode_equity_points(bank, int(starts[0]), total_horizon, 1, **costs)
        capital, drawdown = path_stats(np.asarray(points))
        summaries.append({'symbol': symbol, 'horizon': horizon, 'offset_id': offset_id,
                          'offset_days': offset, 'scenario': scenario, 'policy': 'buy_hold_continuous',
                          'episodes': 1, 'first_date': str(bank.dates[starts[0]].astype('datetime64[D]')),
                          'last_date': str(bank.dates[starts[-1] + horizon - 1].astype('datetime64[D]')),
                          'net_return_pct': (capital - 1) * 100, 'max_drawdown_pct': drawdown * 100,
                          'trades': 1., 'exposure_pct': 100., 'final_equity': capital})
        if offset_id == 0 and scenario == 'base':
            points = np.asarray(points).reshape(total_horizon, 4)
            nav_rows.extend({'symbol': symbol, 'horizon': horizon, 'policy': 'buy_hold_continuous',
                             'date': bank.frame['date'][int(starts[0]) + k], 'equity': float(points[k, -1])}
                            for k in range(total_horizon))
    return summaries, episodes, nav_rows


def block_interval(values, seed, count=10000, block=3):
    """Paired circular time-block interval; conditional on a fixed retrospective design."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or count < 1 or block < 1:
        raise ValueError('Bootstrap requires nonempty finite paired differences and positive draw/block counts')
    rng = np.random.default_rng(seed)
    anchors = rng.integers(0, len(values), size=(count, (len(values) + block - 1) // block))
    indexes = ((anchors[:, :, None] + np.arange(block)) % len(values)).reshape(count, -1)[:, :len(values)]
    means = values[indexes].mean(axis=1)
    return float(values.mean()), *map(float, np.quantile(means, [.025, .975]))


def summarize_diagnostics(out, forecast_records, predictions, bundles, spec):
    episodes = pl.read_parquet(out / 'episode_results.parquet')
    intervals = []
    for symbol in spec['assets']:
        primary = episodes.filter((pl.col('symbol') == symbol) & (pl.col('horizon') == 60)
                                  & (pl.col('offset_id') == 0) & (pl.col('scenario') == 'base'))
        left_frame = primary.filter(pl.col('policy') == PRIMARY).sort('start_index')
        keys = ['start_index', 'start_date']
        if not len(left_frame) or left_frame.select(keys).is_duplicated().any():
            raise ValueError('Primary comparisons require nonempty unique episode keys')
        left = left_frame['utility'].to_numpy()
        for baseline in ('trees_raw', 'mean', 'recent', 'trend_vol', 'cash', 'buy_hold', 'equal_mix'):
            right_frame = primary.filter(pl.col('policy') == baseline).sort('start_index')
            if not left_frame.select(keys).equals(right_frame.select(keys)):
                raise ValueError('Paired comparison episode keys must match exactly')
            right = right_frame['utility'].to_numpy()
            mean, low, high = block_interval(left - right, spec['seed'])
            intervals.append({'symbol': symbol, 'primary': PRIMARY, 'baseline': baseline, 'episodes': len(left),
                              'mean_utility_difference': mean, 'lower_95': low, 'upper_95': high,
                              'block_episodes': 3, 'bootstrap_draws': 10000})
    pl.DataFrame(intervals).write_csv(out / 'paired_intervals.csv')
    rows = []
    for i, record in enumerate(forecast_records):
        symbol, horizon, start = record['symbol'], record['horizon'], record['start']
        labels = np.load(out / 'cache' / f'{symbol}_{horizon}_base.npy', mmap_mode='r')
        truth = labels[start, :, 0] - .5 * labels[start, :, 1]
        actual_best = float(truth.max())
        for j, method in enumerate(METHODS):
            estimate = predictions[i, j]
            expert = int(choose_expert(estimate[None])[0])
            rho = float(spearmanr(estimate, truth).statistic) if np.std(estimate) > 0 and np.std(truth) > 0 else None
            rows.append({**record, 'method': method, 'chosen_expert_id': expert,
                         'chosen_expert': bundles[symbol]['bank'].names[expert],
                         'predicted_utility': float(estimate[expert]), 'realized_utility': float(truth[expert]),
                         'oracle_regret': actual_best - float(truth[expert]),
                         'utility_mae': float(np.mean(np.abs(estimate - truth))), 'rank_correlation': rho})
    pl.DataFrame(rows).write_parquet(out / 'forecast_diagnostics.parquet')
    primary_asset = spec.get('primary_asset', 'BTC')
    primary_pairs = [r for r in intervals if r['symbol'] == primary_asset and r['baseline'] in ('trees_raw', 'mean')]
    if len(primary_pairs) != 2:
        raise ValueError('Both predeclared primary-asset comparisons are required')
    passed = all(r['lower_95'] > 0 for r in primary_pairs)
    return {'primary_criterion_passed': passed, 'primary_asset': primary_asset,
            'primary_paired_comparisons': primary_pairs,
            'interpretation': 'Retrospective development only; not independent validation or calibrated regime accuracy.'}


def run(args):
    started = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'experiment.yml').exists():
        raise ValueError('Refusing to overwrite a frozen experiment; select a new --out directory')
    for child in ('models', 'cache'):
        (out / child).mkdir(exist_ok=True)
    spec = yaml.safe_load(args.config.read_text())
    sources = {'BTC': [args.data / 'BTC-USD_daily.parquet', args.data / 'BTC-USD_confirmation_daily.parquet'],
               'ETH': [args.data / 'asset_transfer/ETH-USD.parquet'],
               'LTC': [args.data / 'asset_transfer/LTC-USD.parquet']}
    if 'source_files' in spec:
        sources = {symbol: [Path(p) for p in paths] for symbol, paths in spec['source_files'].items()}
    if set(sources) != set(spec['assets']) or spec['primary_asset'] not in spec['assets']:
        raise ValueError('Source assets and primary asset must match the declared experiment')
    import sklearn
    import hmmlearn
    spec['versions'] = {'polars': pl.__version__, 'numpy': np.__version__,
                        'sklearn': sklearn.__version__, 'hmmlearn': hmmlearn.__version__}
    pinned = [Path(__file__), args.config, Path('fast_trade/ml/regime_experts.py'),
              Path('fast_trade/ml/regime_router.py'), Path('fast_trade/ml/hmm_filter.py'),
              *[p for paths in sources.values() for p in paths]]
    spec['source_hashes'] = {str(p): sha(p) for p in pinned}
    rng = np.random.default_rng(spec['seed'])
    spec['frozen_offsets'] = {h: rng.choice(h, spec['episode_offsets_per_horizon'], replace=False).tolist()
                              for h in spec['horizons']}
    spec['workers'] = args.workers
    spec['frozen_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out / 'experiment.yml').write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f'Frozen experiment {sha(out / "experiment.yml")} before model fitting or financial outcomes', flush=True)
    banks, features, bundles, audit = {}, {}, {}, []
    for symbol, paths in sources.items():
        frame = pl.concat([pl.read_parquet(p) for p in paths])
        banks[symbol] = build_experts(frame)
        features[symbol] = make_causal_features(frame)
        audit.append({'symbol': symbol, 'rows': len(frame), 'first': str(frame['date'][0]),
                      'last': str(frame['date'][-1]), 'source_files': list(map(str, paths)),
                      'zero_volume': int((frame['volume'] <= 0).sum()), 'experts': len(banks[symbol].names)})
    write_json(out / 'data_audit.json', audit)
    jobs = [job for symbol in banks for job in quarter_jobs(symbol, features[symbol], spec, out)]
    hmm_frames = {(symbol, states): [] for symbol in banks for states in spec['hmm']['states']}
    fits = []
    phase = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(fit_hmm_job, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            symbol, states, frame, diagnostic = future.result()
            hmm_frames[symbol, states].append(frame)
            fits.append(diagnostic)
            if number % 24 == 0 or number == len(jobs):
                print(f'HMM fits {number}/{len(jobs)}', flush=True)
    timings = {'hmm_seconds': time.perf_counter() - phase}
    write_json(out / 'fit_diagnostics.json', sorted(fits, key=lambda r: (r['symbol'], r['states'], r['test_first'])))
    for symbol, bank in banks.items():
        context = bank.context
        raw_columns = [c for c in context.columns if c != 'date']
        first_model_date = None
        for states in spec['hmm']['states']:
            history = pl.concat(hmm_frames[symbol, states]).sort('date')
            first_model_date = max(first_model_date or history['date'][0], history['date'][0])
            context = context.join(history, on='date', how='left', validate='1:1')
        for states in spec['hmm']['states']:
            probability_columns = [c for c in context.columns
                                   if c.startswith(f'hmm{states}_') and not c.endswith('available')]
            context = context.with_columns(*[pl.col(c).fill_null(1 / states) for c in probability_columns],
                                           pl.col(f'hmm{states}_available').fill_null(0.))
        valid_rows = np.isfinite(context.select(raw_columns).to_numpy()).all(axis=1)
        valid_rows &= context['date'].to_numpy() >= np.datetime64(first_model_date)
        eligible_origins = np.r_[False, valid_rows[:-1]]
        eligible_origins[:321] = False
        bundle = {'bank': bank, 'context': context, 'raw_columns': raw_columns, 'eligible_origins': eligible_origins}
        bundles[symbol] = bundle
        context.write_parquet(out / f'{symbol}_causal_context.parquet')
        with (out / 'cache' / f'{symbol}_bank.pickle').open('wb') as target:
            pickle.dump(bundle, target, protocol=5)
    phase = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker, initargs=(out,)) as pool:
        label_jobs = [(symbol, h, scenario, costs) for symbol in banks for h in spec['horizons']
                      for scenario, costs in spec['cost_scenarios'].items()]
        label_counts = list(pool.map(label_job, label_jobs))
    timings['label_seconds'] = time.perf_counter() - phase
    write_json(out / 'simulation_counts.json', label_counts)
    label_count = sum(r['expert_episode_simulations'] for r in label_counts)
    print(f'Completed {label_count:,} expert episode simulations', flush=True)
    jobs, schedules = [], {}
    for symbol, bank in banks.items():
        for horizon, offsets in spec['frozen_offsets'].items():
            union = set()
            for offset_id, offset in enumerate(offsets):
                starts = window_starts(bank.dates, horizon, offset, spec['evaluation_start'], spec['stop_exclusive'])
                schedules[symbol, horizon, offset_id] = (offset, starts)
                union.update(map(int, starts))
            jobs.extend((symbol, horizon, start, spec) for start in sorted(union))
    phase, forecast_records, predictions = time.perf_counter(), [], []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker, initargs=(out,)) as pool:
        futures = [pool.submit(forecast_job, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            record, prediction = future.result()
            forecast_records.append(record)
            predictions.append(prediction)
            if number % 100 == 0 or number == len(jobs):
                print(f'Chronological forecast origins {number}/{len(jobs)}', flush=True)
    timings['routing_seconds'] = time.perf_counter() - phase
    order = sorted(range(len(forecast_records)),
                   key=lambda i: (forecast_records[i]['symbol'], forecast_records[i]['horizon'],
                                  forecast_records[i]['start']))
    forecast_records = [forecast_records[i] for i in order]
    predictions = np.array([predictions[i] for i in order])
    pl.DataFrame(forecast_records).write_parquet(out / 'forecast_origins.parquet')
    np.save(out / 'utility_predictions.npy', predictions)
    # Freeze genuine next-episode paper forecasts without fabricating any future price row.
    initialize_worker(out)
    paper = []
    for symbol, bank in banks.items():
        for horizon in spec['horizons']:
            record, prediction = forecast_job((symbol, horizon, len(bank.frame), spec))
            for method, values in zip(METHODS, prediction):
                expert_id = int(choose_expert(values[None])[0])
                paper.append({**record, 'method': method, 'expert_id': expert_id,
                              'expert': bank.names[expert_id], 'predicted_utility': float(values[expert_id]),
                              'information_through_close': str(bank.dates[-1].astype('datetime64[D]')),
                              'future_prices_used': False, 'trades_submitted': False})
    write_json(out / 'paper_forecasts.json', paper)
    decisions = {}
    for record, prediction in zip(forecast_records, predictions):
        decisions.setdefault((record['symbol'], record['horizon']), {})[record['start']] = choose_expert(prediction)
    eval_jobs = [(symbol, h, offset_id, offset, decisions[symbol, h], spec)
                 for (symbol, h, offset_id), (offset, starts) in schedules.items()]
    summaries, episodes, nav, phase = [], [], [], time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker, initargs=(out,)) as pool:
        for number, (s, e, n) in enumerate(pool.map(evaluate_schedule, eval_jobs), 1):
            summaries.extend(s)
            episodes.extend(e)
            nav.extend(n)
            if number % 9 == 0:
                print(f'Cost-inclusive event-ledger schedules {number}/{len(eval_jobs)}', flush=True)
    timings['replay_seconds'] = time.perf_counter() - phase
    ordered = pl.DataFrame(summaries).sort('symbol', 'horizon', 'offset_id', 'scenario', 'policy')
    ordered.write_csv(out / 'policy_results.csv')
    pl.DataFrame(episodes).write_parquet(out / 'episode_results.parquet')
    pl.DataFrame(nav).write_parquet(out / 'daily_nav.parquet')
    findings = summarize_diagnostics(out, forecast_records, predictions, bundles, spec)
    write_json(out / 'findings.json', findings)
    timings['total_seconds'] = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {'timings': timings, 'workers': args.workers, 'hmm_models': len(fits),
               'hmm_seed_trials': sum(len(r.get('seed_diagnostics', [])) for r in fits),
               'hmm_failures': sum(r['status'] != 'fitted' for r in fits),
               'hmm_selected_unconverged': sum(not r.get('converged', False) for r in fits if r['status'] == 'fitted'),
               'forecast_origins': len(forecast_records), 'methods': METHODS,
               'forecasts': len(forecast_records) * len(METHODS),
               'cash_fallback_origins': sum(r['status'] != 'fitted' for r in forecast_records),
               'expert_episode_simulations': sum(r['expert_episode_simulations'] for r in label_counts),
               'child_cpu_seconds': usage.ru_utime + usage.ru_stime,
               'maximum_child_peak_rss_mib': usage.ru_maxrss / 1024,
               'experiment_sha256': sha(out / 'experiment.yml'), **findings}
    write_json(out / 'summary.json', summary)
    print(json.dumps(plain(summary), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('research/campaigns/regime_router_example.yml'))
    parser.add_argument('--data', type=Path, default=archive_root() / "benchmarks/exotic_decade_20261024")
    parser.add_argument('--out', type=Path, default=archive_root() / "reports/regime_router_20261024")
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('--workers must be 1..24 on this host')
    run(args)


if __name__ == '__main__':
    main()
