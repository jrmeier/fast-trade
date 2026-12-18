#!/usr/bin/env python
"""Causal HMM entry-regime hypothesis around one immutable composite candidate.

Uses already-seen historical prices. Quarterly model fitting is chronological;
that does not restore an independent holdout for the selected trading template.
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
import time
import warnings

import numpy as np
import polars as pl
import yaml

from fast_trade.paths import archive_root
from fast_trade.ml.exotic_search import build_feature_bank, _categories, _compile_signals, _parse_rules
from fast_trade.ml.parameter_sweep import _kernel


POLICIES = ('original', 'hmm_entry_filter', 'simple_vol_entry_filter')
METRICS = ('return_pct', 'max_drawdown_pct', 'completed_trades', 'exposure_pct',
           'final_equity', 'funding_pnl', 'bankrupt')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (Path, dt.datetime, dt.date)):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False))


def quarter_windows(start, stop, years=3):
    """Calendar boundaries, [start,stop), with prior calendar years for fitting."""
    start, stop = [dt.datetime.fromisoformat(x) for x in (start, stop)]
    if start.day != 1 or start.month not in (1, 4, 7, 10) or stop <= start:
        raise ValueError('Start at a quarter boundary and stop after start')
    cursor = start
    while cursor < stop:
        next_month = cursor.month + 3
        upper = dt.datetime(cursor.year + (next_month > 12), (next_month - 1) % 12 + 1, 1)
        yield cursor.replace(year=cursor.year - years), cursor, min(upper, stop)
        cursor = upper


def volatility_control(training_vol, training_risk_probability, test_vol, cutoff):
    """Match the HMM's training day-veto fraction, never its test outcomes."""
    fraction = float(np.mean(training_risk_probability >= cutoff))
    if fraction == 0:
        return np.ones(len(test_vol), dtype=bool), fraction, None, 'allow_all'
    if fraction == 1:
        return np.zeros(len(test_vol), dtype=bool), fraction, None, 'veto_all'
    threshold = float(np.quantile(training_vol, 1 - fraction))
    return test_vol <= threshold, fraction, threshold, 'threshold'


def apply_entry_permission(signals, permission):
    """Entry-only veto preserves holds and exits, including simultaneous exits."""
    if signals.shape != permission.shape or permission.dtype != np.bool_:
        raise ValueError('Entry permission must be a matching Boolean vector')
    return np.where((signals == 1) & ~permission, 0., signals)


def fit_quarter(job):
    from fast_trade.ml.hmm_filter import FEATURE_COLUMNS, fit_filter, filter_probabilities
    symbol, features, lower, start, stop, config, out = job
    train = features.filter((pl.col('date') >= lower) & (pl.col('date') < start))
    train = train.filter(pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in FEATURE_COLUMNS]))
    test = features.filter((pl.col('date') >= start) & (pl.col('date') < stop))
    if len(train) < config['model']['minimum_training_feature_rows']:
        raise ValueError(f'{symbol}/{start}: insufficient training features')
    if not test.select(pl.all_horizontal([pl.col(c).is_finite() for c in FEATURE_COLUMNS])).to_series().all():
        raise ValueError(f'{symbol}/{start}: unavailable test features')
    details = {'symbol': symbol, 'train_start': str(lower), 'train_stop_exclusive': str(start),
               'training_first_date': str(train['date'][0]), 'training_last_date': str(train['date'][-1]),
               'test_start': str(start), 'test_stop_exclusive': str(stop),
               'train_rows': len(train), 'test_rows': len(test)}
    cutoff = config['policy']['probability_threshold']
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = fit_filter(train, n_states=config['model']['n_states'], seeds=config['model']['seeds'],
                               n_iter=config['model']['n_iter'], tol=config['model']['tol'])
            probabilities = filter_probabilities(model, test, continuation=True)
        simple_allowed, fraction, threshold, mode = volatility_control(
            train['realized_vol'].to_numpy(), model.training_probabilities[:, -1],
            test['realized_vol'].to_numpy(), cutoff)
        allowed = probabilities[:, -1] < cutoff
        state = probabilities.argmax(axis=1).astype(np.int32)
        model_path = Path(out) / 'models' / f'{symbol}_{start.date()}.pickle'
        with model_path.open('wb') as target:
            pickle.dump(model, target, protocol=5)
        transition = model.hmm.transmat_[np.ix_(model.state_order, model.state_order)]
        diagonal = np.diag(transition)
        durations = np.divide(1., 1 - diagonal, out=np.full(len(diagonal), np.inf), where=diagonal < 1)
        train_vol = train['realized_vol'].to_numpy()
        actual_vol_veto = 0. if mode == 'allow_all' else 1. if mode == 'veto_all' else float(
            np.mean(train_vol > threshold))
        details.update(status='fitted', seed=model.seed, converged=model.converged, iterations=model.iterations,
                       iteration_cap=model.iteration_cap, iteration_cap_reached=model.iteration_cap_reached,
                       final_likelihood_gain=model.final_gain,
                       train_log_likelihood=model.train_log_likelihood, raw_state_means=model.raw_state_means.tolist(),
                       transition_matrix_risk_order=transition.tolist(), expected_state_duration_days=durations.tolist(),
                       train_state_mean_probability=model.training_probabilities.mean(axis=0).tolist(),
                       seed_diagnostics=model.diagnostics.to_dicts(), warnings=[str(w.message) for w in caught],
                       training_hmm_veto_day_fraction=fraction, simple_vol_threshold=threshold, simple_vol_mode=mode,
                       training_simple_vol_veto_day_fraction=actual_vol_veto,
                       model_file=str(model_path), model_sha256=sha(model_path))
    except RuntimeError as error:
        # A numerical model failure never removes a quarter or manufactures cash performance.
        probabilities = np.full((len(test), config['model']['n_states']), np.nan)
        allowed = simple_allowed = np.ones(len(test), dtype=bool)
        state = np.full(len(test), -1, dtype=np.int32)
        details.update(status='fallback_original', error=str(error))
    frame = test.select('date', 'realized_vol').with_columns(
        *[pl.Series(f'p_state_{i}', probabilities[:, i]) for i in range(probabilities.shape[1])],
        pl.Series('p_high_vol', probabilities[:, -1]), pl.Series('state', state),
        pl.Series('hmm_entry_allowed', allowed), pl.Series('simple_vol_entry_allowed', simple_allowed),
        pl.lit(symbol).alias('symbol'), pl.lit(str(start.date())).alias('model_quarter'),
        pl.lit(details['status']).alias('model_status'))
    return frame, details


def simulate_policies(bank, rule, regimes, start, stop, fee, slip):
    """Reviewed native ledger, identical original risk rules and zero spot funding."""
    bounds = [np.datetime64(date, 'us').astype(np.int64) for date in (start, stop)]
    begin, end = map(int, np.searchsorted(bank.dates, bounds))
    frame = bank.frame.slice(begin, end - begin)
    if not frame['date'].equals(regimes['date']):
        raise ValueError('Regimes must align exactly with the evaluated market dates')
    if not frame['close_fillable'][-1]:
        raise ValueError('Terminal close must be observed')
    terms, votes, risk = _parse_rules(bank, rule, _categories(bank))
    original = _compile_signals(bank.features, terms, votes, begin, end)[0]
    signals = np.array([original,
                        apply_entry_permission(original, regimes['hmm_entry_allowed'].to_numpy()),
                        apply_entry_permission(original, regimes['simple_vol_entry_allowed'].to_numpy())])
    indicators = np.broadcast_to(signals[None], (7, len(POLICIES), len(frame)))
    parameters = np.empty((len(POLICIES), 9))
    parameters[:, :2] = np.c_[np.arange(len(POLICIES)), np.zeros(len(POLICIES))]
    parameters[:, 2:5], parameters[:, 5:] = [.5, -.5, 1.], risk[0]
    stats = _kernel(frame['open'].to_numpy(), frame['close'].to_numpy(), frame['open_fillable'].to_numpy(),
                    indicators, np.zeros(len(frame) + 1), 0., 4, parameters, 0, len(frame), fee, slip, True)
    return frame, signals, stats, risk[0]


def replay_policy(frame, signals, risk, regimes, fee, slip):
    """Independent physical spot account and decision-time trade attribution."""
    cash, coins, entry, pending, held, eligible, exposed = 1., 0., 0., '', 0, 0, 0
    stop_loss, take, max_hold, cooldown = risk
    nav, trades, active, decision = [], [], None, -1
    dates, probability, states = [regimes[c].to_list() for c in ('date', 'p_high_vol', 'state')]
    for i, row in enumerate(frame.iter_rows(named=True)):
        if pending and row['open_fillable']:
            if coins:
                cash = coins * row['open'] * (1 - slip) * (1 - fee)
                active.update(exit_date=row['date'], exit_reason=pending, first_pending_exit_reason=pending,
                              stop_triggered='stop_at_close' in pending, held_days=held,
                              net_trade_return_pct=(cash / active['initial_capital'] - 1) * 100)
                trades.append(active)
                coins, pending, eligible = 0., '', i + int(cooldown)
            else:
                entry = row['open'] * (1 + slip)
                active = {'signal_date': dates[decision], 'entry_date': row['date'], 'initial_capital': cash,
                          'p_high_vol_at_signal': probability[decision], 'state_at_signal': states[decision],
                          'hmm_allowed_at_signal': regimes['hmm_entry_allowed'][decision],
                          'simple_vol_allowed_at_signal': regimes['simple_vol_entry_allowed'][decision]}
                coins, cash = cash / (entry * (1 + fee)), 0.
                pending, held = '', 0
        if coins:
            held += 1
            exposed += 1
        nav.append(cash + coins * row['close'])
        if pending:
            continue
        if coins:
            move = row['close'] / entry - 1
            reasons = []
            if stop_loss > 0 and move <= -stop_loss:
                reasons.append('stop_at_close')
            if take > 0 and move >= take:
                reasons.append('target_at_close')
            if held >= max_hold:
                reasons.append('holding_limit')
            if signals[i] == -1:
                reasons.append('exit_predicate')
            pending = '|'.join(reasons)
        elif i >= eligible and signals[i] == 1:
            pending, decision = 'entry', i
    if coins:
        cash = coins * frame['close'][-1] * (1 - slip) * (1 - fee)
        nav[-1] = cash
        active.update(exit_date=frame['date'][-1], exit_reason='terminal', first_pending_exit_reason=pending or None,
                      stop_triggered='stop_at_close' in pending, held_days=held,
                      net_trade_return_pct=(cash / active['initial_capital'] - 1) * 100)
        trades.append(active)
    return np.array(nav), trades, exposed / len(frame) * 100


def attribution(trades, cutoff, minimum):
    """Same baseline trades in both groups; rates use completed group trades."""
    rows, interpretation = [], []
    for symbol in sorted(trades['symbol'].unique()):
        source = trades.filter((pl.col('symbol') == symbol) & (pl.col('policy') == 'original'))
        groups = {}
        for label in ('high_vol', 'other', 'model_unavailable'):
            if label == 'model_unavailable':
                group = source.filter(~pl.col('p_high_vol_at_signal').is_finite().fill_null(False))
            else:
                finite = pl.col('p_high_vol_at_signal').is_finite().fill_null(False)
                condition = pl.col('p_high_vol_at_signal') >= cutoff if label == 'high_vol' else (
                    pl.col('p_high_vol_at_signal') < cutoff)
                group = source.filter(finite & condition)
            n = len(group)
            returns = group['net_trade_return_pct'].to_numpy()
            stop_count = int(group['stop_triggered'].sum())
            row = {'symbol': symbol, 'entry_regime_group': label, 'completed_trades': n,
                   'positive_trades': int((returns > 0).sum()), 'stop_triggered_exits': stop_count,
                   'stopout_fraction': stop_count / n if n else None,
                   'mean_net_trade_return_pct': float(returns.mean()) if n else None,
                   'median_net_trade_return_pct': float(np.median(returns)) if n else None,
                   'mean_log_net_trade_return_pct': float(np.log1p(returns / 100).mean() * 100) if n else None}
            rows.append(row)
            groups[label] = row
        high, other = groups['high_vol'], groups['other']
        sufficient = min(high['completed_trades'], other['completed_trades']) >= minimum
        consistent = (high['mean_log_net_trade_return_pct'] < other['mean_log_net_trade_return_pct']
                      and high['stopout_fraction'] > other['stopout_fraction']) if sufficient else None
        interpretation.append({'symbol': symbol, 'minimum_group_counts_met': sufficient,
                               'directionally_consistent_with_hypothesis': consistent,
                               'interpretation': 'descriptive association only; no significance or causal claim'})
    return pl.DataFrame(rows), interpretation


def veto_runs(allowed):
    boundaries = np.diff(np.r_[False, ~allowed, False].astype(np.int8))
    lengths = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
    return {'veto_days': int((~allowed).sum()), 'veto_runs': len(lengths),
            'longest_veto_run_days': int(lengths.max()) if len(lengths) else 0,
            'median_veto_run_days': float(np.median(lengths)) if len(lengths) else 0.}


def summarize(args, config, banks, rule, regimes, fits, started):
    output, trade_rows, nav_frames, annual, stresses, vetoes = [], [], [], [], [], []
    start, stop = config['evaluation']['start'], config['evaluation']['stop_exclusive']
    years = (dt.datetime.fromisoformat(stop) - dt.datetime.fromisoformat(start)).days / 365.25
    fee, slip = config['evaluation']['fee_per_side'], config['evaluation']['adverse_slippage_per_fill']
    for symbol, bank in banks.items():
        states = regimes.filter(pl.col('symbol') == symbol).sort('date')
        frame, signals, stats, risk = simulate_policies(bank, rule, states, start, stop, fee, slip)
        navs = {'date': frame['date']}
        for i, policy in enumerate(POLICIES):
            path, records, exposure = replay_policy(frame, signals[i], risk, states, fee, slip)
            native = dict(zip(METRICS, stats[i]))
            np.testing.assert_allclose(path[-1], native['final_equity'], atol=1e-11, rtol=1e-11)
            assert len(records) == int(native['completed_trades'])
            np.testing.assert_allclose(exposure, native['exposure_pct'], atol=1e-11)
            drawdown = float(np.max(1 - path / np.maximum.accumulate(np.r_[1., path])[1:]) * 100)
            np.testing.assert_allclose(drawdown, native['max_drawdown_pct'], atol=1e-10)
            output.append({'symbol': symbol, 'policy': policy, **native,
                           'cagr_pct': (path[-1] ** (1 / years) - 1) * 100})
            trade_rows.extend(dict(row, symbol=symbol, policy=policy) for row in records)
            navs[policy] = path
            prior = 1.
            for year in sorted(frame['date'].dt.year().unique()):
                indices = np.flatnonzero(frame['date'].dt.year().to_numpy() == year)
                annual.append({'symbol': symbol, 'policy': policy, 'year': year,
                               'return_pct': (path[indices[-1]] / prior - 1) * 100,
                               'convention': 'continuous marked equity; no annual force-close or cash reset'})
                prior = path[indices[-1]]
        buy_hold = frame['close'].to_numpy() / (frame['open'][1] * (1 + slip) * (1 + fee))
        buy_hold[0], buy_hold[-1] = 1., buy_hold[-1] * (1 - slip) * (1 - fee)
        navs['buy_hold'] = buy_hold
        navs['cash'] = np.ones(len(frame))
        output.append({'symbol': symbol, 'policy': 'buy_hold', 'return_pct': (buy_hold[-1] - 1) * 100,
                       'max_drawdown_pct': float(np.max(1 - buy_hold / np.maximum.accumulate(
                           np.r_[1., buy_hold])[1:]) * 100), 'completed_trades': 1, 'exposure_pct': 100 * (len(frame)-1)
                       / len(frame), 'final_equity': buy_hold[-1], 'funding_pnl': 0., 'bankrupt': 0.,
                       'cagr_pct': (buy_hold[-1] ** (1 / years) - 1) * 100})
        output.append({'symbol': symbol, 'policy': 'cash', 'return_pct': 0., 'max_drawdown_pct': 0.,
                       'completed_trades': 0, 'exposure_pct': 0., 'final_equity': 1., 'funding_pnl': 0.,
                       'bankrupt': 0., 'cagr_pct': 0.})
        nav_frames.append(pl.DataFrame(navs).with_columns(pl.lit(symbol).alias('symbol')))
        _, _, stress, _ = simulate_policies(
            bank, rule, states, start, stop, config['evaluation']['stress_fee_per_side'],
            config['evaluation']['stress_slippage_per_fill'])
        stresses.extend({'symbol': symbol, 'policy': policy, **dict(zip(METRICS, stress[i]))}
                        for i, policy in enumerate(POLICIES))
        for policy, name in [('hmm_entry_filter', 'hmm_entry_allowed'),
                             ('simple_vol_entry_filter', 'simple_vol_entry_allowed')]:
            vetoes.append({'symbol': symbol, 'policy': policy, **veto_runs(states[name].to_numpy())})
    result, trades = pl.DataFrame(output), pl.DataFrame(trade_rows)
    groups, association = attribution(
        trades, config['policy']['probability_threshold'],
        config['hypothesis']['minimum_trades_per_group_for_directional_interpretation'])
    result.write_csv(args.out / 'policy_results.csv')
    result.write_parquet(args.out / 'policy_results.parquet')
    trades.write_parquet(args.out / 'trade_attribution.parquet')
    trades.write_csv(args.out / 'trade_attribution.csv')
    groups.write_csv(args.out / 'baseline_regime_groups.csv')
    pl.concat(nav_frames).write_parquet(args.out / 'daily_nav.parquet')
    pl.DataFrame(annual).write_csv(args.out / 'annual_marked_returns.csv')
    pl.DataFrame(stresses).write_csv(args.out / 'cost_stress_results.csv')
    pl.DataFrame(vetoes).write_csv(args.out / 'veto_run_lengths.csv')
    comparisons = []
    for symbol in banks:
        lookup = {row['policy']: row for row in result.filter(pl.col('symbol') == symbol).iter_rows(named=True)}
        hmm, original, simple = lookup['hmm_entry_filter'], lookup['original'], lookup['simple_vol_entry_filter']
        comparisons.append({
            'symbol': symbol,
            'hmm_minus_original_return_pp': hmm['return_pct'] - original['return_pct'],
            'hmm_minus_original_drawdown_pp': hmm['max_drawdown_pct'] - original['max_drawdown_pct'],
            'hmm_minus_simple_vol_return_pp': hmm['return_pct'] - simple['return_pct'],
            'hmm_minus_simple_vol_drawdown_pp': hmm['max_drawdown_pct'] - simple['max_drawdown_pct'],
            'preserves_return_and_reduces_drawdown_vs_original':
                hmm['return_pct'] >= original['return_pct'] - 1e-9
                and hmm['max_drawdown_pct'] < original['max_drawdown_pct'] - 1e-9,
            'dominates_simple_vol_on_return_and_drawdown':
                hmm['return_pct'] >= simple['return_pct'] - 1e-9
                and hmm['max_drawdown_pct'] <= simple['max_drawdown_pct'] + 1e-9
                and (hmm['return_pct'] > simple['return_pct'] + 1e-9
                     or hmm['max_drawdown_pct'] < simple['max_drawdown_pct'] - 1e-9)})
    baseline = trades.filter(pl.col('policy') == 'original')
    vetoed = []
    for symbol in banks:
        for label, name in [('hmm', 'hmm_allowed_at_signal'), ('simple_vol', 'simple_vol_allowed_at_signal')]:
            blocked = baseline.filter((pl.col('symbol') == symbol) & ~pl.col(name))
            vetoed.append({'symbol': symbol, 'filter': label, 'vetoed_baseline_entries': len(blocked),
                           'positive_baseline_trades_vetoed': int((blocked['net_trade_return_pct'] > 0).sum()),
                           'negative_baseline_trades_vetoed': int((blocked['net_trade_return_pct'] < 0).sum())})
    summary = {'source_rule_id': config['source_rule_id'], 'retrospective_only': True,
               'plan_sha256': sha(args.out / 'experiment.yml'), 'elapsed_seconds': time.perf_counter() - started,
               'fit_quarters': len(fits), 'fallback_quarters': sum(f['status'] != 'fitted' for f in fits),
               'unconverged_selected_fits': sum(f['status'] == 'fitted' and not f['converged'] for f in fits),
               'association': association, 'financial_comparisons': comparisons, 'policy_results': output,
               'baseline_entries_vetoed': vetoed, 'independent_cash_coin_accounting_parity': True,
               'no_threshold_feature_seed_or_policy_retuning_after_results': True}
    write_json(args.out / 'summary.json', summary)
    print(json.dumps(clean(summary), indent=2, allow_nan=False), flush=True)


def run(args):
    from fast_trade.ml.hmm_filter import FEATURE_COLUMNS, make_causal_features
    import hmmlearn
    import sklearn
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'experiment.yml').exists():
        raise ValueError('Choose a fresh output directory; experiment plans are immutable')
    original_spec = yaml.safe_load((args.source / 'search_spec.yml').read_text())
    for path, expected in original_spec['artifacts'].items():
        if sha(path) != expected:
            raise ValueError(f'Original experiment changed: {path}')
    config = yaml.safe_load(args.config.read_text())
    if (tuple(config['model']['features']) != FEATURE_COLUMNS or config['model']['feature_window_days'] != 20
            or config['model']['covariance_type'] != 'diag' or config['model']['refit_frequency'] != 'quarterly'
            or config['evaluation']['symbols'] != ['BTC', 'ETH', 'LTC']
            or tuple(config['evaluation']['policies']) != POLICIES):
        raise ValueError('Config must use the documented fixed features, daily assets, covariance and policies')
    rule = pl.read_parquet(args.source / 'rules.parquet').filter(pl.col('rule_id') == config['source_rule_id'])
    if len(rule) != 1:
        raise ValueError('Require exactly one original frozen rule')
    sources = {'BTC': [args.data / 'BTC-USD_daily.parquet', args.data / 'BTC-USD_confirmation_daily.parquet'],
               'ETH': [args.data / 'asset_transfer' / 'ETH-USD.parquet'],
               'LTC': [args.data / 'asset_transfer' / 'LTC-USD.parquet']}
    banks = {symbol: build_feature_bank(pl.concat([pl.read_parquet(p) for p in paths]))
             for symbol, paths in sources.items()}
    config['frozen_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    config['versions'] = {'hmmlearn': hmmlearn.__version__, 'sklearn': sklearn.__version__,
                          'numpy': np.__version__, 'polars': pl.__version__}
    pinned = [
        args.config, Path(__file__),
        Path('fast_trade/ml/hmm_filter.py'), Path('fast_trade/ml/exotic_search.py'),
        Path('fast_trade/ml/parameter_sweep.py'), args.source / 'rules.parquet',
        *[path for paths in sources.values() for path in paths]]
    config['source_hashes'] = {str(p): sha(p) for p in pinned}
    (args.out / 'experiment.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (args.out / 'models').mkdir()
    started, jobs = time.perf_counter(), []
    for symbol, bank in banks.items():
        features = make_causal_features(bank.frame)
        windows = quarter_windows(config['evaluation']['start'], config['evaluation']['stop_exclusive'],
                                  config['model']['train_calendar_years'])
        for lower, start, stop in windows:
            jobs.append((symbol, features, lower, start, stop, config, str(args.out)))
    frames, fits = [], []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(fit_quarter, job) for job in jobs]
        for future in as_completed(futures):
            frame, details = future.result()
            frames.append(frame)
            fits.append(details)
            if len(fits) % 6 == 0 or len(fits) == len(jobs):
                print(f'HMM quarters {len(fits)}/{len(jobs)} in {time.perf_counter()-started:.1f}s', flush=True)
    regimes = pl.concat(frames).sort('symbol', 'date')
    regimes.write_parquet(args.out / 'daily_regime_probabilities.parquet')
    write_json(args.out / 'fit_diagnostics.json', sorted(fits, key=lambda x: (x['symbol'], x['test_start'])))
    summarize(args, config, banks, rule, regimes, fits, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=archive_root() / "reports/exotic_decade_20261024")
    parser.add_argument('--data', type=Path, default=archive_root() / "benchmarks/exotic_decade_20261024")
    parser.add_argument('--config', type=Path, default=Path('research/campaigns/hmm_hypothesis_example.yml'))
    parser.add_argument('--out', type=Path, default=archive_root() / "reports/hmm_hypothesis_20261024")
    parser.add_argument('--workers', type=int, default=6)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
