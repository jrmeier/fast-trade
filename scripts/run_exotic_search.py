#!/usr/bin/env python
"""Frozen two-million composite daily spot search with separate yearly folds.

This is a compact native ledger screen, not millions of full engine reports.
Use POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 to avoid nested thread pools.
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

import numpy as np
import polars as pl
import yaml

from fast_trade.paths import archive_root
from fast_trade.ml.exotic_search import build_feature_bank, evaluate_rules, generate_rules, _compile_signals
from fast_trade.ml.exotic_search import _categories, _parse_rules


_BANK = None
_SPEC = None
METRICS = ('return_pct', 'max_drawdown_pct', 'completed_trades', 'exposure_pct', 'final_equity', 'bankrupt')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize(bank_path, spec):
    global _BANK, _SPEC
    with open(bank_path, 'rb') as source:
        _BANK = pickle.load(source)  # Own local, hashed experiment artifact only.
    _SPEC = spec


def gross_hold(bank, start, stop):
    frame = bank.frame.filter((pl.col('date') >= dt.datetime.fromisoformat(start))
                              & (pl.col('date') < dt.datetime.fromisoformat(stop)))
    # Same first possible execution: signal after first day's close, next OPEN.
    return float(frame['close'][-1] / frame['open'][1])


def evaluate_folds(rules, folds, prefix):
    cost = _SPEC['costs']
    result = rules.select('rule_id')
    for index, (start, stop) in enumerate(folds):
        metrics = evaluate_rules(_BANK, rules, start, stop, cost['fee_rate_fraction_per_side'],
                                 cost['slippage_fraction_per_fill'], batch_size=1024).select('rule_id', *METRICS)
        result = result.join(metrics.rename({name: f'{prefix}{index}_{name}' for name in METRICS}), on='rule_id')
    return result


def score_folds(frame, folds, prefix, bank):
    adjusted = []
    for index, (start, stop) in enumerate(folds):
        name = f'{prefix}{index}_adjusted_log_excess'
        frame = frame.with_columns((100 * (pl.col(f'{prefix}{index}_final_equity').log()
                                    - pl.col(f'{prefix}{index}_exposure_pct') / 100
                                    * np.log(gross_hold(bank, start, stop)))).alias(name))
        adjusted.append(name)
    values = frame.select(adjusted).to_numpy()
    dd = frame.select([f'{prefix}{i}_max_drawdown_pct' for i in range(len(folds))]).to_numpy()
    score = np.median(values, axis=1) + .25 * np.min(values, axis=1) - .1 * np.max(dd, axis=1)
    score -= .1 * np.std(values, axis=1)
    return frame.with_columns(pl.Series(f'{prefix}_score', score))


def eligible_training(frame, selection):
    checks = []
    for i in range(3):
        checks += [pl.col(f't{i}_completed_trades') >= selection['training_min_completed_each_year'],
                   pl.col(f't{i}_max_drawdown_pct') <= selection['training_max_drawdown_pct'],
                   ~pl.col(f't{i}_bankrupt')]
    checks += [pl.sum_horizontal([pl.col(f't{i}_completed_trades') for i in range(3)])
               >= selection['training_min_completed_total'],
               pl.sum_horizontal([(pl.col(f't{i}_return_pct') > 0).cast(pl.Int8) for i in range(3)])
               >= selection['training_min_positive_return_years'],
               pl.sum_horizontal([(pl.col(f't{i}_adjusted_log_excess') > 0).cast(pl.Int8) for i in range(3)])
               >= selection['training_min_positive_adjusted_excess_years'],
               pl.mean_horizontal([pl.col(f't{i}_exposure_pct') / 100 for i in range(3)])
               .is_between(*selection['training_exposure_mean_range'])]
    return frame.filter(pl.all_horizontal(checks))


def eligible_validation(frame, selection):
    checks = []
    for i in range(2):
        checks += [pl.col(f'v{i}_return_pct') > 0, pl.col(f'v{i}_adjusted_log_excess') > 0,
                   pl.col(f'v{i}_max_drawdown_pct') <= selection['validation_max_drawdown_pct'],
                   ~pl.col(f'v{i}_bankrupt')]
    checks.append(pl.sum_horizontal('v0_completed_trades', 'v1_completed_trades')
                  >= selection['validation_min_completed_total'])
    return frame.filter(pl.all_horizontal(checks))


def diverse(frame, rules, metadata, score, limit, cap):
    """Limit exact entry transformer sets, ignoring periods/thresholds/exit tweaks."""
    ordered = frame.join(rules, on='rule_id', how='left').sort([score, 'rule_id'], descending=[True, False])
    transformers = metadata['transformer'].to_list()
    counts, chosen = {}, []
    for row in ordered.iter_rows(named=True):
        signature = tuple(sorted(transformers[row[f'e{i}_feature']] for i in range(4) if row[f'e{i}_feature'] >= 0))
        if counts.get(signature, 0) >= cap:
            continue
        counts[signature] = counts.get(signature, 0) + 1
        chosen.append(row['rule_id'])
        if len(chosen) == limit:
            break
    return ordered.filter(pl.col('rule_id').is_in(chosen))


def prepare(args):
    out = args.out
    if (out / 'search_spec.yml').exists():
        return verify(out)
    spec = yaml.safe_load((out / 'search_spec_draft.yml').read_text())
    selection = spec['selection']
    selection['training_max_per_entry_transformer_set'] = 25
    selection['final_max_per_entry_transformer_set'] = 1
    selection['validation_score'] = 'median adjusted log excess +0.25*minimum -0.10*maximum drawdown -0.10*std'
    spec['benchmark'] = 'Gross buy-hold uses second daily open to last daily close; cash has zero return.'
    source = args.data / 'BTC-USD_daily.parquet'
    bank = build_feature_bank(pl.read_parquet(source))
    rules = generate_rules(bank, count=spec['requested_unique_rules'], seed=spec['seed'])
    assert len(rules) == spec['requested_unique_rules'] and rules.drop('rule_id').n_unique() == len(rules)
    assert bank.metadata['transformer'].n_unique() >= spec['rules']['minimum_distinct_transformer_identities']
    rules.write_parquet(out / 'rules.parquet')
    bank.metadata.write_parquet(out / 'feature_catalog.parquet')
    bank.metadata.write_csv(out / 'feature_catalog.csv')
    with (out / 'feature_bank.pickle').open('wb') as target:
        pickle.dump(bank, target, protocol=5)
    spec['frozen_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    spec['artifacts'] = {str(path): digest(path) for path in (
        source, out / 'rules.parquet', out / 'feature_bank.pickle', out / 'feature_catalog.parquet',
        Path('fast_trade/ml/exotic_search.py'), Path('fast_trade/ml/parameter_sweep.py'), Path(__file__))}
    (out / 'search_spec.yml').write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f'Frozen {len(rules):,} unique rules; {len(bank.metadata)} features / '
          f'{bank.metadata["transformer"].n_unique()} TA identities.', flush=True)
    return spec


def verify(out):
    spec = yaml.safe_load((out / 'search_spec.yml').read_text())
    for name, sha in spec['artifacts'].items():
        if digest(name) != sha:
            raise ValueError(f'Frozen artifact changed: {name}')
    return spec


def train(args, spec):
    initialize(args.out / 'feature_bank.pickle', spec)
    rules = pl.read_parquet(args.out / 'rules.parquet')
    # Warm native signatures once, then workers load disk caches.
    evaluate_folds(rules.head(1), spec['training_folds'], 't')
    started, pieces, completed = time.perf_counter(), [], 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize,
                             initargs=(args.out / 'feature_bank.pickle', spec)) as pool:
        futures = [pool.submit(evaluate_folds, rules.slice(offset, 8192), spec['training_folds'], 't')
                   for offset in range(0, len(rules), 8192)]
        for future in as_completed(futures):
            result = future.result()
            pieces.append(result)
            completed += len(result)
            if len(pieces) % 20 == 0 or completed == len(rules):
                print(f'Training {completed:,}/{len(rules):,} across three years in '
                      f'{time.perf_counter() - started:.1f}s', flush=True)
    frame = score_folds(pl.concat(pieces).sort('rule_id'), spec['training_folds'], 't', _BANK)
    frame.write_parquet(args.out / 'training_results.parquet')
    eligible = eligible_training(frame, spec['selection'])
    selected = diverse(eligible, rules, _BANK.metadata, 't_score',
                       spec['selection']['training_shortlist_limit'],
                       spec['selection']['training_max_per_entry_transformer_set'])
    selected.write_parquet(args.out / 'training_shortlist.parquet')
    info = {'unique_rules': len(rules), 'annual_ledger_simulations': len(frame) * 3,
            'eligible_training': len(eligible), 'training_shortlist': len(selected),
            'training_seconds': time.perf_counter() - started, 'workers': args.workers,
            'training_results_sha256': digest(args.out / 'training_results.parquet'),
            'training_shortlist_sha256': digest(args.out / 'training_shortlist.parquet'),
            'spec_sha256': digest(args.out / 'search_spec.yml')}
    (args.out / 'training_checkpoint.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


def validate(args, spec):
    initialize(args.out / 'feature_bank.pickle', spec)
    checkpoint = json.loads((args.out / 'training_checkpoint.json').read_text())
    assert checkpoint['spec_sha256'] == digest(args.out / 'search_spec.yml')
    assert checkpoint['training_results_sha256'] == digest(args.out / 'training_results.parquet')
    assert checkpoint['training_shortlist_sha256'] == digest(args.out / 'training_shortlist.parquet')
    selected = pl.read_parquet(args.out / 'training_shortlist.parquet')
    rules = pl.read_parquet(args.out / 'rules.parquet').join(selected.select('rule_id'), on='rule_id', how='semi')
    frame = score_folds(evaluate_folds(rules, spec['validation_folds'], 'v'), spec['validation_folds'], 'v', _BANK)
    frame.write_parquet(args.out / 'validation_results.parquet')
    eligible = eligible_validation(frame, spec['selection'])
    final = diverse(eligible, rules, _BANK.metadata, 'v_score', spec['selection']['final_shortlist_limit'],
                    spec['selection']['final_max_per_entry_transformer_set'])
    final.write_parquet(args.out / 'frozen_finalists.parquet')
    frozen = {'frozen_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'spec_sha256': digest(args.out / 'search_spec.yml'), 'validation_evaluated': len(rules),
              'validation_results_sha256': digest(args.out / 'validation_results.parquet'),
              'validation_eligible': len(eligible), 'finalists': len(final),
              'finalists_sha256': digest(args.out / 'frozen_finalists.parquet'),
              'rule_ids': final['rule_id'].to_list()}
    (args.out / 'frozen_finalists.json').write_text(json.dumps(frozen, indent=2))
    print(json.dumps(frozen), flush=True)


def replay_spot(bank, rules, start, stop, fee, slip):
    """Independent physical spot cash/coin accounting for finalist NAV parity."""
    bounds = [np.datetime64(date, 'us').astype(np.int64) for date in (start, stop)]
    begin, end = np.searchsorted(bank.dates, bounds)
    terms, votes, risk = _parse_rules(bank, rules, _categories(bank))
    signals = _compile_signals(bank.features, terms, votes, int(begin), int(end))
    opens, closes = [bank.frame[c].to_numpy()[begin:end] for c in ('open', 'close')]
    fillable = bank.frame['open_fillable'].to_numpy()[begin:end]
    paths = np.empty_like(signals)
    for r in range(len(rules)):
        cash, coins, entry, pending, held, eligible = 1., 0., 0., 0, 0, 0
        stop_loss, take, max_hold, cooldown = risk[r]
        for i in range(len(opens)):
            if pending and fillable[i]:
                if coins:
                    cash = coins * opens[i] * (1 - slip) * (1 - fee)
                    coins, pending, eligible = 0., 0, i + int(cooldown)
                else:
                    entry = opens[i] * (1 + slip)
                    coins, cash = cash / (entry * (1 + fee)), 0.
                    pending, held = 0, 0
            if coins:
                held += 1
            paths[r, i] = cash + coins * closes[i]
            if pending:
                continue
            if coins:
                move = closes[i] / entry - 1
                if ((stop_loss > 0 and move <= -stop_loss) or (take > 0 and move >= take)
                        or held >= max_hold or signals[r, i] == -1):
                    pending = 2
            elif i >= eligible and signals[r, i] == 1:
                pending = 1
        if coins:
            paths[r, -1] = coins * closes[-1] * (1 - slip) * (1 - fee)
    return paths, bank.frame['date'].slice(int(begin), int(end - begin))


def baseline(bank, start, stop, fee, slip):
    frame = bank.frame.filter((pl.col('date') >= dt.datetime.fromisoformat(start))
                              & (pl.col('date') < dt.datetime.fromisoformat(stop)))
    nav = frame['close'].to_numpy() / (frame['open'][1] * (1 + slip) * (1 + fee))
    nav[0], nav[-1] = 1., nav[-1] * (1 - slip) * (1 - fee)
    peaks = np.maximum.accumulate(np.r_[1., nav])[1:]
    return {'return_pct': float((nav[-1] - 1) * 100),
            'max_drawdown_pct': float(np.max(1 - nav / peaks) * 100), 'completed_trades': 1}, nav


def test_final(args, spec):
    initialize(args.out / 'feature_bank.pickle', spec)
    receipt = json.loads((args.out / 'frozen_finalists.json').read_text())
    assert receipt['spec_sha256'] == digest(args.out / 'search_spec.yml')
    assert receipt['finalists_sha256'] == digest(args.out / 'frozen_finalists.parquet')
    assert receipt['validation_results_sha256'] == digest(args.out / 'validation_results.parquet')
    frozen = pl.read_parquet(args.out / 'frozen_finalists.parquet')
    rules = pl.read_parquet(args.out / 'rules.parquet').join(frozen.select('rule_id'), on='rule_id', how='semi')
    info = json.loads((args.out / 'training_checkpoint.json').read_text())
    assert info['spec_sha256'] == receipt['spec_sha256']
    info.update(receipt)
    if not len(rules):
        info['conclusion'] = 'No rules passed both validation years; final window not tested.'
        (args.out / 'summary.json').write_text(json.dumps(info, indent=2))
        return
    cost = spec['costs']
    start, stop = spec['test_window']
    fee, slip = cost['fee_rate_fraction_per_side'], cost['slippage_fraction_per_fill']
    result = evaluate_rules(_BANK, rules, start, stop, fee, slip, batch_size=256)
    paths, dates = replay_spot(_BANK, rules, start, stop, fee, slip)
    np.testing.assert_allclose(paths[:, -1], result['final_equity'].to_numpy(), atol=1e-11, rtol=1e-11)
    portfolio = paths.mean(axis=0)
    peaks = np.maximum.accumulate(np.r_[1., portfolio])[1:]
    buy_hold, hold_nav = baseline(_BANK, start, stop, fee, slip)
    result = result.with_columns(pl.lit(buy_hold['return_pct']).alias('buy_hold_return_pct'),
                                 ((pl.col('return_pct') > buy_hold['return_pct']) & (pl.col('return_pct') > 0))
                                 .alias('beats_buy_hold_and_cash'))
    result.write_parquet(args.out / 'final_results.parquet')
    result.write_csv(args.out / 'final_results.csv')
    nav = pl.DataFrame({'date': dates, 'portfolio': portfolio, 'buy_hold': hold_nav,
                        **{f'rule_{r}': paths[i] for i, r in enumerate(rules['rule_id'])}})
    nav.write_parquet(args.out / 'final_daily_nav.parquet')
    stress = evaluate_rules(_BANK, rules, start, stop, cost['stress_fee_rate'], cost['stress_slippage_rate'])
    stress.write_parquet(args.out / 'stress_results.parquet')
    diagnostic = evaluate_rules(_BANK, rules, start, stop, 0., 0.)
    diagnostic.write_parquet(args.out / 'zero_cost_diagnostic.parquet')
    annual = []
    for lower, upper in [('2022-01-01', '2023-01-01'), ('2023-01-01', '2024-01-01'),
                         ('2024-01-01', '2024-10-08')]:
        annual.append(evaluate_rules(_BANK, rules, lower, upper, fee, slip)
                      .with_columns(pl.lit(lower).alias('start'), pl.lit(upper).alias('stop')))
    pl.concat(annual).write_parquet(args.out / 'final_annual_reset_diagnostics.parquet')
    years = (dt.datetime.fromisoformat(stop) - dt.datetime.fromisoformat(start)).days / 365.25
    info.update({'final_test_window': [start, stop], 'test_was_first_evaluated_after_freeze': True,
                 'profitable_finalists': int((result['return_pct'] > 0).sum()),
                 'beats_buy_hold_and_cash': int(result['beats_buy_hold_and_cash'].sum()),
                 'portfolio_return_pct': float((portfolio[-1] - 1) * 100),
                 'portfolio_cagr_pct': float((portfolio[-1] ** (1 / years) - 1) * 100),
                 'portfolio_max_drawdown_pct': float(np.max(1 - portfolio / peaks) * 100),
                 'mean_exposure_pct': result['exposure_pct'].mean(),
                 'buy_hold': buy_hold, 'cash_return_pct': 0.,
                 'stress_portfolio_return_pct': stress['return_pct'].mean(),
                 'zero_cost_portfolio_return_pct': diagnostic['return_pct'].mean(),
                 'independent_spot_ledger_parity': True,
                 'finalists_all': result.select('rule_id', *METRICS, 'beats_buy_hold_and_cash').to_dicts()})
    (args.out / 'summary.json').write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k not in ('finalists_all', 'rule_ids')}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=archive_root() / "benchmarks/exotic_decade_20261024")
    parser.add_argument('--out', type=Path, default=archive_root() / "reports/exotic_decade_20261024")
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--phase', choices=['prepare', 'train', 'validate', 'test', 'all'], default='all')
    args = parser.parse_args()
    spec = prepare(args)
    if args.phase in ('train', 'all'):
        train(args, spec)
    if args.phase in ('validate', 'all'):
        validate(args, spec)
    if args.phase in ('test', 'all'):
        test_final(args, spec)


if __name__ == '__main__':
    main()
