#!/usr/bin/env python
"""Run one million cached strategy/asset evaluations, then validate frozen candidates.

This is a compact parameter screen, not one million full run_backtest reports.
Input data and selection rules are frozen in the run's search_spec.json first.
Set POLARS_MAX_THREADS=1 and OPENBLAS_NUM_THREADS=1 before starting Python.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import polars as pl

from fast_trade.paths import archive_root
from fast_trade.ml.parameter_sweep import build_market, evaluate, generate_configs


_DATA = None
_FRAMES = {}
_FUNDING = {}
_MARKETS = OrderedDict()


def initialize(data: str):
    global _DATA, _FRAMES, _FUNDING, _MARKETS
    _DATA = Path(data)
    _FRAMES, _FUNDING, _MARKETS = {}, {}, OrderedDict()


def market_for(segment: str, symbol: str, minutes: int):
    key = (segment, symbol, minutes)
    if key in _MARKETS:
        _MARKETS.move_to_end(key)
        return _MARKETS[key]
    frame_key = (segment, symbol)
    if frame_key not in _FRAMES:
        _FRAMES[frame_key] = pl.read_parquet(_DATA / 'candles' / segment / f'{symbol}.parquet')
    if symbol not in _FUNDING:
        _FUNDING[symbol] = pl.read_parquet(_DATA / 'funding' / f'{symbol}.parquet')
    market = build_market(_FRAMES[frame_key], minutes=minutes, funding=_FUNDING[symbol])
    _MARKETS[key] = market
    while len(_MARKETS) > 2:
        _MARKETS.popitem(last=False)
    return market


def evaluate_job(job):
    symbol, minutes, family, configs, segment, start, stop, fee, slippage = job
    market = market_for(segment, symbol, minutes)
    lower = dt.datetime.fromisoformat(start) if start else None
    upper = dt.datetime.fromisoformat(stop) if stop else None
    frame = market.frame
    if lower is not None:
        frame = frame.filter(pl.col('date') >= lower)
    if upper is not None:
        frame = frame.filter(pl.col('date') < upper)
    fillable = frame.filter(pl.col('close_fillable'))
    if fillable.is_empty():
        raise ValueError(f'No observed execution bars for {symbol}/{minutes}')
    # The engine rejects forced closes at synthetic zero-volume endpoints.
    endpoint = fillable['date'][-1] + dt.timedelta(minutes=minutes)
    if upper is None or endpoint < upper:
        upper = endpoint
    started = time.perf_counter()
    result = evaluate(market, family, configs, start=lower, stop=upper,
                      fee_rate=fee, slippage_rate=slippage)
    assert result.height == configs.height
    result = result.with_columns(pl.lit(symbol).alias('symbol'), pl.lit(minutes).alias('minutes'),
                                 pl.lit(family).alias('family'))
    return result, {'symbol': symbol, 'minutes': minutes, 'family': family,
                    'configs': result.height, 'evaluate_seconds': time.perf_counter() - started,
                    'funding_status': market.funding_status, 'funding_caveat': market.funding_caveat,
                    'effective_start': str(frame['date'][0]), 'effective_stop': str(upper)}


def ranked(frame: pl.DataFrame):
    return frame.with_columns((pl.col('return_pct') - 0.5 * pl.col('max_drawdown_pct').abs()).alias('score'))


def choose_finalists(eligible, selection):
    """Apply the precommitted score and diversity limits without final-period data."""
    ordered = ranked(eligible).sort(['score', 'symbol', 'config_id'], descending=[True, False, False])
    limits = selection['final_diversification']
    chosen, cell_counts, asset_counts, family_counts = [], {}, {}, {}
    for row in ordered.iter_rows(named=True):
        cell = row['symbol'], row['minutes'], row['family']
        family_key = row['symbol'], row['family']
        if (cell_counts.get(cell, 0) >= limits['max_per_asset_timeframe_family']
                or asset_counts.get(row['symbol'], 0) >= limits['max_per_asset']
                or family_counts.get(family_key, 0) >= limits['max_per_asset_family']):
            continue
        chosen.append(row)
        cell_counts[cell] = cell_counts.get(cell, 0) + 1
        asset_counts[row['symbol']] = asset_counts.get(row['symbol'], 0) + 1
        family_counts[family_key] = family_counts.get(family_key, 0) + 1
        if len(chosen) == selection['final_shortlist_limit']:
            break
    return pl.DataFrame(chosen, schema=ordered.schema) if chosen else ordered.head(0)


def hold_baseline(market, symbol, start, stop, direction, fee, slip):
    """Untuned 1x directional holding, with the same execution/cost convention."""
    start, stop = dt.datetime.fromisoformat(start), dt.datetime.fromisoformat(stop)
    frame = market.frame.filter((pl.col('date') >= start) & (pl.col('date') < stop))
    final_close = frame.filter(pl.col('close_fillable'))['date'][-1]
    frame = frame.filter(pl.col('date') <= final_close)
    times = frame['date'].to_numpy().astype('datetime64[us]').astype(np.int64)
    first_index = int(np.searchsorted(market.dates, times[0]))
    cash, quantity, entry, peak, drawdown = 1.0, 0.0, 0.0, 1.0, 0.0
    for i, row in enumerate(frame.iter_rows(named=True)):
        cash -= quantity * market.funding[first_index + i]
        equity = cash + quantity * (row['open'] - entry)
        if equity <= 0:
            return -100.0, 100.0
        if quantity == 0 and i >= 1 and row['open_fillable']:
            entry = row['open'] * (1 + direction * slip)
            quantity = direction / entry
            cash -= abs(quantity) * entry * fee
        equity = cash + quantity * (row['close'] - entry)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        if equity <= 0:
            return -100.0, 100.0
    if quantity:
        boundary = final_close + dt.timedelta(minutes=market.minutes)
        terminal_rate = _FUNDING[symbol].filter(pl.col('date') == boundary)['rate']
        if len(terminal_rate):
            cash -= quantity * frame['close'][-1] * terminal_rate[0]
        exit_price = frame['close'][-1] * (1 - direction * slip)
        cash += quantity * (exit_price - entry) - abs(quantity) * exit_price * fee
        drawdown = max(drawdown, 1 - cash / peak)
    return (cash - 1) * 100, drawdown * 100


def attach_baselines(results, spec, data):
    if results.is_empty():
        return results
    initialize(str(data))
    rows = []
    for group in results.partition_by(['symbol', 'minutes']):
        symbol, minutes = group.select('symbol', 'minutes').row(0)
        market = market_for('later', symbol, minutes)
        kwargs = (market, symbol, *spec['windows']['test'])
        long, _ = hold_baseline(*kwargs, 1, spec['fee_rate_fraction_per_side'], spec['slippage_fraction_per_fill'])
        short, _ = hold_baseline(*kwargs, -1, spec['fee_rate_fraction_per_side'], spec['slippage_fraction_per_fill'])
        rows.append({'symbol': symbol, 'minutes': minutes,
                     'buy_hold_return_pct': long, 'short_hold_return_pct': short})
    return results.join(pl.DataFrame(rows), on=['symbol', 'minutes'], how='left').with_columns(
        (pl.col('return_pct') - pl.col('buy_hold_return_pct')).alias('excess_vs_buy_hold_pp'),
        (pl.col('return_pct') - pl.col('short_hold_return_pct')).alias('excess_vs_short_hold_pp'),
        ((pl.col('return_pct') > pl.max_horizontal('buy_hold_return_pct', 'short_hold_return_pct', pl.lit(0.0))))
        .alias('beats_both_holds_and_cash'),
    )


def run(args):
    output = args.out
    spec = json.loads((output / 'search_spec.json').read_text())
    spec_hash = hashlib.sha256((output / 'search_spec.json').read_bytes()).hexdigest()
    configs_dir = output / 'configs'
    configs_dir.mkdir(exist_ok=True)
    configurations = {}
    jobs = []
    for minutes in spec['bar_minutes']:
        for family in spec['families']:
            configs = generate_configs(family, count=spec['configs_per_family_and_timeframe'],
                                       seed=spec['seed'] + minutes)
            assert configs.height == 5000 and configs['config_id'].n_unique() == 5000
            assert configs.drop('config_id').n_unique() == 5000
            configs.write_parquet(configs_dir / f'{family}_{minutes}.parquet')
            configurations[(minutes, family)] = configs
            for symbol in spec['assets']:
                jobs.append((symbol, minutes, family, configs, 'train', None, None,
                             spec['fee_rate_fraction_per_side'], spec['slippage_fraction_per_fill']))
    assert sum(j[3].height for j in jobs) == 1_000_000
    # Compile and cache the native kernel once before workers import its cache.
    initialize(str(args.data))
    evaluate_job((*jobs[0][:3], jobs[0][3].head(1), *jobs[0][4:]))
    timing = {'search_spec_sha256': spec_hash, 'workers': args.workers, 'jobs': []}
    started = time.perf_counter()
    training = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(str(args.data),)) as pool:
        futures = [pool.submit(evaluate_job, job) for job in jobs]
        for future in as_completed(futures):
            result, details = future.result()
            training.append(result)
            timing['jobs'].append(details)
            done = sum(f.height for f in training)
            if len(training) % 10 == 0:
                print(f'Training {done:,}/1,000,000 in {time.perf_counter()-started:.1f}s', flush=True)
    timing['million_training_wall_seconds'] = time.perf_counter() - started
    train = pl.concat(training).sort('symbol', 'minutes', 'family', 'config_id')
    assert train.height == 1_000_000
    train.write_parquet(output / 'million_training_results.parquet')
    (output / 'training_checkpoint.json').write_text(json.dumps({
        'search_spec_sha256': spec_hash, 'rows': train.height, 'timing': timing}, indent=2))
    selection = spec['selection']
    shortlisted = []
    for group in train.partition_by(['symbol', 'minutes', 'family'], maintain_order=True):
        minimum = selection['minimum_training_completed_trades'][str(group['minutes'][0])]
        eligible = group.filter((pl.col('completed_trades') >= minimum)
                                & (pl.col('return_pct') > 0)
                                & (pl.col('max_drawdown_pct').abs()
                                   <= selection['maximum_training_drawdown_percent']) & ~pl.col('bankrupt'))
        if eligible.height:
            selected = ranked(eligible).sort(['score', 'config_id'], descending=[True, False])
            shortlisted.append(selected.head(selection['train_shortlist_per_asset_timeframe_family']))
    if not shortlisted:
        summary = {'training_variations': 1_000_000, 'training_shortlist': 0,
                   'conclusion': 'No training candidates met the frozen filters.', 'timing': timing}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        return
    shortlist = pl.concat(shortlisted)
    shortlist.write_parquet(output / 'train_shortlist.parquet')
    print('Frozen training shortlist:', shortlist.height, flush=True)
    validation = evaluate_shortlist(shortlist, configurations, spec, args, 'validation',
                                    spec['slippage_fraction_per_fill'])
    validation.write_parquet(output / 'validation_results.parquet')
    eligible = validation.filter((pl.col('return_pct') > 0)
                                 & (pl.col('completed_trades') >= selection['validation_minimum_completed_trades'])
                                 & (pl.col('max_drawdown_pct').abs()
                                    <= selection['maximum_validation_drawdown_percent']) & ~pl.col('bankrupt'))
    frozen = choose_finalists(eligible, selection)
    frozen.write_parquet(output / 'frozen_final_candidates.parquet')
    # This manifest is written BEFORE any candidate is evaluated on final data.
    (output / 'frozen_final_candidates.json').write_text(json.dumps({
        'search_spec_sha256': spec_hash, 'selected_using': 'training and validation only',
        'test_results_not_used_for_selection': True, 'candidates': frozen.to_dicts()}, indent=2))
    print('Frozen final shortlist:', frozen.height, flush=True)
    final = evaluate_shortlist(frozen, configurations, spec, args, 'test',
                               spec['slippage_fraction_per_fill'])
    stressed = evaluate_shortlist(frozen, configurations, spec, args, 'test', 0.0003)
    final = attach_baselines(final, spec, args.data)
    final.write_csv(output / 'final_results.csv')
    final.write_parquet(output / 'final_results.parquet')
    stressed.write_csv(output / 'final_stress_3bp.csv')
    summary = {'training_variations': train.height, 'assets': spec['assets'], 'families': spec['families'],
               'bar_minutes': spec['bar_minutes'], 'training_net_positive': train.filter(pl.col('return_pct') > 0).height,
               'training_shortlist': shortlist.height, 'validation_net_positive': eligible.height,
               'frozen_final_candidates': frozen.height,
               'final_net_positive': final.filter(pl.col('return_pct') > 0).height,
               'final_positive_at_3bp_slippage': stressed.filter(pl.col('return_pct') > 0).height,
               'final_beats_both_directional_holds_and_cash':
                   final.filter(pl.col('beats_both_holds_and_cash')).height if final.height else 0,
               'frozen_equal_weight_final_return_pct': final['return_pct'].mean(),
               'frozen_equal_weight_stress_return_pct': stressed['return_pct'].mean(),
               'windows': spec['windows'], 'timing': timing,
               'all_funding_statuses': sorted(set(j['funding_status'] for j in timing['jobs'])),
               'selection_caveat': 'One million searched configurations; final data held out from this search only.',
               'funding_caveat': 'Hourly rates verified; historical oracle prices proxied by boundary trade prices.',
               'final_results': final.to_dicts(), 'final_stress_3bp': stressed.to_dicts()}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (output / 'timing.json').write_text(json.dumps(timing, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in
                      ['timing', 'final_results', 'final_stress_3bp']}, indent=2), flush=True)


def evaluate_shortlist(rows, configurations, spec, args, phase, slippage):
    if rows.is_empty():
        return rows.drop('score') if 'score' in rows.columns else rows
    jobs = []
    for group in rows.partition_by(['symbol', 'minutes', 'family'], maintain_order=True):
        symbol, minutes, family = group.select('symbol', 'minutes', 'family').row(0)
        selected = configurations[(minutes, family)].filter(pl.col('config_id').is_in(group['config_id'].implode()))
        start, stop = spec['windows'][phase]
        jobs.append((symbol, minutes, family, selected, 'later', start, stop,
                     spec['fee_rate_fraction_per_side'], slippage))
    with ProcessPoolExecutor(min(args.workers, len(jobs)), mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(str(args.data),)) as pool:
        pairs = list(pool.map(evaluate_job, jobs))
    (args.out / f'{phase}_windows_slippage_{slippage:.4f}.json').write_text(
        json.dumps([details for result, details in pairs], indent=2))
    results = [result for result, details in pairs]
    return pl.concat(results).sort('symbol', 'minutes', 'family', 'config_id')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=archive_root() / "benchmarks/million_search_20261024")
    parser.add_argument('--out', type=Path, default=archive_root() / "reports/million_search_20261024")
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    run(args)


if __name__ == '__main__':
    main()
