#!/usr/bin/env python
"""Bounded daily forecast search with calibrated probabilities and dollar accounting."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys

for key in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_trade.ml.daily_forecast import forecast, simulate, weekly_score  # noqa: E402

FRAME = None
SPEC = None


def initialize(path, spec):
    global FRAME, SPEC
    FRAME, SPEC = pl.read_parquet(path), spec


def simulate_config(probabilities, horizon, threshold, start, stop):
    return simulate(FRAME, probabilities, horizon, threshold, start, stop,
                    capital=SPEC['capital_usd'], minimum_trade=SPEC['minimum_trade_usd'],
                    fee=SPEC['fee_rate'], slippage=SPEC['slippage_rate'], weekly_target=SPEC['weekly_target'])


def search_group(task):
    model, horizon, family = task
    spec = SPEC
    years = range(int(spec['search_start'][:4]), int(spec['search_stop'][:4]))
    try:
        probabilities, _, fits = forecast(FRAME, horizon, model, years,
                                          spec['fee_rate'], spec['slippage_rate'], spec['weekly_target'],
                                          spec['random_seed'], family)
        rows = []
        for threshold in spec['probability_thresholds']:
            report, _, _, _ = simulate_config(
                probabilities, horizon, threshold, spec['search_start'], spec['search_stop'])
            score = weekly_score(report, spec['weekly_target'], spec['minimum_search_trades'])
            rows.append(dict(model=model, horizon=horizon, feature_family=family,
                             threshold=threshold, score=score, search=report))
        return dict(model=model, horizon=horizon, feature_family=family, candidates=rows, fits=fits, error=None)
    except Exception as exc:
        return dict(model=model, horizon=horizon, feature_family=family,
                    candidates=[], error=f'{type(exc).__name__}: {exc}')


def write(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'research/campaigns/daily_forecast_example.yml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = yaml.safe_load(args.config.read_text())
    source = ROOT / spec['source_cache']
    # Existing, trusted research cache. Preserve it and pin a standalone Polars input.
    with source.open('rb') as stream:
        frame = pickle.load(stream)['bank'].frame
    frozen = args.output / 'daily_input.parquet'
    frame.write_parquet(frozen)
    spec['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    spec['input_sha256'] = hashlib.sha256(frozen.read_bytes()).hexdigest()
    spec['frozen_at_utc'] = datetime.now(timezone.utc).isoformat()
    spec['code_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__).resolve(), ROOT / 'fast_trade/ml/daily_forecast.py',
                                     ROOT / 'fast_trade/ml/classifier.py')}
    (args.output / 'experiment.yml').write_text(yaml.safe_dump(spec, sort_keys=False))
    initialize(frozen, spec)
    tasks = [(model, horizon, family) for model in spec['models'] for horizon in spec['horizons_days']
             for family in spec['feature_families']]
    groups, candidates = [], []
    with ProcessPoolExecutor(max_workers=spec['workers'], mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(str(frozen), spec)) as pool:
        jobs = [pool.submit(search_group, task) for task in tasks]
        for done, future in enumerate(as_completed(jobs), 1):
            result = future.result()
            groups.append(result)
            candidates.extend(result['candidates'])
            write(args.output / 'search_progress.json', dict(
                completed_groups=done, total_groups=len(tasks), candidates=len(candidates)))
            print(f"Search {done}/{len(tasks)}: {result['model']} horizon={result['horizon']} "
                  f"error={result['error']}", flush=True)
    candidates.sort(key=lambda row: (
        -row['score'], row['model'], row['horizon'], row['threshold'], row['feature_family']))
    write(args.output / 'search.json', dict(groups=groups, ranking=candidates))
    if not candidates:
        raise RuntimeError('Every model group failed; inspect search.json')
    winner = candidates[0]
    write(args.output / 'selected_before_later_evaluation.json', winner)
    years = range(int(spec['evaluation_start'][:4]), int(spec['evaluation_stop'][:4]) + 1)
    probabilities, labels, fits = forecast(FRAME, winner['horizon'], winner['model'], years,
                                           spec['fee_rate'], spec['slippage_rate'], spec['weekly_target'],
                                           spec['random_seed'], winner['feature_family'])
    report, weeks, trades, daily = simulate_config(
        probabilities, winner['horizon'], winner['threshold'], spec['evaluation_start'], spec['evaluation_stop'])
    dates = FRAME['date'].to_numpy().astype('datetime64[D]')
    selected = dates >= np.datetime64(spec['evaluation_start'])
    selected &= dates < np.datetime64(spec['evaluation_stop'])
    selected_indexes = np.flatnonzero(selected)
    hold = np.full(len(FRAME), np.nan)
    hold[selected_indexes[0] - 1] = 1.
    hold_report, _, _, _ = simulate_config(
        hold, len(selected_indexes) - 1, .5, spec['evaluation_start'], spec['evaluation_stop'])
    report['buy_and_hold_reference'] = hold_report
    report['cash_reference_weekly_return'] = 0.
    dates = FRAME['date'].to_numpy().astype('datetime64[D]')
    evaluate = ((dates >= np.datetime64(spec['evaluation_start']))
                & (dates < np.datetime64(spec['evaluation_stop'])) & np.isfinite(labels)
                & np.isfinite(probabilities))
    confidence_bins = []
    for low, high in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
        mask = evaluate & (probabilities >= low) & (probabilities < high)
        confidence_bins.append(dict(lower=low, upper=high, observations=int(mask.sum()),
                                    average_probability=float(probabilities[mask].mean()) if mask.any() else None,
                                    observed_target_frequency=float(labels[mask].mean()) if mask.any() else None))
    # Four-week moving-block bootstrap retains short runs of good/bad weeks.
    weekly = np.array([w['return_on_allocation'] for w in weeks])
    bootstrap = []
    rng = np.random.default_rng(spec['random_seed'])
    for _ in range(2000):
        starts = rng.integers(0, len(weekly), size=int(np.ceil(len(weekly) / 4)))
        sample = np.concatenate([weekly[(s + np.arange(4)) % len(weekly)] for s in starts])[:len(weekly)]
        bootstrap.append(float(sample.mean()))
    report['weekly_mean_95pct_block_bootstrap_interval'] = np.quantile(bootstrap, [.025, .975]).tolist()
    report['search_candidate_met_activity_requirement'] = winner['score'] > -1e6
    report['observed_mean_meets_weekly_target'] = report['mean_weekly_return'] >= spec['weekly_target']
    report['confidence_bins'] = confidence_bins
    report['prediction_brier_score'] = float(np.mean((probabilities[evaluate] - labels[evaluate])**2))
    for name, value in [('evaluation', report), ('weekly', weeks), ('trades', trades), ('daily', daily),
                        ('fit_audit', fits)]:
        write(args.output / f'{name}.json', value)
    predictions = FRAME.select('date').with_columns(
        pl.Series('probability', probabilities), pl.Series('target_label', labels))
    predictions.write_parquet(args.output / 'predictions.parquet')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
