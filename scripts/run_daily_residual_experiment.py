#!/usr/bin/env python
"""Fixed residual-shock reversal and matched opportunity-date controls."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

for key in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from fast_trade.ml.daily_residual_events import build_residual_events  # noqa: E402
from fast_trade.ml.weekly_portfolio import (  # noqa: E402
    block_mean_interval, build_panel, prediction_scores, qualification, simulate_opportunities,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def policies(panel, events):
    def matrix(column):
        return prediction_scores(panel, events.select('date', 'asset', pl.col(column).alias('predicted_net_return')))
    residual = matrix('entry_score')
    raw_z = matrix('raw_return_z')
    volume = matrix('volume_pass') == 1
    residual_exit = matrix('exit_signal') == 1
    raw_exit = raw_z >= 0
    dates_with_residual = np.isfinite(residual).any(axis=1)
    matched_raw = np.where(dates_with_residual[:, None] & volume, -raw_z, np.nan)
    # Matched control ranks any available raw shock on primary opportunity days.
    matched_raw = np.where(np.isfinite(matched_raw), matched_raw, np.nan)
    raw_independent = np.where((raw_z <= -2) & volume, -raw_z, np.nan)
    btc_event = np.full_like(residual, np.nan)
    btc_event[dates_with_residual, panel.assets.index('BTC')] = 1.
    return [
        ('residual_reversal_primary', residual, 2., residual_exit),
        ('raw_reversal_matched_opportunity_dates', matched_raw, -1e9, raw_exit),
        ('raw_reversal_independent_events', raw_independent, 2., raw_exit),
        ('btc_on_residual_opportunity_dates', btc_event, .5, None),
        ('cash', np.full_like(residual, np.nan), .5, None),
    ]


def freeze(input_run, out):
    out.mkdir(parents=True, exist_ok=False)
    original = json.loads((input_run / 'manifest.json').read_text())
    if sha(input_run / 'manifest.json') != (input_run / 'manifest.sha256').read_text().strip():
        raise ValueError('Source run manifest changed')
    (out / 'inputs').mkdir()
    for asset, info in original['inputs'].items():
        path = input_run / info['path']
        if sha(path) != info['sha256']:
            raise ValueError('Source input changed')
        shutil.copyfile(path, out / info['path'])
    snapshot = out / 'source_snapshot'
    shutil.copytree(ROOT / 'fast_trade', snapshot / 'fast_trade', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    runner = snapshot / 'scripts' / Path(__file__).name
    shutil.copyfile(__file__, runner)
    spec = dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), deadline_utc=original['spec']['deadline_utc'],
        inputs=original['inputs'], original_input_run=str(input_run),
        source_pins={str(p.relative_to(out)): sha(p) for p in sorted(snapshot.rglob('*.py'))},
        primary='residual_reversal_primary', lookback_days=60, volume_window_days=20,
        threshold_z=2., maximum_holding_days=3, fee_rate=.009, slippage_rate=.0002,
        capital_usd=1500., minimum_trade_usd=1000., weekly_target=.02, maximum_drawdown=.20,
        minimum_trades=60, minimum_weeks=104, minimum_exposure=.10,
        search=['2020-01-01', '2023-01-01'], evaluation=['2023-01-01', '2026-10-24'],
        controls=['raw_reversal_matched_opportunity_dates', 'raw_reversal_independent_events',
                  'btc_on_residual_opportunity_dates', 'cash'],
        fee_scenarios=[.009, .005, .012, 0.],
        selection='None: primary mechanism and four controls are fixed before scoring; no tuning.',
        falsifier='Reject incremental residual mechanism if it fails the matched raw-reversal control, '
                  'profits concentrate in one asset/year, or no net positive return survives costs.',
        execution='Scores and exit flags known at daily close; execute next open; capped three-day hold. '
                  'Next-open prints idealized; extra full-day signal delay sensitivity supplied.',
        cost_scenarios='Full funded-path resimulations. Fee zero still retains 2bp per-side slippage. '
                       'Lower fees do not imply maker fills or verified account rates.',
        historical_scope='Already inspected market history. New retrospective hypothesis, not independent holdout.',
        score_interpretation='Signal extremeness, never a probability or expected realized profit.',
    )
    write(out / 'manifest.json', spec)
    (out / 'manifest.sha256').write_text(sha(out / 'manifest.json') + '\n')
    return runner


def run(out):
    if sha(out / 'manifest.json') != (out / 'manifest.sha256').read_text().strip():
        raise ValueError('Frozen manifest changed')
    spec = json.loads((out / 'manifest.json').read_text())
    if datetime.now(timezone.utc) >= datetime.fromisoformat(spec['deadline_utc'].replace('Z', '+00:00')):
        raise TimeoutError('Campaign deadline expired')
    for path, digest in spec['source_pins'].items():
        if sha(out / path) != digest:
            raise ValueError('Frozen source changed')
    frames = {}
    for asset, info in spec['inputs'].items():
        path = out / info['path']
        if sha(path) != info['sha256']:
            raise ValueError('Frozen input changed')
        frames[asset] = pl.read_parquet(path)
    panel = build_panel(frames)
    events = build_residual_events(frames, spec['lookback_days'], spec['volume_window_days'], spec['threshold_z'])
    events.write_parquet(out / 'events.parquet')
    results = []
    for name, scores, threshold, exits in policies(panel, events):
        for phase in ('search', 'evaluation'):
            for fee in spec['fee_scenarios']:
                report, weeks, trades, daily = simulate_opportunities(
                    panel, scores, spec['maximum_holding_days'], threshold, *spec[phase],
                    capital=spec['capital_usd'], minimum_trade=spec['minimum_trade_usd'],
                    fee=fee, slippage=spec['slippage_rate'], exit_signals=exits)
                report['qualification'] = qualification(
                    report, spec['weekly_target'], spec['maximum_drawdown'], spec['minimum_trades'],
                    spec['minimum_weeks'], spec['minimum_exposure'])
                report['weekly_mean_descriptive_95pct_interval'] = block_mean_interval(
                    [w['return_on_allocation'] for w in weeks])
                row = dict(policy=name, phase=phase, fee_rate=fee, metrics=report)
                results.append(row)
                if fee == spec['fee_rate']:
                    folder = out / name / phase
                    folder.mkdir(parents=True, exist_ok=True)
                    for label, data in [('weekly', weeks), ('trades', trades), ('daily', daily)]:
                        write(folder / f'{label}.json', data)
        delayed_scores = np.full_like(scores, np.nan)
        delayed_scores[1:] = scores[:-1]
        delayed_exits = None if exits is None else np.vstack([np.zeros((1, exits.shape[1]), bool), exits[:-1]])
        delay_report, _, _, _ = simulate_opportunities(
            panel, delayed_scores, spec['maximum_holding_days'], threshold, *spec['evaluation'],
            capital=spec['capital_usd'], minimum_trade=spec['minimum_trade_usd'],
            fee=spec['fee_rate'], slippage=spec['slippage_rate'], exit_signals=delayed_exits)
        results.append(dict(policy=name, phase='evaluation_one_day_signal_delay',
                            fee_rate=spec['fee_rate'], metrics=delay_report))
    write(out / 'results.json', results)
    write(out / 'completion.json', dict(status='completed', finished_at_utc=datetime.now(timezone.utc).isoformat(),
                                        policy_count=5, results=len(results), selection='none'))
    print(json.dumps([r for r in results if r['phase'] == 'evaluation' and r['fee_rate'] == .009], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.run:
        run(args.run.resolve())
    elif args.input_run and args.output:
        out = args.output.resolve()
        runner = freeze(args.input_run.resolve(), out)
        os.execv(sys.executable, [sys.executable, str(runner), '--run', str(out)])
    else:
        parser.error('Require --input-run and --output, or --run')


if __name__ == '__main__':
    main()
