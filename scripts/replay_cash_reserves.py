"""Replay every frozen shortlist with fixed tickets and alternative initial cash.

This is a funding sensitivity, not a new strategy selection or account-size
recommendation. Additional reserves are present at inception; no deposits occur.
"""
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

from scripts.audit_deployed_returns import analyze_ledgers  # noqa: E402
from fast_trade.ml.weekly_portfolio import build_panel, prediction_scores, simulate_opportunities  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def freeze(run, output):
    output.mkdir(parents=True, exist_ok=False)
    original = json.loads((run / 'manifest.json').read_text())
    if sha(run / 'manifest.json') != (run / 'manifest.sha256').read_text().strip():
        raise ValueError('Original manifest changed')
    selection = json.loads((run / 'selection_before_evaluation.json').read_text())
    paths = ['manifest.json', 'selection_before_evaluation.json']
    paths.extend(info['path'] for info in original['inputs'].values())
    for info in original['inputs'].values():
        if sha(run / info['path']) != info['sha256']:
            raise ValueError('Original market input changed')
    for candidate in selection['selected']:
        prefix = f"evaluation/{candidate['id']}"
        result = json.loads((run / prefix / 'result.json').read_text())
        if result['status'] != 'completed' or result['candidate'] != candidate:
            raise ValueError('Frozen selected candidate mismatch or incomplete evaluation')
        paths.append(f'{prefix}/result.json')
        for name in ('predictions.parquet', 'daily.json', 'trades.json'):
            if sha(run / prefix / name) != result['artifacts'][name]:
                raise ValueError('Original evaluation artifact changed')
            paths.append(f'{prefix}/{name}')
    for relative in paths:
        dest = output / 'original' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / relative, dest)
    snapshot = output / 'source_snapshot'
    shutil.copytree(ROOT / 'fast_trade', snapshot / 'fast_trade',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    for filename in ('replay_cash_reserves.py', 'audit_deployed_returns.py'):
        shutil.copyfile(ROOT / 'scripts' / filename, snapshot / 'scripts' / filename)
    manifest = dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), deadline_utc=original['spec']['deadline_utc'],
        original_run=str(run), initial_cash_scenarios=[1500., 3000., 5000., 10000.],
        trade_cap_usd=1500., minimum_trade_usd=1000., fee_rate=.009, slippage_rate=.0002,
        original_pins={str(p.relative_to(output)): sha(p) for p in sorted((output / 'original').rglob('*'))
                       if p.is_file()},
        source_pins={str(p.relative_to(output)): sha(p) for p in sorted(snapshot.rglob('*.py'))},
        environment=dict(python=sys.version, numpy=np.__version__, polars=pl.__version__),
        interpretation='Same frozen forecasts and policies; no refit or selection. Cash reserves are hypothetical, '
                       'not user-confirmed. Larger reserves dilute account drawdown but do not improve per-trade edge. '
                       'All history was previously inspected. No strategy qualifies automatically from this diagnostic.')
    write(output / 'manifest.json', manifest)
    (output / 'manifest.sha256').write_text(sha(output / 'manifest.json') + '\n')
    return snapshot / 'scripts' / Path(__file__).name


def replay(output):
    if Path(__file__).resolve() != output / 'source_snapshot/scripts/replay_cash_reserves.py':
        command = [sys.executable, str(output / 'source_snapshot/scripts/replay_cash_reserves.py'),
                   '--replay', str(output)]
        os.execv(sys.executable, command)
    if (output / 'results.json').exists():
        raise ValueError('Refuse to overwrite completed results')
    if sha(output / 'manifest.json') != (output / 'manifest.sha256').read_text().strip():
        raise ValueError('Replay manifest changed')
    spec = json.loads((output / 'manifest.json').read_text())
    environment = dict(python=sys.version, numpy=np.__version__, polars=pl.__version__)
    if spec['environment'] != environment:
        raise ValueError('Replay dependency versions differ')
    for name, digest in {**spec['original_pins'], **spec['source_pins']}.items():
        if sha(output / name) != digest:
            raise ValueError(f'Frozen replay input/source changed: {name}')
    original = output / 'original'
    manifest = json.loads((original / 'manifest.json').read_text())
    selection = json.loads((original / 'selection_before_evaluation.json').read_text())
    panel = build_panel({asset: pl.read_parquet(original / info['path'])
                         for asset, info in manifest['inputs'].items()})
    window = [manifest['spec'][k] for k in ('evaluation_start', 'evaluation_stop')]
    results = []
    for candidate in selection['selected']:
        folder = original / 'evaluation' / candidate['id']
        baseline = json.loads((folder / 'result.json').read_text())
        scores = prediction_scores(panel, pl.read_parquet(folder / 'predictions.parquet'))
        for initial_cash in spec['initial_cash_scenarios']:
            if datetime.now(timezone.utc) >= datetime.fromisoformat(spec['deadline_utc'].replace('Z', '+00:00')):
                raise TimeoutError('Campaign deadline expired')
            report, weeks, trades, daily = simulate_opportunities(
                panel, scores, candidate['model_config']['horizon_days'], candidate['threshold'], *window,
                capital=spec['trade_cap_usd'], initial_cash=initial_cash, minimum_trade=spec['minimum_trade_usd'],
                fee=spec['fee_rate'], slippage=spec['slippage_rate'],
                close_stop=candidate['exit_rule']['close_stop'], close_take=candidate['exit_rule']['close_take'])
            if initial_cash == 1500:
                for name in ('total_net_pnl_usd', 'mean_weekly_return', 'max_marked_drawdown', 'completed_trades'):
                    if not np.isclose(report[name], baseline['evaluation'][name], rtol=1e-10, atol=1e-7):
                        raise ValueError(f'Default replay disagrees with original {name}')
                if trades != json.loads((folder / 'trades.json').read_text()):
                    raise ValueError('Default replay trade ledger changed')
            audit = analyze_ledgers(daily, trades, capital=1500, initial_cash=initial_cash)
            identifier = f"{candidate['id']}_cash{int(initial_cash)}"
            detail = dict(id=identifier, candidate=candidate, initial_cash_usd=initial_cash,
                          metrics=report, deployed_audit=audit, weekly=weeks, trades=trades, daily=daily)
            path = output / f'{identifier}.json'
            write(path, detail)
            results.append(dict(id=identifier, model=candidate['model_config']['model'],
                                initial_cash_usd=initial_cash, metrics=report,
                                deployed_return=audit['weekly_equivalent_deployed_return'],
                                block4_interval=audit['block_intervals'][1]['interval_95pct'],
                                detail_sha256=sha(path)))
    write(output / 'results.json', results)
    write(output / 'completion.json', dict(status='completed', scenarios=len(results),
                                           finished_at_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps([dict(model=r['model'], cash=r['initial_cash_usd'],
                           pnl=r['metrics']['total_net_pnl_usd'], trades=r['metrics']['completed_trades'],
                           deployed=r['deployed_return']) for r in results]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    if args.replay:
        replay(args.replay.resolve())
    elif args.run and args.output:
        target = args.output.resolve()
        runner = freeze(args.run.resolve(), target)
        os.execv(sys.executable, [sys.executable, str(runner), '--replay', str(target)])
    else:
        parser.error('Require --run and --output, or --replay')
