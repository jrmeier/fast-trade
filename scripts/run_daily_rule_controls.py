#!/usr/bin/env python
"""Compare fixed causal daily recipes across local assets under identical accounting."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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

import yaml  # noqa: E402

from fast_trade.paths import archive_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_trade.ml.daily_forecast import simulate, weekly_score  # noqa: E402

BANKS = {}
SPEC = None


def initialize(spec):
    global SPEC
    SPEC = spec
    for symbol, path in spec['sources'].items():
        with open(path, 'rb') as stream:
            BANKS[symbol] = pickle.load(stream)['bank']


def evaluate(task, later=False, fee=None):
    symbol, expert, horizon = task
    bank = BANKS[symbol]
    start = SPEC['evaluation_start'] if later else SPEC['search_start']
    stop = SPEC['evaluation_stop'] if later else SPEC['search_stop']
    report, weeks, trades, _ = simulate(
        bank.frame, bank.targets[expert].astype(float), horizon, .5, start, stop,
        capital=SPEC['capital_usd'], minimum_trade=SPEC['minimum_trade_usd'],
        fee=SPEC['fee_rate'] if fee is None else fee, slippage=SPEC['slippage_rate'],
        weekly_target=SPEC['weekly_target'])
    report['mean_trade_probability'] = None
    row = dict(asset=symbol, expert=expert, recipe=bank.names[expert], family=bank.families[expert],
               horizon=horizon, confidence_kind='Deterministic control; no probability forecast',
               score=weekly_score(report, SPEC['weekly_target'], SPEC['minimum_search_trades']), metrics=report)
    return row, weeks, trades


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'research/campaigns/daily_forecast_example.yml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = yaml.safe_load(args.config.read_text())
    spec['sources'] = {}
    for symbol in ('BTC', 'ETH', 'LTC', 'BCH', 'ETC', 'LINK', 'XLM'):
        parent = archive_root() / 'reports/regime_router_20261024'
        if symbol not in ('BTC', 'ETH', 'LTC'):
            parent /= 'asset_transfer'
        source = parent / 'cache' / f'{symbol}_bank.pickle'
        if not source.exists():
            raise FileNotFoundError(source)
        spec['sources'][symbol] = str(source)
    spec['source_hashes'] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                             for p in spec['sources'].values()}
    spec['code_hashes'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), ROOT / 'fast_trade/ml/daily_forecast.py',
                                     ROOT / 'fast_trade/ml/regime_experts.py')}
    spec['lower_fee_diagnostic'] = .0012
    (args.output / 'experiment.yml').write_text(yaml.safe_dump(spec, sort_keys=False))
    initialize(spec)
    tasks = [(symbol, expert, horizon) for symbol, bank in BANKS.items()
             for expert in range(2, len(bank.names)) for horizon in spec['horizons_days']]
    ranking = []
    with ProcessPoolExecutor(max_workers=spec['workers'], mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(spec,)) as pool:
        futures = [pool.submit(evaluate, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            row, _, _ = future.result()
            ranking.append(row)
            if count % 100 == 0 or count == len(tasks):
                print(f'Controls {count}/{len(tasks)}', flush=True)
    ranking.sort(key=lambda row: (-row['score'], row['asset'], row['recipe'], row['horizon']))
    write(args.output / 'search.json', ranking)
    selected = []
    for row in ranking:
        if row['family'] not in {x['family'] for x in selected}:
            selected.append(row)
    write(args.output / 'selected_before_later_evaluation.json', selected)
    outcomes = []
    for row in selected:
        task = row['asset'], row['expert'], row['horizon']
        result, weeks, trades = evaluate(task, later=True)
        lower, _, _ = evaluate(task, later=True, fee=spec['lower_fee_diagnostic'])
        result['lower_fee_diagnostic'] = lower['metrics']
        name = f"{row['asset']}_{row['recipe']}_{row['horizon']}"
        write(args.output / f'{name}_weekly.json', weeks)
        write(args.output / f'{name}_trades.json', trades)
        outcomes.append(result)
    write(args.output / 'evaluation.json', outcomes)
    print(json.dumps(outcomes, indent=2), flush=True)


if __name__ == '__main__':
    main()
