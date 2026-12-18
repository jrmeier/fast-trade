"""Frozen capacity sensitivity of every candidate in specified historical shortlists.

No forecasts are fitted and no candidate is selected using this replay. More
simultaneous tickets use more account capital; the dollar target stays explicit.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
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
import yaml  # noqa: E402

from fast_trade.ml.weekly_portfolio import (  # noqa: E402
    block_mean_interval, build_panel, prediction_scores, simulate_opportunities,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def deadline(spec):
    if datetime.now(timezone.utc) >= datetime.fromisoformat(spec['deadline_utc'].replace('Z', '+00:00')):
        raise TimeoutError('Research deadline expired; retained completed artifacts')


def environment():
    return dict(python=sys.version, numpy=np.__version__, polars=pl.__version__, pyyaml=yaml.__version__)


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for folder in ('originals', 'source_snapshot')
            for p in sorted((root / folder).rglob('*')) if p.is_file()}


def freeze(config, output):
    spec = yaml.safe_load(config.read_text())
    deadline(spec)
    if (spec['initial_cash_usd'] != 5000 or spec['trade_cap_usd'] != 1500
            or spec['target_calendar_week_usd'] != 30 or spec['minimum_trade_usd'] != 1000
            or spec['max_positions'] != [1, 3] or spec['delays_days'] != [0, 1]
            or spec['fee_rates'] != [.009, .005, .012]):
        raise ValueError('Require the declared fixed user contract and capacity comparisons')
    runs = spec['source_runs']
    if not runs or len(runs) != len(set(runs)) or any(Path(n).name != n for n in runs):
        raise ValueError('Require unique simple run labels')
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for label, source in runs.items():
        deadline(spec)
        run = Path(source).resolve()
        original = json.loads((run / 'manifest.json').read_text())
        if sha(run / 'manifest.json') != (run / 'manifest.sha256').read_text().strip():
            raise ValueError('Original manifest changed')
        if original['spec']['deadline_utc'] != spec['deadline_utc']:
            raise ValueError('Source deadline differs')
        selection = json.loads((run / 'selection_before_evaluation.json').read_text())
        paths = ['manifest.json', 'manifest.sha256', 'selection_before_evaluation.json']
        for info in original['inputs'].values():
            if sha(run / info['path']) != info['sha256']:
                raise ValueError('Original market input changed')
            paths.append(info['path'])
        identities = [c['id'] for c in selection['selected']]
        if not identities or len(set(identities)) != len(identities):
            raise ValueError('Empty or duplicate selected candidates')
        for candidate in selection['selected']:
            prefix = f"evaluation/{candidate['id']}"
            result = json.loads((run / prefix / 'result.json').read_text())
            if result['status'] != 'completed' or result['candidate'] != candidate:
                raise ValueError('Original candidate mismatch or incomplete evaluation')
            paths.append(f'{prefix}/result.json')
            for name in ('predictions.parquet', 'daily.json', 'trades.json'):
                if sha(run / prefix / name) != result['artifacts'][name]:
                    raise ValueError('Original evaluation artifact changed')
                paths.append(f'{prefix}/{name}')
        for relative in paths:
            dest = output / 'originals' / label / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run / relative, dest)
            if sha(dest) != sha(run / relative):
                raise ValueError('Source changed while copying')
        sources[label] = dict(path=str(run), candidates=identities)
    snapshot = output / 'source_snapshot'
    shutil.copytree(ROOT / 'fast_trade', snapshot / 'fast_trade',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    shutil.copyfile(__file__, snapshot / 'scripts' / Path(__file__).name)
    shutil.copyfile(config, output / 'experiment.yml')
    deadline(spec)
    manifest = dict(spec=spec, sources=sources, environment=environment(), pins=inventory(output),
                    config_sha256=sha(output / 'experiment.yml'),
                    frozen_at_utc=datetime.now(timezone.utc).isoformat())
    write(output / 'manifest.json', manifest)
    (output / 'manifest.sha256').write_text(sha(output / 'manifest.json') + '\n')
    return snapshot / 'scripts' / Path(__file__).name


def close(actual, expected, label):
    if not np.isclose(actual, expected, rtol=1e-10, atol=1e-7):
        raise ValueError(f'Independent funded ledger disagrees: {label}')


def audit(panel, daily, trades, spec, fee, max_positions):
    """Revalue from trusted prices and reconstruct exit-before-entry cash flows."""
    if not daily:
        raise ValueError('Empty daily ledger')
    days = np.array([r['date'] for r in daily], dtype='datetime64[D]')
    if not np.all(np.diff(days) == np.timedelta64(1, 'D')):
        raise ValueError('Nondense daily ledger')
    asset_index = {a: i for i, a in enumerate(panel.assets)}
    entries, exits = {}, {}
    for index, trade in enumerate(trades):
        entry, exit_day = np.datetime64(trade['entry_date']), np.datetime64(trade['exit_date'])
        budget, quantity = trade['budget_usd'], trade['quantity']
        if (not days[0] <= entry < exit_day <= days[-1] or trade['asset'] not in asset_index
                or not spec['minimum_trade_usd'] <= budget <= spec['trade_cap_usd']
                or int((exit_day - entry) / np.timedelta64(1, 'D')) != trade['holding_days']
                or np.datetime64(trade['decision_date']) != entry - np.timedelta64(1, 'D')):
            raise ValueError('Invalid trade dates, symbol or funded budget')
        a = asset_index[trade['asset']]
        first, last = (int((d - panel.dates[0]) / np.timedelta64(1, 'D')) for d in (entry, exit_day))
        buy = panel.opens[first, a] * (1 + spec['slippage_rate'])
        sell = panel.opens[last, a] * (1 - spec['slippage_rate'])
        close(trade['entry_fill_price'], buy, 'entry fill')
        close(trade['exit_fill_price'], sell, 'exit fill')
        close(quantity, budget / (buy * (1 + fee)), 'quantity')
        close(trade['net_pnl_usd'], quantity * sell * (1 - fee) - budget, 'trade PnL')
        close(trade['net_return'], trade['net_pnl_usd'] / budget, 'trade return')
        close(trade['fees_usd'], quantity * (buy + sell) * fee, 'fees')
        entries.setdefault(str(entry), []).append(index)
        exits.setdefault(str(exit_day), []).append(index)
    cash, active, maximum = spec['initial_cash_usd'], {}, 0
    for row, day in zip(daily, days):
        for index in exits.get(str(day), []):
            trade = active.pop(index)
            cash += trade['budget_usd'] + trade['net_pnl_usd']
        ordered = sorted(entries.get(str(day), []), key=lambda n: (-trades[n]['prediction'], trades[n]['asset']))
        for index in ordered:
            trade = trades[index]
            if trade['asset'] in {t['asset'] for t in active.values()} or len(active) >= max_positions:
                raise ValueError('Duplicate active asset or capacity exceeded')
            close(trade['budget_usd'], min(spec['trade_cap_usd'], cash), 'funded entry budget')
            cash -= trade['budget_usd']
            if cash < -1e-7:
                raise ValueError('Spent unavailable cash')
            active[index] = trade
        maximum = max(maximum, len(active))
        price_index = int((day - panel.dates[0]) / np.timedelta64(1, 'D'))
        gross = sum(t['quantity'] * panel.closes[price_index, asset_index[t['asset']]] for t in active.values())
        cost = sum(t['budget_usd'] for t in active.values())
        close(row['cash_usd'], cash, 'daily cash')
        close(row['position_cost_usd'], cost, 'daily exposure')
        close(row['position_market_value_usd'], gross, 'daily gross market value')
        close(row['gross_equity_usd'], cash + gross, 'daily gross equity')
        close(row['equity_usd'], cash + gross * (1 - fee) * (1 - spec['slippage_rate']), 'daily net equity')
    if active:
        raise ValueError('Final open positions')
    pnl = sum(t['net_pnl_usd'] for t in trades)
    close(cash - spec['initial_cash_usd'], pnl, 'final PnL')
    profits = sorted((t['net_pnl_usd'] for t in trades if t['net_pnl_usd'] > 0), reverse=True)
    return dict(status='passed', maximum_simultaneous_positions=maximum,
                reconstruction='Independent fills, quantities, fees, cash, exposure and daily liquidation marks',
                removal_diagnostic=[dict(positive_trades_removed=min(n, len(profits)),
                                         pnl_remaining_usd=pnl - sum(profits[:n])) for n in (1, 2, 5)],
                removal_note='Hindsight arithmetic subtraction only, not a funded counterfactual')


def replay(output):
    frozen = output / 'source_snapshot/scripts' / Path(__file__).name
    if Path(__file__).resolve() != frozen:
        os.execv(sys.executable, [sys.executable, '-I', '-B', str(frozen), '--replay', str(output)])
    if sha(output / 'manifest.json') != (output / 'manifest.sha256').read_text().strip():
        raise ValueError('Replay manifest changed')
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['environment'] != environment() or manifest['pins'] != inventory(output):
        raise ValueError('Frozen dependencies, sources or inputs changed')
    if sha(output / 'experiment.yml') != manifest['config_sha256']:
        raise ValueError('Frozen YAML changed')
    spec = manifest['spec']
    deadline(spec)
    with (output / 'started.json').open('x') as stream:
        json.dump(dict(started_at_utc=datetime.now(timezone.utc).isoformat()), stream)
    from fast_trade.ml.multi_ticket_portfolio import simulate_multi_ticket
    results = []
    for label in manifest['sources']:
        original = output / 'originals' / label
        source = json.loads((original / 'manifest.json').read_text())
        selection_path = original / 'selection_before_evaluation.json'
        selection = json.loads(selection_path.read_text())['selected']
        panel = build_panel({a: pl.read_parquet(original / info['path'])
                             for a, info in source['inputs'].items()})
        window = [source['spec'][k] for k in ('evaluation_start', 'evaluation_stop')]
        for candidate in selection:
            deadline(spec)
            folder = original / 'evaluation' / candidate['id']
            baseline = json.loads((folder / 'result.json').read_text())
            scores = prediction_scores(panel, pl.read_parquet(folder / 'predictions.parquet'))
            common = dict(capital=spec['trade_cap_usd'], minimum_trade=spec['minimum_trade_usd'],
                          slippage=spec['slippage_rate'], weekly_target=.02,
                          close_stop=candidate['exit_rule']['close_stop'],
                          close_take=candidate['exit_rule']['close_take'])
            args = (panel, scores, candidate['model_config']['horizon_days'], candidate['threshold'], *window)
            original_result = simulate_opportunities(*args, **common, fee=source['spec']['fee_rate'],
                                                     initial_cash=source['spec'].get('initial_cash_usd', 1500))
            if original_result[2] != json.loads((folder / 'trades.json').read_text()):
                raise ValueError('Original frozen one-position ledger failed exact reproduction')
            for key in ('mean_weekly_return', 'total_net_pnl_usd', 'max_marked_drawdown'):
                close(original_result[0][key], baseline['evaluation'][key], 'original metric ' + key)
            for maximum, delay, fee in itertools.product(spec['max_positions'], spec['delays_days'], spec['fee_rates']):
                deadline(spec)
                shifted = scores
                if delay:
                    shifted = np.full_like(scores, np.nan)
                    shifted[delay:] = scores[:-delay]
                args = (panel, shifted, candidate['model_config']['horizon_days'], candidate['threshold'], *window)
                result = simulate_multi_ticket(*args, **common, initial_cash=spec['initial_cash_usd'],
                                               fee=fee, max_positions=maximum)
                report, weeks, trades, daily = result
                if maximum == 1:
                    reference = simulate_opportunities(*args, **common, initial_cash=spec['initial_cash_usd'], fee=fee)
                    original_weeks = [{k: week[k] for k in control} for week, control in zip(weeks, reference[1])]
                    if trades != reference[2] or original_weeks != reference[1] or len(weeks) != len(reference[1]):
                        raise ValueError('One-position capacity control failed exact reproduction')
                check = audit(panel, daily, trades, spec, fee, maximum)
                weekly_usd = [w['net_pnl_usd'] for w in weeks]
                interval = block_mean_interval(weekly_usd, seed=spec['random_seed'])
                identity = f'{label}_{candidate["id"]}_n{maximum}_d{delay}_fee{int(fee * 10000)}'
                detail = dict(id=identity, candidate=candidate, max_positions=maximum, delay_days=delay, fee_rate=fee,
                              metrics=report, weekly=weeks, trades=trades, daily=daily, audit=check,
                              mean_weekly_usd_descriptive_interval=interval)
                write(output / (identity + '.json'), detail)
                deadline(spec)
                results.append(dict(id=identity, source_run=label, candidate_id=candidate['id'],
                                    model=candidate['model_config']['model'],
                                    features=candidate['model_config'].get('feature_set', 'price'),
                                    max_positions=maximum, delay_days=delay, fee_rate=fee, metrics=report,
                                    audit=check, mean_weekly_usd_descriptive_interval=interval,
                                    detail_sha256=sha(output / (identity + '.json'))))
                write(output / 'progress.json', dict(finished=len(results), last=identity))
    deadline(spec)
    write(output / 'results.json', results)
    deadline(spec)
    write(output / 'completion.json', dict(status='completed', trials=len(results),
                                           finished_at_utc=datetime.now(timezone.utc).isoformat(),
                                           interpretation=spec['interpretation']))
    print(json.dumps(dict(status='completed', trials=len(results))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    if args.replay:
        replay(args.replay.resolve())
    elif args.config and args.output:
        target = args.output.resolve()
        runner = freeze(args.config.resolve(), target)
        os.execv(sys.executable, [sys.executable, '-I', '-B', str(runner), '--replay', str(target)])
    else:
        parser.error('Require --config and --output, or --replay')
