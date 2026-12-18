#!/usr/bin/env python
"""Local risk sensitivity and entry ablations around a frozen composite rule.

All 2022–2026 observations were already examined in the parent experiment.
These are retrospective diagnostics, not a fresh out-of-sample alpha claim.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import yaml

from fast_trade.paths import archive_root
from fast_trade.ml.exotic_search import RULE_SCHEMA, build_feature_bank, evaluate_rules


RISK_GRID = {
    'stop_loss': [.01, .015, .02, .03, .04, .05, .06, .08],
    'take_profit': [.15, .25, .4, .6, .8, 1.2],
    'max_holding': [28, 42, 56, 70, 84, 112],
    'cooldown': [0, 3, 7, 14, 21, 28],
}
METRICS = ['return_pct', 'max_drawdown_pct', 'completed_trades', 'exposure_pct', 'final_equity', 'bankrupt']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_variants(original):
    """Exact unique grammar tuples; ID0 always preserves the original candidate."""
    base = {k: original[k] for k in RULE_SCHEMA}
    rows = [dict(base, family='baseline', variant_label='original')]
    for values in product(*RISK_GRID.values()):
        rows.append(dict(base, **dict(zip(RISK_GRID, values)), family='risk_grid', variant_label='risk_grid'))
    for keep_count in (3, 2):
        for keep in combinations(range(4), keep_count):
            row = dict(base)
            for slot in range(4):
                for field in ('feature', 'op', 'level'):
                    row[f'e{slot}_{field}'] = base[f'e{keep[slot]}_{field}'] if slot < keep_count else (
                        -1 if field == 'feature' else 0)
            rows.append(dict(row, family='entry_ablation', variant_label='keep_entry_' + '_'.join(map(str, keep))))
    rows.append(dict(base, gate_feature=-1, gate_op=0, gate_level=0,
                     family='gate_ablation', variant_label='remove_regime_gate'))
    for name, values in [('entry_votes', [1, 3, 4]), ('exit_votes', [1]),
                         ('stop_loss', [0.]), ('take_profit', [0.])]:
        for value in values:
            row = dict(base)
            row[name] = value
            rows.append(dict(row, family='logic_or_disabled_risk', variant_label=f'{name}={value}'))
    for prefix in ('e0', 'e1', 'e2', 'e3', 'x0', 'x1', 'gate'):
        for level in (base[f'{prefix}_level'] - 1, base[f'{prefix}_level'] + 1):
            if 0 <= level <= 6:
                row = dict(base)
                row[f'{prefix}_level'] = level
                rows.append(dict(row, family='threshold', variant_label=f'{prefix}_level_code={level}'))
    frame = pl.DataFrame(rows, schema={**RULE_SCHEMA, 'family': pl.String, 'variant_label': pl.String})
    unique = frame.unique(subset=list(RULE_SCHEMA), maintain_order=True)
    return unique.with_columns(pl.int_range(0, pl.len(), dtype=pl.UInt64).alias('rule_id')).select(
        'rule_id', *RULE_SCHEMA, 'family', 'variant_label')


def score_calibration(frame):
    """Same annual exposure-adjusted objective as discovery; use 2017–2021 only."""
    ids, scores, eligible = [], [], []
    for group in frame.partition_by('rule_id', maintain_order=True):
        excess = group['adjusted_log_excess'].to_numpy()
        dd = group['max_drawdown_pct'].to_numpy()
        ids.append(group['rule_id'][0])
        scores.append(float(np.median(excess) + .25 * excess.min() - .1 * dd.max() - .1 * excess.std()))
        eligible.append(len(group) == 5 and (group['completed_trades'] >= 2).all()
                        and group['completed_trades'].sum() >= 12 and (group['return_pct'] > 0).sum() >= 3
                        and (excess > 0).sum() >= 3 and dd.max() <= 50 and not group['bankrupt'].any())
    return pl.DataFrame({'rule_id': ids, 'calibration_score': scores, 'eligible': eligible},
                        schema={'rule_id': pl.UInt64, 'calibration_score': pl.Float64, 'eligible': pl.Boolean})


def neighborhood_scores(scores, rules):
    """Rank the lower quartile of self + adjacent single-axis risk settings."""
    eligible = rules.filter(pl.col('family').is_in(['baseline', 'risk_grid'])).join(scores, on='rule_id')
    lookup = {tuple(row[k] for k in RISK_GRID): row for row in eligible.iter_rows(named=True)}
    base = rules.row(0, named=True)
    rows = []
    for key, row in lookup.items():
        neighbors = [row]
        distance = 0
        for axis, name in enumerate(RISK_GRID):
            pos = RISK_GRID[name].index(key[axis])
            distance += abs(pos - RISK_GRID[name].index(base[name]))
            for step in (-1, 1):
                if 0 <= pos + step < len(RISK_GRID[name]):
                    adjacent = list(key)
                    adjacent[axis] = RISK_GRID[name][pos + step]
                    neighbors.append(lookup[tuple(adjacent)])
        fraction = sum(r['eligible'] for r in neighbors) / len(neighbors)
        values = [r['calibration_score'] if r['eligible'] else -1e6 for r in neighbors]
        rows.append({'rule_id': row['rule_id'], 'neighbor_count': len(neighbors),
                     'neighbor_eligible_fraction': fraction,
                     'plateau_score': float(np.quantile(values, .25)), 'distance_to_original': distance})
    return pl.DataFrame(rows, schema={'rule_id': pl.UInt64, 'neighbor_count': pl.Int64,
                                      'neighbor_eligible_fraction': pl.Float64, 'plateau_score': pl.Float64,
                                      'distance_to_original': pl.Int64}).join(scores, on='rule_id')


def gross_hold(bank, start, stop):
    frame = bank.frame.filter((pl.col('date') >= dt.datetime.fromisoformat(start))
                              & (pl.col('date') < dt.datetime.fromisoformat(stop)))
    return float(frame['close'][-1] / frame['open'][1])


def summarize_oat(rules, results):
    """Risk changes one at a time; retain every value, never only the best point."""
    base = rules.row(0, named=True)
    rows = []
    for name in RISK_GRID:
        other = [k for k in RISK_GRID if k != name]
        chosen = rules.filter(pl.col('family').is_in(['baseline', 'risk_grid'])
                              & pl.all_horizontal([pl.col(k) == base[k] for k in other]))
        for row in chosen.iter_rows(named=True):
            for result in results.filter(pl.col('rule_id') == row['rule_id']).iter_rows(named=True):
                rows.append(dict(result, parameter=name, value=row[name]))
    return pl.DataFrame(rows).sort('window', 'parameter', 'value')


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'plan.yml').exists():
        raise ValueError('Choose a new output directory; tuning plans/results are immutable')
    source_spec = yaml.safe_load((args.source / 'search_spec.yml').read_text())
    for path, expected in source_spec['artifacts'].items():
        if sha(path) != expected:
            raise ValueError(f'Original experiment changed: {path}')
    source_rules = pl.read_parquet(args.source / 'rules.parquet')
    original = source_rules.filter(pl.col('rule_id') == args.rule_id)
    if len(original) != 1:
        raise ValueError('Require one original rule')
    original = original.row(0, named=True)
    variants = make_variants(original)
    variants.write_parquet(args.out / 'variants.parquet')
    btc_source = [args.data / 'BTC-USD_daily.parquet', args.data / 'BTC-USD_confirmation_daily.parquet']
    transfer_source = {symbol: args.data / 'asset_transfer' / f'{symbol}-USD.parquet' for symbol in ['ETH', 'LTC']}
    plan = {'frozen_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'source_rule_id': args.rule_id,
            'original_rule': original, 'risk_grid': RISK_GRID, 'risk_grid_unique_count': 1728,
            'all_unique_variants': len(variants), 'fees': {'per_side': .006, 'slippage_per_fill': .0002},
            'calibration_years': [2017, 2018, 2019, 2020, 2021],
            'selection': 'BTC2017-2021 annual exposure-adjusted scores; require3positiveyears,3positiveexcessyears, '
                         '>=2trades/year,>=12total,DD<=50%. Rank 25thpercentile self+adjacent-risk neighbor scores; '
                         'eligible center and >=80%eligible neighbors; tie closest original then lowest rule_id.',
            'selected_variant_frozen_before_replay': True,
            'limitation': 'All2022-2026 prices and BTC/ETH/LTC performance were seen before designing this tuning. '
                          'These are retrospective stability checks. No untouched holdout remains.',
            'source_hashes': {str(p): sha(p) for p in [*btc_source, *transfer_source.values(),
                                                       args.source / 'rules.parquet', Path(__file__),
                                                       Path('fast_trade/ml/exotic_search.py'),
                                                       Path('fast_trade/ml/parameter_sweep.py')]}}
    (args.out / 'plan.yml').write_text(yaml.safe_dump(plan, sort_keys=False))
    started = time.perf_counter()
    banks = {'BTC': build_feature_bank(pl.concat([pl.read_parquet(p) for p in btc_source]))}
    for symbol, path in transfer_source.items():
        banks[symbol] = build_feature_bank(pl.read_parquet(path))
    calibration = []
    for year in plan['calibration_years']:
        start, stop = f'{year}-01-01', f'{year + 1}-01-01'
        result = evaluate_rules(banks['BTC'], variants, start, stop, .006, .0002, 512)
        result = result.select('rule_id', *METRICS).with_columns(
            pl.lit(year).alias('year'),
            (100 * (pl.col('final_equity').log() - pl.col('exposure_pct') / 100
                    * np.log(gross_hold(banks['BTC'], start, stop)))).alias('adjusted_log_excess'))
        calibration.append(result)
    calibration = pl.concat(calibration)
    calibration.write_parquet(args.out / 'calibration_annual.parquet')
    scores = neighborhood_scores(score_calibration(calibration), variants)
    scores.write_parquet(args.out / 'neighborhood_scores.parquet')
    ranked = scores.filter(pl.col('eligible') & (pl.col('neighbor_eligible_fraction') >= .8)).sort(
        ['plateau_score', 'distance_to_original', 'rule_id'], descending=[True, False, False])
    selected_id = int(ranked['rule_id'][0]) if len(ranked) else None
    selection = {'frozen_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'selected_variant_id': selected_id,
                 'selected_parameters': variants.filter(pl.col('rule_id') == selected_id).to_dicts()
                 if selected_id is not None else [], 'baseline_variant_id': 0,
                 'eligible_plateau_centers': len(ranked), 'plan_sha256': sha(args.out / 'plan.yml')}
    (args.out / 'frozen_selection.json').write_text(json.dumps(selection, indent=2))
    windows = [('BTC_first', 'BTC', '2022-01-01', '2024-10-08'),
               ('BTC_later', 'BTC', '2024-10-08', '2026-10-24'),
               ('BTC_continuous', 'BTC', '2022-01-01', '2026-10-24'),
               ('ETH_continuous', 'ETH', '2022-01-01', '2026-10-24'),
               ('LTC_continuous', 'LTC', '2022-01-01', '2026-10-24')]
    replay = []
    for label, symbol, start, stop in windows:
        result = evaluate_rules(banks[symbol], variants, start, stop, .006, .0002, 512).select('rule_id', *METRICS)
        replay.append(result.with_columns(pl.lit(label).alias('window')))
    replay = pl.concat(replay)
    replay.write_parquet(args.out / 'historical_replay.parquet')
    summarize_oat(variants, replay).write_csv(args.out / 'one_parameter_at_a_time.csv')
    focus_ids = [0] if selected_id is None else sorted(set([0, selected_id]))
    focus = replay.filter(pl.col('rule_id').is_in(focus_ids)).join(variants, on='rule_id')
    focus.write_csv(args.out / 'baseline_vs_provisional.csv')
    summary = {'variant_count': len(variants), 'risk_grid_variants': 1728, 'selected_variant_id': selected_id,
               'elapsed_seconds': time.perf_counter() - started, 'calibration_source': 'BTC2017-2021 only',
               'new_untouched_validation': False, 'original_risk': {k: original[k] for k in RISK_GRID},
               'provisional_risk': {k: selection['selected_parameters'][0][k] for k in RISK_GRID}
               if selected_id is not None else None,
               'original_neighborhood': scores.filter(pl.col('rule_id') == 0).to_dicts()[0],
               'provisional_neighborhood': scores.filter(pl.col('rule_id') == selected_id).to_dicts()
               if selected_id is not None else [],
               'focus_results': focus.select('rule_id', 'window', *METRICS).to_dicts()}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=archive_root() / "reports/exotic_decade_20261024")
    parser.add_argument('--data', type=Path, default=archive_root() / "benchmarks/exotic_decade_20261024")
    parser.add_argument('--out', type=Path, default=archive_root() / "reports/candidate_tuning_20261024")
    parser.add_argument('--rule-id', type=int, default=852774)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
