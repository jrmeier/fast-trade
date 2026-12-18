"""Local tuning preserves the frozen rule and prefers stable parameter regions."""
import importlib.util
from pathlib import Path

import polars as pl
import pytest

from fast_trade.ml.exotic_search import RULE_SCHEMA


spec = importlib.util.spec_from_file_location('candidate_tuner', Path(__file__).parents[1] / 'scripts/tune_exotic_candidate.py')
tuner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuner)


def original():
    row = {k: 0 if dtype != pl.Float64 else 0. for k, dtype in RULE_SCHEMA.items()}
    for i in range(4):
        row.update({f'e{i}_feature': i, f'e{i}_level': 3})
    row.update(x0_feature=1, x1_feature=2, gate_feature=0, entry_votes=2, exit_votes=2,
               stop_loss=.03, take_profit=.4, max_holding=56, cooldown=14)
    return row


def test_variants_preserve_exact_original_and_unique_risk_grid():
    base = original()
    variants = tuner.make_variants(base)
    assert variants.row(0, named=True)['rule_id'] == 0
    assert variants.row(0, named=True)['family'] == 'baseline'
    assert variants.select(list(RULE_SCHEMA)).row(0, named=True) == base
    assert variants.select(list(RULE_SCHEMA)).n_unique() == len(variants)
    risks = variants.filter(pl.col('family').is_in(['baseline', 'risk_grid']))
    assert len(risks) == 1728
    for row in variants.filter(pl.col('family') == 'entry_ablation').iter_rows(named=True):
        ids = [row[f'e{i}_feature'] for i in range(4)]
        active = [feature for feature in ids if feature >= 0]
        assert len(active) in (2, 3) and len(set(active)) == len(active)
        assert active == sorted(active) and ids == active + [-1] * (4 - len(active))
        assert row['entry_votes'] == 2
        assert all(row[f'e{i}_op'] == row[f'e{i}_level'] == 0 for i in range(len(active), 4))


def test_lower_quartile_neighborhood_rejects_an_isolated_score_spike():
    variants = tuner.make_variants(original())
    risks = variants.filter(pl.col('family').is_in(['baseline', 'risk_grid']))
    scores = []
    for row in risks.iter_rows(named=True):
        value = 10. if row['stop_loss'] >= .04 and row['take_profit'] >= .4 else 0.
        scores.append({'rule_id': row['rule_id'], 'calibration_score': 1000. if row['rule_id'] == 0 else value,
                       'eligible': True})
    table = pl.DataFrame(scores).with_columns(pl.col('rule_id').cast(pl.UInt64))
    results = tuner.neighborhood_scores(table, variants).join(risks, on='rule_id')
    assert results.filter(pl.col('rule_id') == 0)['plateau_score'][0] == 0
    plateau = results.filter((pl.col('stop_loss') == .05) & (pl.col('take_profit') == .6))
    assert (plateau['plateau_score'] == 10).all()


def test_calibration_requires_annual_trades_and_majority_positive_years():
    rows = []
    for rule_id in range(4):
        for year in range(2017, 2022):
            rows.append({'rule_id': rule_id, 'year': year, 'adjusted_log_excess': 5., 'max_drawdown_pct': 20.,
                         'completed_trades': 3, 'return_pct': 10., 'bankrupt': False})
    rows[5]['completed_trades'] = 1
    rows[10]['max_drawdown_pct'] = 50.01
    for i in (15, 16, 17):
        rows[i]['adjusted_log_excess'] = -1
    scores = tuner.score_calibration(pl.DataFrame(rows)).sort('rule_id')
    assert scores['eligible'].to_list() == [True, False, False, False]
    assert scores['calibration_score'][0] == pytest.approx(4.25)
