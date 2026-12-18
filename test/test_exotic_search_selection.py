"""Guard frozen selection against bull exposure and post-selection rule tweaks."""
import importlib.util
from pathlib import Path

import polars as pl


spec = importlib.util.spec_from_file_location('exotic_runner', Path(__file__).parents[1] / 'scripts/run_exotic_search.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_training_filters_require_consistency_and_completed_round_trips():
    rows = []
    for ident in range(5):
        row = {'rule_id': ident}
        for i in range(3):
            row.update({f't{i}_completed_trades': 4, f't{i}_max_drawdown_pct': 20., f't{i}_bankrupt': False,
                        f't{i}_return_pct': 10., f't{i}_adjusted_log_excess': 2., f't{i}_exposure_pct': 40.})
        rows.append(row)
    rows[1]['t0_completed_trades'] = 1
    rows[2]['t0_completed_trades'] = 2  # total below 12 even though per-year minimum passes
    rows[3]['t1_adjusted_log_excess'] = rows[3]['t2_adjusted_log_excess'] = -1.
    rows[4]['t1_return_pct'] = rows[4]['t2_return_pct'] = -1.
    selection = {'training_min_completed_each_year': 2, 'training_min_completed_total': 12,
                 'training_max_drawdown_pct': 50, 'training_min_positive_return_years': 2,
                 'training_min_positive_adjusted_excess_years': 2, 'training_exposure_mean_range': [.02, .95]}
    assert runner.eligible_training(pl.DataFrame(rows), selection)['rule_id'].to_list() == [0]


def test_validation_requires_both_years_and_keeps_zero_return_out():
    rows = []
    for ident in range(4):
        row = {'rule_id': ident}
        for i in range(2):
            row.update({f'v{i}_completed_trades': 4, f'v{i}_max_drawdown_pct': 20., f'v{i}_bankrupt': False,
                        f'v{i}_return_pct': 10., f'v{i}_adjusted_log_excess': 2.})
        rows.append(row)
    rows[1]['v1_adjusted_log_excess'] = -.01
    rows[2]['v0_return_pct'] = 0.
    rows[3]['v1_completed_trades'] = 3
    selection = {'validation_max_drawdown_pct': 45, 'validation_min_completed_total': 8}
    assert runner.eligible_validation(pl.DataFrame(rows), selection)['rule_id'].to_list() == [0]


def test_diversity_caps_actual_transformer_sets_not_period_variants():
    # Indices0and2 are distinct periods of SMA,1and3 distinct periods of RSI.
    metadata = pl.DataFrame({'transformer': ['SMA', 'RSI', 'SMA', 'RSI', 'MFI']})
    rules = pl.DataFrame({'rule_id': [10, 20, 30], 'e0_feature': [0, 2, 0], 'e1_feature': [1, 3, 4],
                          'e2_feature': [-1] * 3, 'e3_feature': [-1] * 3})
    scores = pl.DataFrame({'rule_id': [30, 20, 10], 'score': [7., 9., 10.]})
    chosen = runner.diverse(scores, rules, metadata, 'score', 20, 1)
    assert chosen['rule_id'].to_list() == [10, 30]
