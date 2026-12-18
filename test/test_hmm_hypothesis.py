"""Chronology, entry-only control and independent financial attribution checks."""
from datetime import datetime, timedelta
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fast_trade.ml.exotic_search import FeatureBank, RULE_SCHEMA


spec = importlib.util.spec_from_file_location('hmm_runner', Path(__file__).parents[1] / 'scripts/run_hmm_hypothesis.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture_market():
    dates = [datetime(2022, 1, 1) + timedelta(days=i) for i in range(5)]
    prices = np.array([100., 120., 130., 100., 110.])
    frame = pl.DataFrame({'date': dates, 'open': prices, 'high': prices, 'low': prices, 'close': prices,
                          'volume': [1.] * 5, 'open_fillable': [True] * 5, 'close_fillable': [True] * 5})
    signals = np.array([1., 0., -1., 1., 0.])
    features = np.array([np.where(signals == 1, 1., -1.), np.ones(5),
                         np.where(signals == -1, 1., -1.), -np.ones(5)])
    metadata = pl.DataFrame({'feature_id': list(range(4)), 'category': ['trend', 'momentum', 'volatility', 'volume']})
    bank = FeatureBank(frame, frame['date'].to_numpy().astype('datetime64[us]').astype(np.int64), features, metadata)
    row = {k: 0. if dtype == pl.Float64 else 0 for k, dtype in RULE_SCHEMA.items()}
    row.update(e0_feature=0, e1_feature=1, e0_level=3, e1_level=3, e2_feature=-1, e3_feature=-1,
               x0_feature=2, x1_feature=3, x0_level=3, x1_level=3, entry_votes=2, exit_votes=1,
               gate_feature=-1, max_holding=365)
    rule = pl.DataFrame({'rule_id': [0], **{k: [v] for k, v in row.items()}},
                        schema={'rule_id': pl.UInt64, **RULE_SCHEMA})
    regimes = pl.DataFrame({'date': dates, 'p_high_vol': [.9, .1, .3, .2, .99], 'state': [2, 0, 1, 0, 2],
                            'hmm_entry_allowed': [False, True, True, True, False],
                            'simple_vol_entry_allowed': [True] * 5})
    return bank, rule, regimes


def test_quarters_use_prior_calendar_years_and_keep_partial_last_quarter():
    windows = list(runner.quarter_windows('2022-01-01', '2026-10-24'))
    assert len(windows) == 20
    assert windows[0] == (datetime(2019, 1, 1), datetime(2022, 1, 1), datetime(2022, 4, 1))
    assert windows[4] == (datetime(2020, 1, 1), datetime(2023, 1, 1), datetime(2023, 4, 1))
    assert windows[-1][-1] == datetime(2026, 10, 24)
    assert all(previous[2] == following[1] for previous, following in zip(windows, windows[1:]))
    with pytest.raises(ValueError):
        list(runner.quarter_windows('2022-02-01', '2023-01-01'))


def test_entry_veto_preserves_exits_holds_and_does_not_mutate_original():
    signal = np.array([1., 0., -1., 1.])
    actual = runner.apply_entry_permission(signal, np.array([False] * 4))
    np.testing.assert_array_equal(actual, [0, 0, -1, 0])
    np.testing.assert_array_equal(signal, [1, 0, -1, 1])
    with pytest.raises(ValueError):
        runner.apply_entry_permission(signal, np.array([1, 0, 0, 1]))


def test_simple_volatility_control_edges_and_ties_are_training_only():
    training = np.array([1., 2., 3., 4.])
    test = np.array([2., 3., 100.])
    allowed, fraction, threshold, mode = runner.volatility_control(training, np.array([0., 1., 1., 0.]), test, .7)
    assert fraction == .5 and threshold == 2.5 and mode == 'threshold'
    np.testing.assert_array_equal(allowed, [True, False, False])
    assert runner.volatility_control(training, np.zeros(4), test, .7)[0].all()
    assert not runner.volatility_control(training, np.ones(4), test, .7)[0].any()
    tied = runner.volatility_control(np.ones(4), np.array([0., 0., 1., 1.]), np.ones(2), .7)
    assert tied[0].all() and tied[1] == .5  # Attainable tie mismatch is explicit, not retuned.


def test_next_open_ledger_and_attribution_use_signal_day_not_fill_day():
    bank, rule, regimes = fixture_market()
    frame, signals, stats, risk = runner.simulate_policies(bank, rule, regimes, '2022-01-01', '2022-01-06', .006, .0002)
    for i in range(3):
        nav, trades, exposure = runner.replay_policy(frame, signals[i], risk, regimes, .006, .0002)
        assert nav[-1] == pytest.approx(stats[i, 4])
        assert len(trades) == stats[i, 2]
        assert exposure == stats[i, 3]
    _, original, _ = runner.replay_policy(frame, signals[0], risk, regimes, .006, .0002)
    _, filtered, _ = runner.replay_policy(frame, signals[1], risk, regimes, .006, .0002)
    assert len(original) == 2 and len(filtered) == 1
    assert original[0]['signal_date'] == datetime(2022, 1, 1)
    assert original[0]['entry_date'] == datetime(2022, 1, 2)
    assert original[0]['p_high_vol_at_signal'] == .9  # Fill-day close is .1.
    assert filtered[0]['signal_date'] == datetime(2022, 1, 4)
    assert filtered[0]['entry_date'] == datetime(2022, 1, 5)
    assert filtered[0]['p_high_vol_at_signal'] == .2  # Fill-day close is .99; queued entry stays valid.


def test_terminal_force_flat_preserves_a_stop_first_triggered_on_last_close():
    bank, rule, regimes = fixture_market()
    bank.frame = bank.frame.with_columns([
        pl.when(pl.int_range(pl.len()) == 4).then(80.).otherwise(pl.col(name)).alias(name)
        for name in ['low', 'close']])
    rule = rule.with_columns(pl.lit(.03).alias('stop_loss'))
    frame, signals, stats, risk = runner.simulate_policies(bank, rule, regimes, '2022-01-01', '2022-01-06', .006, .0002)
    path, trades, _ = runner.replay_policy(frame, signals[0], risk, regimes, .006, .0002)
    assert path[-1] == pytest.approx(stats[0, 4])
    assert trades[-1]['exit_reason'] == 'terminal'
    assert trades[-1]['first_pending_exit_reason'] == 'stop_at_close'
    assert trades[-1]['stop_triggered'] is True


def test_baseline_groups_use_rates_and_keep_unknown_model_entries_separate():
    rows = []
    for p, ret, reason in [(.8, -5., 'stop_at_close'), (.9, -3., 'stop_at_close|exit_predicate'),
                           (.1, 20., 'target_at_close'), (.3, 1., 'terminal'), (np.nan, 5., 'terminal')]:
        rows.append({'symbol': 'BTC', 'policy': 'original', 'p_high_vol_at_signal': p,
                     'net_trade_return_pct': ret, 'exit_reason': reason, 'stop_triggered': 'stop_at_close' in reason})
    groups, result = runner.attribution(pl.DataFrame(rows), .7, 2)
    assert groups['completed_trades'].to_list() == [2, 2, 1]
    assert groups['stopout_fraction'].to_list() == [1., 0., 0.]
    assert result[0]['directionally_consistent_with_hypothesis'] is True
    assert runner.attribution(pl.DataFrame(rows), .7, 5)[1][0]['directionally_consistent_with_hypothesis'] is None


def test_all_seed_failures_keep_the_quarter_and_restore_both_entry_permissions(monkeypatch, tmp_path):
    import fast_trade.ml.hmm_filter as core
    dates = [datetime(2019, 1, 1) + timedelta(days=i) for i in range(1100)]
    features = pl.DataFrame({'date': dates, **{name: np.ones(len(dates)) for name in core.FEATURE_COLUMNS}})

    def fail(*args, **kwargs):
        raise RuntimeError('synthetic invalid seeds')

    monkeypatch.setattr(core, 'fit_filter', fail)
    config = {'model': {'minimum_training_feature_rows': 900, 'n_states': 3, 'seeds': [11],
                         'n_iter': 200, 'tol': .001}, 'policy': {'probability_threshold': .7}}
    frame, details = runner.fit_quarter(('BTC', features, datetime(2019, 1, 1), datetime(2022, 1, 1),
                                         datetime(2022, 1, 5), config, str(tmp_path)))
    assert len(frame) == 4 and details['status'] == 'fallback_original'
    assert frame['hmm_entry_allowed'].all() and frame['simple_vol_entry_allowed'].all()
    assert frame['p_high_vol'].is_nan().all() and frame['state'].to_list() == [-1] * 4
