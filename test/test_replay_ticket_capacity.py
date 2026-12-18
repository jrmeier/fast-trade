"""Funded replay integrity and isolation checks using only temporary market data."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import yaml

from fast_trade.ml.multi_ticket_portfolio import simulate_multi_ticket
from fast_trade.ml.weekly_portfolio import build_panel, prediction_scores, simulate_opportunities
from scripts import replay_ticket_capacity as runner


def market():
    dates = np.arange(np.datetime64('2020-01-01'), np.datetime64('2020-02-10'))
    frames = {}
    for i, asset in enumerate(('A', 'B', 'C')):
        price = 100 + np.arange(len(dates)) * (i + 1) / 10
        frames[asset] = pl.DataFrame(dict(date=dates, open=price, high=price * 1.01,
                                         low=price * .99, close=price, volume=np.ones(len(dates))))
    return frames


def base_spec():
    return dict(deadline_utc='2099-01-01T00:00:00Z', initial_cash_usd=5000, trade_cap_usd=1500,
                target_calendar_week_usd=30, minimum_trade_usd=1000, max_positions=[1, 3],
                delays_days=[0, 1], fee_rates=[.009, .005, .012], slippage_rate=.0002,
                random_seed=123, interpretation='Synthetic fixture only')


@pytest.fixture
def frozen(tmp_path):
    source = tmp_path / 'source'
    (source / 'inputs').mkdir(parents=True)
    frames = market()
    inputs = {}
    for asset, frame in frames.items():
        relative = f'inputs/{asset}.parquet'
        frame.write_parquet(source / relative)
        inputs[asset] = dict(path=relative, sha256=runner.sha(source / relative))
    candidate = dict(id='synthetic', model_config=dict(model='fixture', horizon_days=3), threshold=0,
                     exit_rule=dict(close_stop=None, close_take=None))
    spec = base_spec()
    original_spec = dict(deadline_utc=spec['deadline_utc'], fee_rate=.009, initial_cash_usd=5000,
                         evaluation_start='2020-01-02', evaluation_stop='2020-02-10')
    runner.write(source / 'manifest.json', dict(inputs=inputs, spec=original_spec))
    (source / 'manifest.sha256').write_text(runner.sha(source / 'manifest.json'))
    runner.write(source / 'selection_before_evaluation.json', dict(selected=[candidate]))
    folder = source / 'evaluation' / candidate['id']
    folder.mkdir(parents=True)
    predictions = pl.DataFrame([dict(date=day, asset=asset, predicted_net_return=.01 * (3 - i))
                                for day in frames['A']['date'].to_list() for i, asset in enumerate(frames)])
    panel = build_panel(frames)
    result = simulate_opportunities(panel, prediction_scores(panel, predictions), 3, 0,
                                    original_spec['evaluation_start'], original_spec['evaluation_stop'],
                                    initial_cash=5000)
    predictions.write_parquet(folder / 'predictions.parquet')
    runner.write(folder / 'daily.json', result[3])
    runner.write(folder / 'trades.json', result[2])
    artifacts = {n: runner.sha(folder / n) for n in ('predictions.parquet', 'daily.json', 'trades.json')}
    runner.write(folder / 'result.json', dict(status='completed', candidate=candidate,
                                             evaluation=result[0], artifacts=artifacts))
    spec['source_runs'] = dict(fixture=str(source))
    config = tmp_path / 'config.yml'
    config.write_text(yaml.safe_dump(spec))
    output = tmp_path / 'replay'
    executable = runner.freeze(config, output)
    return output, executable


def launch(executable, output):
    return subprocess.run([sys.executable, '-I', '-B', str(executable), '--replay', str(output)],
                          text=True, capture_output=True, timeout=60)


def test_frozen_subprocess_replay_and_refusal_to_overwrite(frozen):
    output, executable = frozen
    result = launch(executable, output)
    assert result.returncode == 0, result.stderr
    import json
    results = json.loads((output / 'results.json').read_text())
    assert len(results) == 12
    assert {r['max_positions'] for r in results} == {1, 3}
    assert all(r['audit']['status'] == 'passed' for r in results)
    assert max(r['audit']['maximum_simultaneous_positions'] for r in results) == 3
    manifest = json.loads((output / 'manifest.json').read_text())
    assert runner.inventory(output) == manifest['pins']
    assert launch(executable, output).returncode != 0


@pytest.mark.parametrize('relative', ['source_snapshot/fast_trade/ml/weekly_portfolio.py',
                                      'originals/fixture/evaluation/synthetic/trades.json'])
def test_rejects_changed_snapshot_before_start(frozen, relative):
    output, executable = frozen
    path = output / relative
    path.write_bytes(path.read_bytes() + b'\n')
    result = launch(executable, output)
    assert result.returncode != 0
    assert 'sources or inputs changed' in result.stderr
    assert not (output / 'started.json').exists()


def test_deadline_after_finished_trial_retains_detail_without_completion(frozen, monkeypatch):
    output, executable = frozen
    monkeypatch.setattr(runner, '__file__', str(executable))
    saved, original_write = [], runner.write

    def write(path, value):
        original_write(path, value)
        if Path(path).name.endswith('_n1_d0_fee90.json'):
            saved.append(path)

    def deadline(spec):
        if saved:
            raise TimeoutError('Synthetic deadline')

    monkeypatch.setattr(runner, 'write', write)
    monkeypatch.setattr(runner, 'deadline', deadline)
    with pytest.raises(TimeoutError, match='Synthetic deadline'):
        runner.replay(output)
    assert len(saved) == 1 and saved[0].exists()
    assert not (output / 'completion.json').exists()
    assert not (output / 'results.json').exists()


@pytest.mark.parametrize('field', ['cash_usd', 'position_cost_usd', 'equity_usd', 'position_market_value_usd'])
def test_independent_audit_rejects_mutated_daily_mark(field):
    panel = build_panel(market())
    result = simulate_multi_ticket(panel, np.ones_like(panel.opens), 3, 0,
                                   '2020-01-02', '2020-02-10', initial_cash=5000)
    report, weeks, trades, daily = result
    runner.audit(panel, daily, trades, base_spec(), .009, 3)
    changed = deepcopy(daily)
    changed[0][field] += 1
    with pytest.raises(ValueError, match='disagrees'):
        runner.audit(panel, changed, trades, base_spec(), .009, 3)


def test_audit_reconstructs_entry_priority_independent_of_exit_order():
    frames = market()
    panel = build_panel(frames)
    panel.closes[1, 2] *= .9
    panel.lows[1, 2] = panel.closes[1, 2] * .99
    scores = np.tile([3., 2., 1.], (len(panel.dates), 1))
    result = simulate_multi_ticket(panel, scores, 3, 0, '2020-01-02', '2020-02-10',
                                   initial_cash=4000, close_stop=.05)
    assert result[2][0]['asset'] == 'C' and result[2][0]['budget_usd'] == 1000
    spec = dict(base_spec(), initial_cash_usd=4000)
    assert runner.audit(panel, result[3], result[2], spec, .009, 3)['status'] == 'passed'
