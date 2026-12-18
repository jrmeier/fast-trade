from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from scripts import run_weekly_return_campaign as campaign
from scripts.run_weekly_return_campaign import before_deadline, model_tasks, search_rank, verify_forecasts


ROOT = Path(__file__).resolve().parents[1]


def test_rank_preserves_activity_and_risk_gates_then_uncapped_target():
    spec = dict(minimum_search_trades=60, minimum_search_weeks=104,
                minimum_search_exposure=.1, maximum_drawdown=.2)
    base = dict(completed_trades=80, full_calendar_weeks=155, exposure_fraction=.4,
                intraday_drawdown_upper_bound=.15, net_pnl_by_year={'2021': 100}, mean_weekly_return=.02)
    def row(identity, **changes):
        return dict(id=identity, search={**base, **changes})
    rows = [row('inactive', completed_trades=2, mean_weekly_return=.2),
            row('risk', intraday_drawdown_upper_bound=.5, mean_weekly_return=.1),
            row('two'), row('three', mean_weekly_return=.03)]
    assert [r['id'] for r in sorted(rows, key=lambda r: search_rank(r, spec))] == ['three', 'two', 'risk', 'inactive']
    assert not before_deadline({'deadline_utc': '2000-01-01T00:00:00Z'})


@pytest.mark.parametrize('with_flow', [False, True])
def test_frozen_subprocess_replays_and_refuses_source_tampering(tmp_path, with_flow):
    spec = yaml.safe_load((ROOT / 'research/campaigns/weekly_return_campaign.yml').read_text())
    n = 800
    t = np.arange(n)
    price = 100 * np.exp(.0003 * t + .03 * np.sin(t / 8))
    frame = pl.DataFrame(dict(date=[date(2019, 1, 1) + timedelta(days=int(i)) for i in t],
                              open=price, close=price, high=price * 1.01, low=price * .99,
                              volume=np.full(n, 1000.)))
    source = tmp_path / 'bank.pickle'
    source.write_bytes(pickle.dumps({'bank': SimpleNamespace(frame=frame)}))
    spec.update(source_caches={'BTC': str(source)}, workers=2, models=['ridge'], horizons_days=[3],
                training_days=[180], pooled=[True], thresholds=[0.], exit_rules=[spec['exit_rules'][0]],
                search_start='2020-01-01', search_stop='2020-03-01', evaluation_start='2020-03-01',
                evaluation_stop='2020-05-01', deadline_utc='2099-01-01T00:00:00Z',
                minimum_search_trades=1, minimum_search_weeks=1)
    if with_flow:
        auxiliary = tmp_path / 'auxiliary'
        auxiliary.mkdir()
        flow = frame.select((pl.col('date') - pl.duration(days=1)).alias('day')).with_columns(
            pl.lit('BTC').alias('asset'), (pl.col('day') + pl.duration(days=2)).alias('available_at'),
            pl.lit(True).alias('eligible'), pl.lit('eligible').alias('status'),
            pl.Series('close', price), pl.lit(1000.).alias('base_volume'),
            pl.Series('quote_volume', price * 1000), pl.lit(100).alias('trade_count'),
            pl.lit(500.).alias('buy_base_volume'), pl.Series('buy_quote_volume', price * 500),
            pl.lit(0).alias('zero_volume_minutes'))
        flow.write_parquet(auxiliary / 'daily.parquet')
        (auxiliary / 'manifest.json').write_text(json.dumps(dict(artifacts={'daily.parquet': {
            'sha256': hashlib.sha256((auxiliary / 'daily.parquet').read_bytes()).hexdigest()}})))
        spec['auxiliary_flow_directory'] = str(auxiliary)
        spec['feature_sets'] = {'price_only': [], 'price_flow': ['flow_imbalance', 'flow_surprise_20']}
    assert model_tasks(spec)[0]['fee_rate'] == spec['fee_rate']
    assert model_tasks(spec)[0]['min_training_dates'] == 120
    config = tmp_path / 'config.yml'
    config.write_text(yaml.safe_dump(spec))
    output = tmp_path / 'run'
    runner = ROOT / 'scripts/run_weekly_return_campaign.py'
    command = [sys.executable, str(runner), '--config', str(config), '--output', str(output)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert run.returncode == 0, run.stdout + run.stderr
    completion = json.loads((output / 'completion.json').read_text())
    assert completion['status'] == 'completed'
    assert completion['evaluated'] == completion['candidates'] == (2 if with_flow else 1)
    for evaluated in json.loads((output / 'evaluation.json').read_text()):
        assert evaluated['evaluation']['starting_cash_usd'] == 5000
        assert evaluated['evaluation']['trade_cap_usd'] == 1500
        assert evaluated['evaluation']['target_weekly_pnl_usd'] == 30
    selected = output / 'selection_before_evaluation.json'
    original_selection = selected.read_bytes()
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, expected in manifest['source_pins'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    if with_flow:
        assert manifest['external_features']['sha256']
        all_evaluated = json.loads((output / 'evaluation.json').read_text())
        valid_dates = []
        for evaluated in all_evaluated:
            predicted = pl.read_parquet(output / 'evaluation' / evaluated['id'] / 'predictions.parquet')
            valid_dates.append(predicted.filter(pl.col('predicted_net_return').is_finite()).select('date', 'asset'))
        assert valid_dates[0].equals(valid_dates[1])
    candidate = json.loads(original_selection)['selected'][0]
    fits_path = output / 'evaluation' / candidate['id'] / 'fits.json'
    assert selected.stat().st_mtime_ns <= fits_path.stat().st_mtime_ns
    for audit in json.loads(fits_path.read_text()):
        assert audit['maximum_target_maturity'] < audit['fit_date']
    resumed = subprocess.run([sys.executable, str(runner), '--run', str(output)],
                             capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert selected.read_bytes() == original_selection
    evaluation = output / 'evaluation' / candidate['id'] / 'result.json'
    saved_result = evaluation.read_bytes()
    wrong = json.loads(saved_result)
    wrong['id'] = 'wrong-candidate'
    evaluation.write_text(json.dumps(wrong))
    wrong_resume = subprocess.run([sys.executable, str(runner), '--run', str(output)],
                                  capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert wrong_resume.returncode != 0
    assert 'Saved evaluation differs' in wrong_resume.stderr
    evaluation.write_bytes(saved_result)
    saved_fits = fits_path.read_bytes()
    fits_path.unlink()
    missing_resume = subprocess.run([sys.executable, str(runner), '--run', str(output)],
                                    capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert missing_resume.returncode != 0
    assert 'Saved result artifact changed or missing' in missing_resume.stderr
    fits_path.write_bytes(saved_fits)
    changed = output / 'source_snapshot/fast_trade/ml/daily_expected_return.py'
    changed.write_text(changed.read_text() + '\n# tampered test snapshot\n')
    rejected = subprocess.run([sys.executable, str(runner), '--run', str(output)],
                              capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert rejected.returncode != 0
    assert 'Frozen source changed' in rejected.stderr


def test_model_failures_are_distinct_from_a_valid_flat_forecast():
    predictions = pl.DataFrame(dict(status=['ok'], predicted_net_return=[0.]))
    verify_forecasts(predictions, [{'status': 'ok'}])
    with pytest.raises(ValueError, match='failure'):
        verify_forecasts(predictions, [{'status': 'fit_failed'}])
    with pytest.raises(ValueError, match='No finite'):
        verify_forecasts(predictions.with_columns(pl.lit(None, dtype=pl.Float64).alias('predicted_net_return')),
                         [{'status': 'insufficient_training'}])


def test_evaluation_deadline_prevents_fitting(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, 'OUT', tmp_path)
    monkeypatch.setattr(campaign, 'SPEC', {'deadline_utc': '2000-01-01T00:00:00Z'})
    def forbidden(*args):
        raise AssertionError('Model was called after deadline')
    monkeypatch.setattr(campaign, 'forecast_expected_returns', forbidden)
    result = campaign.evaluate_task({'id': 'expired'})
    assert result['status'] == 'deadline_expired'
    assert 'before evaluation' in result['error']
