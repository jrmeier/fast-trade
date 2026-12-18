"""Offline CLI integration tests; synthetic data only, no historical experiment."""
from datetime import date, timedelta
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location('flow_runner_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / 'repo'
    shutil.copytree(ROOT / 'fast_trade', repo / 'fast_trade', ignore=shutil.ignore_patterns('__pycache__'))
    (repo / 'scripts').mkdir()
    for name in ('run_daily_flow_events.py', 'audit_deployed_returns.py'):
        shutil.copyfile(ROOT / 'scripts' / name, repo / 'scripts' / name)
    runner = repo / 'scripts/run_daily_flow_events.py'
    # Only the disposable fixture extends the wall-clock cutoff, so these tests
    # remain runnable after the historical protocol expires. Production stays fixed.
    runner.write_text(runner.read_text().replace("DEADLINE = '2026-10-31T00:54:23Z'", "DEADLINE = '2099-01-01T00:00:00Z'"))
    api = load(runner)
    days = [date(2019, 1, 1) + timedelta(days=i) for i in range(1826)]
    price = 100 * np.exp(np.arange(len(days)) * .0003)
    pl.DataFrame(dict(date=days, open=price, high=price * 1.01, low=price * .99,
                      close=price, volume=np.ones(len(days)))).write_parquet(repo / 'price.parquet')
    rows = []
    for i in range(200):
        day = date(2019, 11, 1) + timedelta(days=i)
        rows.append(dict(asset='BTC', day=day, available_at=day + timedelta(days=2), eligible=True,
                         status='valid', close=100. + i + 10 * np.sin(i), base_volume=100., quote_volume=10000., trade_count=100,
                         buy_base_volume=50., buy_quote_volume=5000. + 100 * np.sin(i), zero_volume_minutes=0))
    # Unselected asset deliberately has no usable history and must not leak into panel/events.
    daily = pl.DataFrame(rows).filter(pl.col('day') != date(2020, 4, 29)).with_columns(
        (pl.col('day') != date(2020, 5, 1)).alias('eligible'))
    daily = pl.concat([daily, daily.with_columns(pl.lit('MISSING').alias('asset'), pl.lit(False).alias('eligible'))])
    daily.write_parquet(repo / 'flow.parquet')

    def item(name):
        return dict(path=name, sha256=api.digest(repo / name))

    spec = dict(assets=['BTC'], price_inputs={'BTC': item('price.parquet')}, flow_inputs=[item('flow.parquet')])
    cfg = repo / 'config.yml'
    cfg.write_text(yaml.safe_dump(spec))
    return repo, runner, api, cfg, spec


def cli(runner, *args):
    env = dict(os.environ, PYTHONPATH=str(runner.parents[1]), POLARS_MAX_THREADS='2', OPENBLAS_NUM_THREADS='1')
    return subprocess.run([sys.executable, '-B', str(runner), *map(str, args)], env=env,
                          capture_output=True, text=True, timeout=180)


def test_cli_snapshot_isolation_selected_assets_funding_and_zero_events(setup, tmp_path):
    repo, runner, api, cfg, _ = setup
    frozen = api.freeze(cfg, tmp_path / 'frozen')
    # Freeze contains the whole package, not only the directly imported modules.
    assert (frozen / 'snapshot/fast_trade/__init__.py').exists()
    assert (frozen / 'snapshot/fast_trade/ml/daily_flow_features.py').exists()
    (repo / 'fast_trade/ml/daily_flow_events.py').write_text("raise RuntimeError('LIVE SOURCE USED')\n")
    (repo / 'scripts/audit_deployed_returns.py').write_text("raise RuntimeError('LIVE AUDIT USED')\n")
    (repo / 'flow.parquet').unlink()
    (repo / 'price.parquet').unlink()
    result = cli(runner, '--run', frozen)
    assert result.returncode == 0, result.stderr
    completion = json.loads((frozen / 'completion.json').read_text())
    assert completion['trials'] == 320 and completion['assets'] == ['BTC']
    assert completion['primary_initial_cash'] == 5000
    assert completion['selection'] is None and not completion['automatic_two_percent_qualification']
    results = json.loads((frozen / 'results.json').read_text())
    funded = [r for r in results if r['period'] == 'search_descriptive' and r['policy'] == 'price_only'
              and r['fee'] == 0 and r['horizon'] == 3 and r['delay'] == 0]
    assert len(funded) == 2
    for row in funded:
        detail = json.loads((frozen / f"{row['trial']}.json").read_text())
        trades = detail['trades']
        assert trades and {t['asset'] for t in trades} == {'BTC'}
        assert all(1000 <= t['budget_usd'] <= 1500 for t in trades)
        dollars = sum(t['budget_usd'] * t['holding_days'] for t in trades)
        pnl = sum(t['net_pnl_usd'] for t in trades)
        audit = row['deployed_audit']
        assert audit['deployed_dollar_days'] == pytest.approx(dollars)
        assert audit['weekly_equivalent_deployed_return'] == pytest.approx(7 * pnl / dollars)
        assert row['portfolio']['calendar_total_return'] == pytest.approx(pnl / row['starting_cash'])
        assert audit['mean_full_calendar_week_return'] == pytest.approx(audit['mean_calendar_week_pnl_usd'] / 1500)
        assert audit['mean_full_calendar_week_return_on_starting_cash'] == pytest.approx(
            audit['mean_calendar_week_pnl_usd'] / row['starting_cash'])
    assert funded[0]['conditional'] == funded[1]['conditional']
    empty = next(r for r in results if r['period'] == 'historically_exposed')
    assert empty['conditional']['events'] == 0
    assert empty['conditional']['bootstrap_undefined_draws'] == 2000
    assert empty['deployed_audit']['weekly_equivalent_deployed_return'] is None
    assert 'undefined' in (frozen / 'REPORT.md').read_text()
    selected = pl.read_parquet(frozen / 'selected_flow.parquet')
    assert selected['asset'].unique().to_list() == ['BTC']
    assert not selected.filter(pl.col('day') == date(2020, 4, 29)).height
    assert selected.filter(pl.col('day') == date(2020, 5, 1))['eligible'].to_list() == [False]
    prior = api.digest(frozen / 'results.json')
    rejected = cli(runner, '--run', frozen)
    assert rejected.returncode != 0 and 'overwrite' in rejected.stderr
    assert api.digest(frozen / 'results.json') == prior


@pytest.mark.parametrize('kind', ['source', 'input', 'manifest', 'pin', 'partial', 'extra'])
def test_cli_rejects_tampering_and_partial_runs(setup, tmp_path, kind):
    _, runner, api, cfg, _ = setup
    frozen = api.freeze(cfg, tmp_path / 'frozen')
    if kind == 'source':
        target = frozen / 'snapshot/fast_trade/ml/daily_flow_features.py'
        target.write_text(target.read_text() + '\n# changed\n')
    elif kind == 'input':
        with next((frozen / 'snapshot/inputs').glob('flow*')).open('ab') as stream:
            stream.write(b'changed')
    elif kind == 'manifest':
        with (frozen / 'manifest.json').open('a') as stream:
            stream.write(' ')
    elif kind == 'pin':
        manifest = json.loads((frozen / 'manifest.json').read_text())
        manifest['versions']['numpy'] = 'wrong-version'
        (frozen / 'manifest.json').write_text(json.dumps(manifest))
        (frozen / 'manifest.sha256').write_text(api.digest(frozen / 'manifest.json'))
    elif kind == 'partial':
        (frozen / 'started.json').write_text('{}')
    else:
        (frozen / 'snapshot/fast_trade/untracked.py').write_text('')
    result = cli(runner, '--run', frozen)
    assert result.returncode != 0
    assert not (frozen / 'results.json').exists()


@pytest.mark.parametrize('kind, message', [('deadline', 'deadline'), ('hash', 'checksum'),
                                         ('duplicate', 'Duplicate'), ('schema', 'schemas'),
                                         ('missing', 'usable history'), ('tuning', 'cannot change')])
def test_cli_prefreeze_rejections(setup, tmp_path, kind, message):
    repo, runner, api, cfg, spec = setup
    if kind == 'deadline':
        spec['deadline'] = '2000-01-01T00:00:00Z'
    elif kind == 'hash':
        spec['flow_inputs'][0]['sha256'] = '0' * 64
    elif kind == 'duplicate':
        spec['flow_inputs'] *= 2
    elif kind == 'schema':
        pl.read_parquet(repo / 'flow.parquet').drop('status').write_parquet(repo / 'bad.parquet')
        spec['flow_inputs'].append(dict(path='bad.parquet', sha256=api.digest(repo / 'bad.parquet')))
    elif kind == 'missing':
        spec['assets'].append('MISSING')
        spec['price_inputs']['MISSING'] = spec['price_inputs']['BTC']
    else:
        spec['holds_days'] = [1]
    cfg.write_text(yaml.safe_dump(spec))
    output = tmp_path / 'new'
    result = cli(runner, '--config', cfg, '--output', output)
    assert result.returncode != 0 and message in result.stderr
    assert not output.exists()


def test_deadline_before_each_trial_leaves_fail_closed_run(setup, tmp_path, monkeypatch):
    _, runner, api, cfg, _ = setup
    frozen = api.freeze(cfg, tmp_path / 'frozen')
    spec = api.validate_run(frozen)
    calls = []

    def cutoff(_):
        calls.append(1)
        if len(calls) == 4:  # delay, conditional block, first funded trial, then its completion
            raise ValueError('Experiment deadline reached')

    monkeypatch.setattr(api, 'deadline', cutoff)
    with pytest.raises(ValueError, match='deadline'):
        api.execute(frozen, spec)
    assert len(list(frozen.glob('*_cash*.json'))) == 1
    result = cli(runner, '--run', frozen)
    assert result.returncode != 0 and 'overwrite' in result.stderr


def test_final_trial_crossing_cutoff_retains_trial_without_success(setup, tmp_path, monkeypatch):
    _, _, api, cfg, _ = setup
    frozen = api.freeze(cfg, tmp_path / 'frozen')
    spec = api.validate_run(frozen)
    spec.update(signal_extra_delay_days=[0], holds_days=[3], policies=['cash'], fees_each_side=[.009],
                initial_cash_scenarios=[5000], periods={'search_descriptive': ['2020-01-01', '2023-01-01']})
    _, portfolio, _ = api.algorithms()
    simulate = portfolio.simulate_opportunities
    state = {'expired': False}

    def slow(*args, **kwargs):
        result = simulate(*args, **kwargs)
        state['expired'] = True
        return result

    def cutoff(_):
        if state['expired']:
            raise ValueError('Experiment deadline reached')

    monkeypatch.setattr(portfolio, 'simulate_opportunities', slow)
    monkeypatch.setattr(api, 'deadline', cutoff)
    with pytest.raises(ValueError, match='deadline'):
        api.execute(frozen, spec)
    assert len(list(frozen.glob('*_cash5000.json'))) == 1
    assert not (frozen / 'completion.json').exists()


def test_original_cutoff_and_existing_output(setup, tmp_path):
    _, runner, _, cfg, _ = setup
    assert load(ROOT / 'scripts/run_daily_flow_events.py').DEADLINE == '2026-10-31T00:54:23Z'
    output = tmp_path / 'existing'
    output.mkdir()
    (output / 'sentinel').write_text('unchanged')
    result = cli(runner, '--config', cfg, '--output', output)
    assert result.returncode != 0 and (output / 'sentinel').read_text() == 'unchanged'


def test_cli_config_freezes_and_executes_snapshot(setup, tmp_path):
    _, runner, api, cfg, _ = setup
    output = tmp_path / 'fresh'
    result = cli(runner, '--config', cfg, '--output', output)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['versions'] == api.pins()
    assert api.digest(output / 'manifest.json') == (output / 'manifest.sha256').read_text().strip()
    assert json.loads((output / 'completion.json').read_text())['trials'] == 320
    assert not list((output / 'snapshot').rglob('__pycache__'))


def test_cli_run_refuses_expired_freeze(setup, tmp_path, monkeypatch):
    _, runner, api, cfg, spec = setup
    spec['deadline'] = '2000-01-01T00:00:00Z'
    cfg.write_text(yaml.safe_dump(spec))
    # Construct an intact snapshot as if it had been frozen before the cutoff.
    monkeypatch.setattr(api, 'deadline', lambda _: None)
    frozen = api.freeze(cfg, tmp_path / 'expired')
    result = cli(runner, '--run', frozen)
    assert result.returncode != 0 and 'deadline reached' in result.stderr
    assert not (frozen / 'started.json').exists()
