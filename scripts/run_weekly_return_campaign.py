#!/usr/bin/env python
"""Frozen, resumable expected-return research with local inputs and a deadline."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import platform
import shutil
import sys
import time

for key in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402

from fast_trade.ml.daily_expected_return import forecast_expected_returns  # noqa: E402
from fast_trade.ml.weekly_portfolio import (  # noqa: E402
    block_mean_interval, build_panel, prediction_scores, qualification, simulate_opportunities,
)

FRAMES, PANEL, SPEC, OUT, EXTERNAL = None, None, None, None, None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def before_deadline(spec):
    return datetime.now(timezone.utc) < datetime.fromisoformat(spec['deadline_utc'].replace('Z', '+00:00'))


def initialize(out):
    global FRAMES, PANEL, SPEC, OUT, EXTERNAL
    OUT = Path(out)
    verify_manifest(OUT)
    manifest = json.loads((OUT / 'manifest.json').read_text())
    SPEC = manifest['spec']
    FRAMES = {}
    for asset, info in manifest['inputs'].items():
        path = OUT / info['path']
        if sha(path) != info['sha256']:
            raise ValueError(f'Frozen input changed: {path}')
        FRAMES[asset] = pl.read_parquet(path)
    PANEL = build_panel(FRAMES)
    EXTERNAL = None
    if manifest.get('external_features') is not None:
        info = manifest['external_features']
        path = OUT / info['path']
        if sha(path) != info['sha256']:
            raise ValueError('Frozen external features changed')
        if (sha(OUT / 'inputs/auxiliary_daily.parquet') != info['source_data_sha256']
                or sha(OUT / 'inputs/auxiliary_manifest.json') != info['source_manifest_sha256']):
            raise ValueError('Frozen auxiliary source provenance changed')
        EXTERNAL = pl.read_parquet(path)


def model_tasks(spec):
    tasks = []
    feature_sets = spec.get('feature_sets', {'price': []})
    for model, horizon, days, pooled, feature_set in itertools.product(
            spec['models'], spec['horizons_days'], spec['training_days'], spec['pooled'], feature_sets):
        tasks.append(dict(model=model, horizon_days=horizon, training_days=days, pooled=pooled,
                          min_training_rows=120, min_training_dates=120,
                          fee_rate=spec['fee_rate'], slippage_rate=spec['slippage_rate'],
                          random_seed=spec['random_seed'], btc_asset='BTC', deadline_utc=spec['deadline_utc'],
                          feature_set=feature_set, external_columns=feature_sets[feature_set]))
    return tasks


def task_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def verify_manifest(out):
    if sha(out / 'manifest.json') != (out / 'manifest.sha256').read_text().strip():
        raise ValueError('Frozen manifest changed')


def verify_forecasts(predictions, audits):
    failures = [a for a in audits if a['status'] == 'fit_failed']
    if failures or predictions.filter(pl.col('status').is_in(['fit_failed', 'nonfinite_prediction'])).height:
        raise ValueError(f'Forecast fit/prediction failure; inspect saved audits: {len(failures)} failed fits')
    if not predictions['predicted_net_return'].is_finite().fill_null(False).any():
        raise ValueError('No finite forecasts; insufficient model support is not a cash policy')


def artifact_hashes(folder, names):
    return {name: sha(folder / name) for name in names}


def verify_artifacts(folder, result, names):
    if set(result.get('artifacts', {})) != set(names):
        raise ValueError('Saved result artifact inventory differs')
    for name, expected in result['artifacts'].items():
        if not (folder / name).is_file() or sha(folder / name) != expected:
            raise ValueError(f'Saved result artifact changed or missing: {folder / name}')


def simulation(scores, candidate, start, stop, fee=None, delay_days=0):
    if delay_days:
        delayed = np.full_like(scores, np.nan)
        delayed[delay_days:] = scores[:-delay_days]
        scores = delayed
    return simulate_opportunities(
        PANEL, scores, candidate['model_config']['horizon_days'], candidate['threshold'], start, stop,
        capital=SPEC['capital_usd'], initial_cash=SPEC.get('initial_cash_usd'),
        minimum_trade=SPEC['minimum_trade_usd'],
        fee=SPEC['fee_rate'] if fee is None else fee, slippage=SPEC['slippage_rate'],
        weekly_target=SPEC['weekly_target'], close_stop=candidate['exit_rule']['close_stop'],
        close_take=candidate['exit_rule']['close_take'])


def search_rank(candidate, spec):
    report = candidate['search']
    active = (report['completed_trades'] >= spec['minimum_search_trades']
              and report['full_calendar_weeks'] >= spec['minimum_search_weeks']
              and report['exposure_fraction'] >= spec['minimum_search_exposure'])
    risk = report['intraday_drawdown_upper_bound'] <= spec['maximum_drawdown']
    positive_years = all(v > 0 for v in report['net_pnl_by_year'].values())
    return (not active, not risk, not positive_years, -report['mean_weekly_return'],
            report['intraday_drawdown_upper_bound'], candidate['id'])


def search_task(config):
    began = time.monotonic()
    identity = task_id(config)
    folder = OUT / 'groups' / identity
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if not before_deadline(SPEC):
            raise TimeoutError('Campaign deadline expired before search')
        predictions, audits = forecast_expected_returns(
            FRAMES, config, SPEC['search_start'], SPEC['search_stop'], EXTERNAL)
        predictions.write_parquet(folder / 'search_predictions.parquet')
        write_json(folder / 'search_fits.json', audits)
        verify_forecasts(predictions, audits)
        if not before_deadline(SPEC):
            raise TimeoutError('Campaign deadline expired during forecast')
        scores = prediction_scores(PANEL, predictions)
        rows = []
        for threshold, exit_rule in itertools.product(SPEC['thresholds'], SPEC['exit_rules']):
            candidate = dict(model_config=config, threshold=threshold, exit_rule=exit_rule)
            candidate['id'] = task_id(candidate)
            report, _, _, _ = simulation(scores, candidate, SPEC['search_start'], SPEC['search_stop'])
            candidate['search'] = report
            candidate['search_qualification'] = qualification(
                report, SPEC['weekly_target'], SPEC['maximum_drawdown'],
                SPEC['minimum_search_trades'], SPEC['minimum_search_weeks'], SPEC['minimum_search_exposure'])
            rows.append(candidate)
        result = dict(id=identity, config=config, candidates=rows, status='completed',
                      prediction_status=predictions.group_by('status').len().to_dicts(),
                      prediction_sha256=sha(folder / 'search_predictions.parquet'),
                      fits_sha256=sha(folder / 'search_fits.json'), wall_seconds=time.monotonic() - began,
                      artifacts=artifact_hashes(folder, ['search_predictions.parquet', 'search_fits.json']))
    except Exception as exc:
        result = dict(id=identity, config=config, candidates=[],
                      status='deadline_expired' if isinstance(exc, TimeoutError) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', wall_seconds=time.monotonic() - began)
    write_json(folder / 'result.json', result)
    return result


def evaluate_task(candidate):
    identity = candidate['id']
    folder = OUT / 'evaluation' / identity
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if not before_deadline(SPEC):
            raise TimeoutError('Campaign deadline expired before evaluation')
        config = candidate['model_config']
        # Include the preceding decision day; its month fit uses only data available then.
        first_decision = str(np.datetime64(SPEC['evaluation_start']) - np.timedelta64(1, 'D'))
        predictions, audits = forecast_expected_returns(FRAMES, config, first_decision, SPEC['evaluation_stop'], EXTERNAL)
        predictions.write_parquet(folder / 'predictions.parquet')
        write_json(folder / 'fits.json', audits)
        verify_forecasts(predictions, audits)
        if not before_deadline(SPEC):
            raise TimeoutError('Campaign deadline expired during forecast')
        scores = prediction_scores(PANEL, predictions)
        report, weeks, trades, daily = simulation(scores, candidate, SPEC['evaluation_start'], SPEC['evaluation_stop'])
        report['weekly_mean_descriptive_95pct_interval'] = block_mean_interval(
            [w['return_on_allocation'] for w in weeks], seed=SPEC['random_seed'])
        report['qualification'] = qualification(
            report, SPEC['weekly_target'], SPEC['maximum_drawdown'],
            SPEC.get('minimum_evaluation_trades', SPEC['minimum_search_trades']),
            SPEC.get('minimum_evaluation_weeks', SPEC['minimum_search_weeks']), SPEC['minimum_search_exposure'])
        sensitivities = []
        for fee in SPEC['fee_sensitivities']:
            metrics, _, _, _ = simulation(scores, candidate, SPEC['evaluation_start'], SPEC['evaluation_stop'], fee=fee)
            sensitivities.append(dict(fee_rate=fee, metrics=metrics,
                                      interpretation='Same forecasts; funded-path resimulation at hypothetical costs'))
        delayed, _, _, _ = simulation(scores, candidate, SPEC['evaluation_start'], SPEC['evaluation_stop'], delay_days=1)
        for name, value in [('weekly', weeks), ('trades', trades), ('daily', daily)]:
            write_json(folder / f'{name}.json', value)
        result = dict(id=identity, candidate=candidate, status='completed', evaluation=report,
                      fee_sensitivities=sensitivities, extra_one_day_entry_signal_delay=delayed,
                      delay_note='Entry forecasts shifted one day; normal holding cap and close-triggered exits remain.',
                      predictions_sha256=sha(folder / 'predictions.parquet'),
                      artifacts=artifact_hashes(folder, [
                          'predictions.parquet', 'fits.json', 'weekly.json', 'trades.json', 'daily.json']),
                      interpretation=SPEC['historical_scope'])
    except Exception as exc:
        result = dict(id=identity, status='deadline_expired' if isinstance(exc, TimeoutError) else 'failed',
                      candidate=candidate, error=f'{type(exc).__name__}: {exc}')
    write_json(folder / 'result.json', result)
    return result


def freeze(config_path, out):
    spec = yaml.safe_load(config_path.read_text())
    if not before_deadline(spec):
        raise ValueError('Campaign deadline has passed')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'inputs').mkdir()
    inputs = {}
    for asset, source in spec['source_caches'].items():
        source = ROOT / source
        source_hash = sha(source)
        with source.open('rb') as stream:
            frame = pickle.load(stream)['bank'].frame  # trusted existing local research cache
        if sha(source) != source_hash:
            raise ValueError('Source changed during freezing')
        path = out / 'inputs' / f'{asset}.parquet'
        frame.write_parquet(path)
        inputs[asset] = dict(path=str(path.relative_to(out)), sha256=sha(path), source=str(source),
                             source_sha256=source_hash, rows=len(frame))
    build_panel({a: pl.read_parquet(out / item['path']) for a, item in inputs.items()})
    external_info = None
    if spec.get('auxiliary_flow_directory') is not None:
        from fast_trade.ml.daily_flow_features import build_flow_features
        auxiliary = ROOT / spec['auxiliary_flow_directory']
        provenance = json.loads((auxiliary / 'manifest.json').read_text())
        raw = auxiliary / 'daily.parquet'
        if sha(raw) != provenance['artifacts']['daily.parquet']['sha256']:
            raise ValueError('Auxiliary data differs from extraction manifest')
        frozen_raw = out / 'inputs/auxiliary_daily.parquet'
        shutil.copyfile(raw, frozen_raw)
        shutil.copyfile(auxiliary / 'manifest.json', out / 'inputs/auxiliary_manifest.json')
        features = build_flow_features(pl.read_parquet(frozen_raw))
        path = out / 'inputs/external_features.parquet'
        features.write_parquet(path)
        external_info = dict(path=str(path.relative_to(out)), sha256=sha(path),
                             source_data_sha256=sha(frozen_raw),
                             source_manifest_sha256=sha(out / 'inputs/auxiliary_manifest.json'),
                             status=features.group_by('asset', 'feature_valid').len().to_dicts())
    snapshot = out / 'source_snapshot'
    shutil.copytree(ROOT / 'fast_trade', snapshot / 'fast_trade', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    copied_runner = snapshot / 'scripts' / Path(__file__).name
    shutil.copyfile(__file__, copied_runner)
    pins = {str(path.relative_to(out)): sha(path) for path in sorted(snapshot.rglob('*.py'))}
    manifest = dict(frozen_at_utc=utc_now(), spec=spec, inputs=inputs, external_features=external_info, source_pins=pins,
                    environment=dict(python=platform.python_version(), numpy=np.__version__,
                                     polars=pl.__version__, sklearn=sklearn.__version__),
                    model_groups=len(model_tasks(spec)),
                    total_policies=len(model_tasks(spec)) * len(spec['thresholds']) * len(spec['exit_rules']))
    write_json(out / 'manifest.json', manifest)
    (out / 'manifest.sha256').write_text(sha(out / 'manifest.json') + '\n')
    (out / 'experiment.yml').write_text(yaml.safe_dump(spec, sort_keys=False))
    return copied_runner


def run(out):
    verify_manifest(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       polars=pl.__version__, sklearn=sklearn.__version__)
    if manifest['environment'] != environment:
        raise ValueError('Frozen run dependency versions changed')
    for path, expected in manifest['source_pins'].items():
        if sha(out / path) != expected:
            raise ValueError(f'Frozen source changed: {path}')
    expected_runner = out / 'source_snapshot/scripts' / Path(__file__).name
    if Path(__file__).resolve() != expected_runner.resolve():
        os.execv(sys.executable, [sys.executable, str(expected_runner), '--run', str(out)])
    initialize(out)
    tasks, results, remaining = model_tasks(SPEC), [], []
    for task in tasks:
        folder = out / 'groups' / task_id(task)
        saved = folder / 'result.json'
        if saved.exists():
            result = json.loads(saved.read_text())
            if result.get('id') != task_id(task) or result.get('config') != task:
                raise ValueError('Saved search identity differs from frozen task')
            if result['status'] == 'completed':
                verify_artifacts(folder, result, ['search_predictions.parquet', 'search_fits.json'])
            results.append(result)
        else:
            remaining.append(task)
    with ProcessPoolExecutor(max_workers=SPEC['workers'], mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(str(out),)) as pool:
        iterator = iter(remaining)
        running = {}

        def submit_next():
            task = next(iterator, None) if before_deadline(SPEC) else None
            if task is not None:
                running[pool.submit(search_task, task)] = task

        for _ in range(SPEC['workers']):
            submit_next()
        while running:
            completed, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for future in completed:
                running.pop(future)
                result = future.result()
                results.append(result)
                submit_next()
            write_json(out / 'progress.json', dict(
                updated_at_utc=utc_now(), phase='search', completed_groups=len(results), total_groups=len(tasks),
                running_groups=len(running), deadline_utc=SPEC['deadline_utc']))
            if completed:
                print(f'Search {len(results)}/{len(tasks)} groups completed', flush=True)
        ranking = sorted([c for r in results for c in r['candidates']], key=lambda c: search_rank(c, SPEC))
        write_json(out / 'search.json', dict(groups=results, ranking=ranking))
        if len(results) != len(tasks) or not before_deadline(SPEC):
            write_json(out / 'completion.json', dict(
                status='deadline_expired', completed_at_utc=utc_now(),
                completed_groups=len(results), total_groups=len(tasks)))
            return
        chosen = []
        families = list(itertools.product(SPEC['models'], SPEC.get('feature_sets', {'price': []})))
        for model, feature_set in families:
            match = next((c for c in ranking if c['model_config']['model'] == model
                          and c['model_config']['feature_set'] == feature_set), None)
            if match is not None:
                chosen.append(match)
        frozen_choice = out / 'selection_before_evaluation.json'
        if frozen_choice.exists():
            prior = json.loads(frozen_choice.read_text())
            if prior['selected'] != chosen:
                raise ValueError('Saved selection differs; refusing to overwrite it')
        else:
            write_json(frozen_choice, dict(frozen_at_utc=utc_now(), selection=SPEC['selection'], selected=chosen))
        evaluated = []
        futures = []
        for candidate in chosen:
            saved = out / 'evaluation' / candidate['id'] / 'result.json'
            if saved.exists():
                result = json.loads(saved.read_text())
                if result.get('id') != candidate['id'] or result.get('candidate') != candidate:
                    raise ValueError('Saved evaluation differs from frozen candidate')
                if result['status'] == 'completed':
                    verify_artifacts(saved.parent, result, [
                        'predictions.parquet', 'fits.json', 'weekly.json', 'trades.json', 'daily.json'])
                evaluated.append(result)
            elif before_deadline(SPEC):
                futures.append(pool.submit(evaluate_task, candidate))
        for future in futures:
            evaluated.append(future.result())
        write_json(out / 'evaluation.json', evaluated)
        write_json(out / 'completion.json', dict(
            status='completed' if all(r['status'] == 'completed' for r in results + evaluated)
            and len(evaluated) == len(chosen) and len(chosen) == len(families) else 'completed_with_failures',
            completed_at_utc=utc_now(), model_groups=len(results), candidates=len(ranking),
            search_groups_failed=sum(r['status'] != 'completed' for r in results),
            shortlisted=len(chosen), evaluated=len(evaluated), interpretation=SPEC['historical_scope']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'research/campaigns/weekly_return_campaign.yml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', type=Path, help='Resume an existing frozen run')
    args = parser.parse_args()
    if args.run is not None:
        run(args.run.resolve())
    elif args.output is not None:
        out = args.output.resolve()
        script = freeze(args.config.resolve(), out)
        os.execv(sys.executable, [sys.executable, str(script), '--run', str(out)])
    else:
        parser.error('Provide --output for a new run or --run for a frozen run')


if __name__ == '__main__':
    main()
