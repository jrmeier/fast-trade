"""Freeze and execute the prespecified offline flow experiment.

Usage: --config CONFIG.yml --output NEWDIR, or --run FROZENDIR.
A started run is never resumed or overwritten, including after failure. Use a
new output directory to retry. Checksums detect accidental changes, not hostile
replacement of both a manifest and its checksum. No data is fetched or filled.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEADLINE = '2026-10-31T00:54:23Z'
FIXED = dict(policies=['absorption', 'confirmed_buying', 'sellshock', 'price_only', 'cash'],
             holds_days=[3, 7], signal_extra_delay_days=[0, 1], fees_each_side=[.009, .005, 0, .012],
             slippage_each_side=.0002, initial_cash_scenarios=[1500, 5000], trade_cap=1500,
             minimum_trade=1000, primary_fee=.009, primary_initial_cash=5000,
             periods={'search_descriptive': ['2020-01-01', '2023-01-01'],
                      'historically_exposed': ['2023-01-01', '2024-01-01']})
CAVEATS = [
    '2020–2022 is descriptive; 2023 was historically exposed. No virgin holdout or causal claim.',
    'Selection is none: no policy, horizon or asset is selected from outcomes.',
    'Positive outcomes across periods and delays are descriptive support only, never automatic 2% qualification.',
    'Missing and excluded source days break histories; absent events are not negative forecasts.',
    'Cross-venue basis, overlapping events and uncertified D+2 receipt assumptions limit attribution.',
    'Conditional means include unfunded overlapping events and do not represent an investable portfolio.',
    'Deployed weekly ratios are arithmetic dollar-day normalization, not compounded or calendar income.',
    'No stops; simulator intraday drawdown bounds are diagnostic, never execution fills.',
    'A started run cannot be resumed, even after failure; use a new output directory.',
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def pins():
    return dict(python=platform.python_version(), numpy=np.__version__, polars=pl.__version__, pyyaml=yaml.__version__)


def deadline(spec):
    cutoff = datetime.fromisoformat(spec['deadline'].replace('Z', '+00:00'))
    if cutoff.tzinfo is None or cutoff > datetime.fromisoformat(DEADLINE.replace('Z', '+00:00')):
        raise ValueError('Deadline must be timezone-aware and cannot extend original cutoff')
    if datetime.now(timezone.utc) >= cutoff:
        raise ValueError('Experiment deadline reached')


def config(path):
    spec = yaml.safe_load(path.read_text())
    allowed = set(FIXED) | {'assets', 'price_inputs', 'flow_inputs', 'source_years', 'deadline'}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError('Unknown config keys or invalid mapping')
    for key, value in FIXED.items():
        if key in spec and spec[key] != value:
            raise ValueError(f'Prespecified parameter cannot change: {key}')
        spec[key] = value
    spec.setdefault('deadline', DEADLINE)
    deadline(spec)
    assets = spec.get('assets')
    if (not isinstance(assets, list) or not assets or any(not isinstance(a, str) or not a for a in assets)
            or len(set(assets)) != len(assets)):
        raise ValueError('Require explicit unique selected assets')
    if not isinstance(spec.get('price_inputs'), dict) or set(spec['price_inputs']) != set(assets):
        raise ValueError('price_inputs must match selected assets exactly')
    if not isinstance(spec.get('flow_inputs'), list) or not spec['flow_inputs']:
        raise ValueError('Require flow_inputs list')
    years = spec.get('source_years', list(range(2018, 2024)))
    if years != list(range(2018, 2024)):
        raise ValueError('Prespecified source_years must be 2018 through 2023')
    spec['source_years'] = years
    for item in [*spec['price_inputs'].values(), *spec['flow_inputs']]:
        if not isinstance(item, dict) or set(item) != {'path', 'sha256'}:
            raise ValueError('Each input requires path and expected sha256')
        source = (path.parent / item['path']).resolve()
        if not source.is_file() or digest(source) != item['sha256']:
            raise ValueError(f'Input checksum mismatch: {source}')
        item['path'] = str(source)
    return spec


def algorithms():
    # Under -I only this explicit root supplies fast_trade and the audit script.
    sys.path.insert(0, str(ROOT))
    from fast_trade.ml import daily_flow_events, weekly_portfolio
    from scripts.audit_deployed_returns import analyze_ledgers
    return daily_flow_events, weekly_portfolio, analyze_ledgers


def load_inputs(spec, base=None):
    events_api, portfolio, _ = algorithms()

    def read(item):
        path = Path(item['path']) if base is None else base / item['path']
        if digest(path) != item['sha256']:
            raise ValueError(f'Input checksum mismatch: {path}')
        return pl.read_parquet(path)

    pieces = [read(item) for item in spec['flow_inputs']]
    if any(piece.schema != pieces[0].schema for piece in pieces[1:]):
        raise ValueError('Incompatible flow input schemas')
    daily = pl.concat(pieces)
    if daily.select(pl.struct('asset', 'day').is_duplicated().any()).item():
        raise ValueError('Duplicate asset/day across flow inputs')
    daily = daily.filter(pl.col('asset').is_in(spec['assets']) & pl.col('day').dt.year().is_in(spec['source_years']))
    daily = daily.sort('asset', 'day')
    panel = portfolio.build_panel({a: read(spec['price_inputs'][a]) for a in spec['assets']})
    for asset in spec['assets']:
        selected = daily.filter(pl.col('asset') == asset)
        if not selected.height or not selected.filter(pl.col('eligible').fill_null(False)).height:
            raise ValueError(f'Selected asset has no usable history: {asset}')
        try:
            history = events_api.build_events(selected)
        except ValueError as exc:
            raise ValueError(f'Selected asset {asset} has unusable history: {exc}') from exc
        if not history.filter(pl.col('date').is_between(panel.dates[0].astype(object),
                                                        panel.dates[-1].astype(object))).height:
            raise ValueError(f'Selected asset has no price-aligned history: {asset}')
    for start, stop in spec['periods'].values():
        if np.datetime64(start) < panel.dates[0] or np.datetime64(stop) > panel.dates[-1] + np.timedelta64(1, 'D'):
            raise ValueError('Price calendar must cover every full evaluation period')
    return daily, panel


def freeze(config_path, output):
    output = output.resolve()
    if output.is_relative_to(ROOT / 'fast_trade') or any(
            (parent / 'snapshot').is_dir() and (parent / 'manifest.json').is_file()
            for parent in output.parents):
        raise ValueError('Output must not modify source package or existing frozen runs')
    spec = config(config_path)
    load_inputs(spec)
    deadline(spec)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'snapshot'
    snapshot.mkdir()
    files = []

    def copy(source, relative):
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        files.append(dict(path=str(relative), sha256=digest(dest)))
        return str(Path('snapshot') / relative)

    for asset, item in spec['price_inputs'].items():
        item['path'] = copy(item['path'], Path('inputs') / f'price_{len(files)}.parquet')
    for i, item in enumerate(spec['flow_inputs']):
        item['path'] = copy(item['path'], Path('inputs') / f'flow_{i}.parquet')
    for source in sorted((ROOT / 'fast_trade').rglob('*')):
        if source.is_file() and '__pycache__' not in source.parts and source.suffix != '.pyc':
            copy(source, source.relative_to(ROOT))
    for name in ('run_daily_flow_events.py', 'audit_deployed_returns.py'):
        copy(ROOT / 'scripts' / name, Path('scripts') / name)
    copy(config_path, Path('original_config.yml'))
    save(snapshot / 'config.json', spec)
    files.append(dict(path='config.json', sha256=digest(snapshot / 'config.json')))
    # Recheck copies against the expected input hashes before committing manifest.
    for item in [*spec['price_inputs'].values(), *spec['flow_inputs']]:
        if digest(output / item['path']) != item['sha256']:
            raise ValueError('Input changed during freeze')
    deadline(spec)
    save(output / 'manifest.json', dict(format_version=1, frozen_at=datetime.now(timezone.utc).isoformat(),
                                        versions=pins(), files=files, caveats=CAVEATS))
    (output / 'manifest.sha256').write_text(digest(output / 'manifest.json') + '\n')
    return output


def validate_run(output):
    if digest(output / 'manifest.json') != (output / 'manifest.sha256').read_text().strip():
        raise ValueError('Manifest checksum mismatch')
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['versions'] != pins():
        raise ValueError('Runtime version pins mismatch')
    snapshot = output / 'snapshot'
    expected = set()
    for item in manifest['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts or str(relative) in expected:
            raise ValueError('Invalid snapshot manifest path')
        expected.add(str(relative))
        target = snapshot / relative
        if target.is_symlink() or digest(target) != item['sha256']:
            raise ValueError(f'Snapshot checksum mismatch: {relative}')
    actual = {str(p.relative_to(snapshot)) for p in snapshot.rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError('Snapshot inventory mismatch')
    spec = json.loads((snapshot / 'config.json').read_text())
    deadline(spec)
    if set(p.name for p in output.iterdir()) != {'snapshot', 'manifest.json', 'manifest.sha256'}:
        raise ValueError('Refuse completed or partial output overwrite; use a new directory')
    return spec


def execute(output, spec):
    events_api, portfolio, analyze = algorithms()
    # Exclusive claim is durable: any interruption leaves an explicitly nonresumable run.
    save(output / 'started.json', dict(started_at=datetime.now(timezone.utc).isoformat()))
    daily, panel = load_inputs(spec, output)
    daily.write_parquet(output / 'selected_flow.parquet')
    results = []
    for delay in spec['signal_extra_delay_days']:
        deadline(spec)
        events = events_api.common_events(events_api.build_events(daily, delay), panel)
        events.write_parquet(output / f'events_delay{delay}.parquet')
        for period, (start, stop) in spec['periods'].items():
            for horizon in spec['holds_days']:
                for policy in spec['policies']:
                    scores = events_api.event_scores(events, panel, policy)
                    for fee in spec['fees_each_side']:
                        deadline(spec)
                        key = f'{period}_{policy}_h{horizon}_d{delay}_fee{fee}'
                        conditional = events_api.conditional_events(events, panel, policy, horizon, start, stop, fee)
                        summary = events_api.conditional_summary(conditional, start, stop)
                        save(output / f'{key}_conditional.json', dict(summary=summary, events=conditional))
                        for cash in spec['initial_cash_scenarios']:
                            deadline(spec)
                            trial = f'{key}_cash{cash}'
                            report, weeks, trades, marks = portfolio.simulate_opportunities(
                                panel, scores, horizon, 0., start, stop, capital=spec['trade_cap'],
                                minimum_trade=spec['minimum_trade'], fee=fee, slippage=spec['slippage_each_side'],
                                initial_cash=cash)
                            equity = np.array([cash, *[r['equity_usd'] for r in marks]])
                            drawdown = 1 - equity / np.maximum.accumulate(equity)
                            report['close_equity_max_drawdown'] = float(np.max(drawdown))
                            report['calendar_total_return'] = float(equity[-1] / cash - 1)
                            audit = analyze(marks, trades, capital=spec['trade_cap'], initial_cash=cash)
                            audit['mean_full_calendar_week_return_on_starting_cash'] = (
                                audit['mean_calendar_week_pnl_usd'] / cash
                                if audit['mean_calendar_week_pnl_usd'] is not None else None)
                            record = dict(trial=trial, period=period, policy=policy, horizon=horizon, delay=delay,
                                          fee=fee, slippage=spec['slippage_each_side'], starting_cash=cash,
                                          portfolio=report, conditional=summary,
                                          conditional_file=f'{key}_conditional.json',
                                          deployed_audit=audit)
                            results.append(record)
                            save(output / f'{trial}.json', dict(**record, weeks=weeks, trades=trades, daily=marks))
                            deadline(spec)  # Retain the finished trial but do not certify an overrun as complete.
    save(output / 'results.json', results)
    primary = [r for r in results if r['policy'] == 'absorption' and r['fee'] == spec['primary_fee']
               and r['starting_cash'] == spec['primary_initial_cash']]
    supported = bool(primary) and all(
        r['portfolio']['total_net_pnl_usd'] > 0 and (r['conditional']['mean_net_return'] or 0) > 0
        for r in primary)
    lines = ['# Frozen absorption mechanism experiment', '',
             f'Descriptive support: {supported}. Selection: none. Automatic 2% qualification: false.',
             f"Primary starting cash: ${spec['primary_initial_cash']}; "
             'target: $30 per calendar week including cash time.',
             f'All {len(results)} funded trials retained; conditional diagnostics shared across cash scenarios.', '',
             *CAVEATS, '', '| Period | Hold | Delay | Cash | Events | Mean net event return | Funded PnL |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in primary:
        mean = row['conditional']['mean_net_return']
        formatted = 'undefined' if mean is None else f'{mean:.4%}'
        lines.append(f"| {row['period']} | {row['horizon']} | {row['delay']} | {row['starting_cash']} | "
                     f"{row['conditional']['events']} | {formatted} | ${row['portfolio']['total_net_pnl_usd']:.2f} |")
    with (output / 'REPORT.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    deadline(spec)
    save(output / 'completion.json', dict(trials=len(results), descriptive_support=supported, selection=None,
                                          primary_initial_cash=spec['primary_initial_cash'],
                                          automatic_two_percent_qualification=False, assets=spec['assets']))
    print(json.dumps(dict(trials=len(results), descriptive_support=supported, output=str(output))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--config', type=Path)
    modes.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if bool(args.config) != bool(args.output):
        parser.error('--output is required only with --config')
    output = (freeze(args.config.resolve(), args.output.resolve()) if args.config else args.run.resolve())
    spec = validate_run(output)
    runner = output / 'snapshot/scripts/run_daily_flow_events.py'
    if Path(__file__).resolve() != runner:
        os.execv(sys.executable, [sys.executable, '-I', '-B', str(runner), '--run', str(output)])
    execute(output, spec)


if __name__ == '__main__':
    main()
