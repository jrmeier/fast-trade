"""Translate legacy dates and risk rules without changing the core backtester."""

import copy
from functools import lru_cache

import polars as pl

from fast_trade.paths import archive_root
from fast_trade.run_backtest import run_backtest as current_backtest
from fast_trade.transformers_map import transformers_map
from fast_trade.utils import ensure_date_column, resample_ohlcv


def atr_stop_loss(frame, factor):
    return frame['close'] - float(factor) * frame['atr']


def expression(frame, value):
    if isinstance(value, list):
        left, operator, right = value
        a, b = expression(frame, left), expression(frame, right)
        if operator == 'add':
            return a + b
        if operator == 'sub':
            return a - b
        if operator == 'mul':
            return a * b
        if operator == 'div':
            return a / b
        if operator == 'ne':
            return (a != b).cast(int)
        raise ValueError(f'Unsupported legacy arithmetic: {operator}')
    if isinstance(value, str):
        return frame[value]
    return value


transformers_map['atr_stop_loss'] = atr_stop_loss
transformers_map['legacy_expression'] = expression


@lru_cache(maxsize=24)
def get_kline(symbol, exchange, start, end, freq):
    # Preserve the original archive reader's aggregation and date handling.
    # Each process reads its local source once and caches each resampled frame.
    return resample_ohlcv(load_source(symbol, exchange), freq)


@lru_cache(maxsize=1)
def load_source(symbol, exchange):
    root = archive_root()
    source = root / exchange / f'{symbol}.parquet'
    return ensure_date_column(pl.read_parquet(source))


def translate_strategy(strategy):
    strategy = copy.deepcopy(strategy)
    strategy['start'] = strategy.pop('start_date')
    strategy['stop'] = strategy.pop('end_date')
    risk_exits = strategy.pop('take_profit', []) or []
    stop = strategy.pop('stop_loss_datapoint', None)
    if stop:
        risk_exits.append(['close', '<=', stop])
    for rule in risk_exits:
        for index in (0, 2):
            if isinstance(rule[index], list):
                name = f'legacy_risk_{len(strategy["datapoints"])}'
                strategy['datapoints'].append({
                    'name': name, 'transformer': 'legacy_expression', 'args': [rule[index]],
                })
                rule[index] = name
    strategy['any_exit'] = (strategy.get('any_exit') or []) + risk_exits
    for group in ('enter', 'exit', 'any_enter', 'any_exit'):
        for rule in strategy.get(group, []) or []:
            if rule[1] == '!=':
                name = f'legacy_ne_{len(strategy["datapoints"])}'
                strategy['datapoints'].append({
                    'name': name, 'transformer': 'legacy_expression',
                    'args': [[rule[0], 'ne', rule[2]]],
                })
                rule[:3] = [name, '=', 1]
    return strategy


def run_backtest(backtest, df):
    result = current_backtest(translate_strategy(backtest), df=df)
    # Reporting and local search in the original engine still expect legacy dates.
    result['backtest'] = copy.deepcopy(backtest)
    return result
