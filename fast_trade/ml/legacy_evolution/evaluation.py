"""Picklable evaluations with process-local immutable configuration and data."""

import math

from .compat import get_kline, load_source, run_backtest
from .strategy_modifier import modify_strategy
from .utils import deep_convert_to_numeric

_CONTEXT = None


def initialize_worker(strategy, weights, predefined_sets):
    global _CONTEXT
    _CONTEXT = (strategy, weights, predefined_sets)
    load_source(strategy['symbol'], strategy['exchange'])


def split_backtest(strategy, frame):
    split = int(len(frame) * 0.70)
    inside = run_backtest(strategy, frame.head(split))['summary']
    outside = run_backtest(strategy, frame.slice(split))['summary']
    penalty = 1e6 if outside.get('max_drawdown', 0) > 1.5 * inside.get('max_drawdown', 0) else 0
    return {'is': inside, 'oos': outside, 'penalty': penalty}


def score_candidate(result, fitness, base_balance, bonus=0):
    """Keep legacy reproduction available; gate new searches on usable outcomes."""
    if 'weights' not in fitness:
        score = -result['penalty'] + 0.01 * bonus
        for path, weight in fitness.items():
            value = result['is']
            for key in path.split('.'):
                value = value.get(key, {})
            score += (value if value != {} else 0) * weight
        return score, {'feasible': None, 'rejections': []}

    constraints = fitness.get('constraints', {})
    rejections, deficit = [], 0.0
    for label in ('is', 'oos'):
        metrics = result[label]
        equity = metrics.get('equity_final')
        drawdown = metrics.get('drawdown_metrics', {}).get('max_drawdown_pct')
        trades = metrics.get('num_trades')
        benchmark = metrics.get('buy_and_hold_perc')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (equity, drawdown, trades, benchmark)):
            rejections.append(f'{label}: nonfinite or missing metrics')
            deficit += 1000
            continue
        # Derive net return from actual equity, including when summary return is malformed.
        net_return = 100 * (equity / base_balance - 1)
        minimum_return = 100 * (constraints.get('min_equity_ratio', 1.0) - 1)
        if equity <= 0 or net_return < minimum_return:
            rejections.append(f'{label}: equity below minimum')
            deficit += max(0, minimum_return - net_return) + (100 if equity <= 0 else 0)
        maximum_dd = constraints.get('max_drawdown_pct', 30)
        if abs(drawdown) > maximum_dd:
            rejections.append(f'{label}: drawdown exceeds limit')
            deficit += abs(drawdown) - maximum_dd
        minimum_trades = constraints.get('min_trades', 5)
        if trades < minimum_trades:
            rejections.append(f'{label}: insufficient trades')
            deficit += minimum_trades - trades
        if constraints.get('beat_buy_and_hold', False) and net_return <= benchmark:
            rejections.append(f'{label}: does not beat buy-and-hold')
            deficit += max(0, benchmark - net_return) + 1

    if rejections:
        return -1e6 - min(deficit, 1e5), {'feasible': False, 'rejections': rejections}

    score = 0.0
    for label in ('is', 'oos'):
        metrics = result[label]
        net_return = 100 * (metrics['equity_final'] / base_balance - 1)
        values = {
            'return_perc': net_return,
            'market_adjusted_return': net_return - metrics['buy_and_hold_perc'],
            'drawdown_metrics.max_drawdown_pct': abs(metrics['drawdown_metrics']['max_drawdown_pct']),
            'sharpe_ratio': metrics.get('sharpe_ratio', 0),
        }
        for metric, weight in fitness['weights'].items():
            value = values[metric]
            if not math.isfinite(value):
                return -1.1e6, {'feasible': False, 'rejections': [f'{label}: nonfinite {metric}']}
            score += 0.5 * weight * value
    return score, {'feasible': True, 'rejections': []}


def evaluate_candidate(task):
    solution, bonus = task
    strategy, weights, predefined_sets = _CONTEXT
    modified = deep_convert_to_numeric(modify_strategy(strategy, list(solution.items()), predefined_sets))
    frequency = modified.get('freq') or '1h'
    frame = get_kline(modified['symbol'], modified['exchange'], modified['start_date'],
                      modified['end_date'], str(frequency))
    result = split_backtest(modified, frame)
    fitness, eligibility = score_candidate(result, weights, strategy.get('base_balance', 1000), bonus)
    return fitness, {**result['is'], 'oos': result['oos'], 'diversity_bonus': bonus, **eligibility}
