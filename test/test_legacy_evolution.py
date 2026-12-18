import copy
from datetime import datetime, timedelta

import polars as pl
import pytest

from fast_trade.ml.legacy_evolution.compat import atr_stop_loss, run_backtest, translate_strategy


def strategy():
    return {
        'symbol': 'BTC-USD', 'exchange': 'coinbase', 'freq': '1Min',
        'start_date': '2025-06-01', 'end_date': '2025-06-02',
        'base_balance': 1000, 'comission': 0.12, 'lot_size_perc': 1.0,
        'exit_on_end': True,
        'datapoints': [
            {'name': 'atr', 'transformer': 'atr', 'args': [2]},
            {'name': 'atr_stop', 'transformer': 'atr_stop_loss', 'args': [2]},
        ],
        'enter': [['close', '>', 0]], 'exit': [['close', '<', 0]],
        'take_profit': [['close', '>', ['atr_stop', 'add', ['atr', 'mul', 1.5]], 1]],
        'stop_loss_datapoint': 'atr_stop',
    }


def test_translation_preserves_input_and_risk_rules():
    original = strategy()
    saved = copy.deepcopy(original)
    translated = translate_strategy(original)
    assert original == saved
    assert translated['start'] == original['start_date']
    assert 'start_date' not in translated
    assert translated['any_exit'][-1] == ['close', '<=', 'atr_stop']
    assert translated['datapoints'][-1]['args'] == [['atr_stop', 'add', ['atr', 'mul', 1.5]]]


def test_risk_and_inequality_execute_on_polars():
    frame = pl.DataFrame({
        'date': [datetime(2025, 6, 1) + timedelta(minutes=i) for i in range(30)],
        'open': [100.0 + i for i in range(30)],
        'high': [102.0 + i for i in range(30)],
        'low': [99.0 + i for i in range(30)],
        'close': [101.0 + i for i in range(30)],
        'volume': [1.0] * 30,
    })
    config = strategy()
    config['enter'] = [['close', '!=', 'open', 1]]
    result = run_backtest(config, frame)
    assert isinstance(result['df'], pl.DataFrame)
    assert result['summary']['num_trades'] > 0
    assert result['backtest'] == config
    assert atr_stop_loss(pl.DataFrame({'close': [100.0], 'atr': [3.0]}), 2).to_list() == [94.0]


def test_process_evaluation_matches_serial_and_reuses_workers(tmp_path, monkeypatch):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    from fast_trade.ml.legacy_evolution import compat
    from fast_trade.ml.legacy_evolution.evaluation import evaluate_candidate, initialize_worker

    monkeypatch.setenv('ARCHIVE_PATH', str(tmp_path))
    monkeypatch.setenv('POLARS_MAX_THREADS', '1')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '1')
    path = tmp_path / 'coinbase'
    path.mkdir()
    frame = pl.DataFrame({
        'date': [datetime(2025, 6, 1) + timedelta(minutes=i) for i in range(100)],
        'open': [100.0 + i % 8 for i in range(100)],
        'high': [103.0 + i % 8 for i in range(100)],
        'low': [99.0 + i % 8 for i in range(100)],
        'close': [102.0 + i % 8 for i in range(100)],
        'volume': [1.0] * 100,
    })
    frame.write_parquet(path / 'BTC-USD.parquet')
    compat.load_source.cache_clear()
    compat.get_kline.cache_clear()
    base = strategy()
    base['enter'] = [['close', '>', 0]]
    weights = {'equity_final': 0.5, 'trade_quality.profit_factor': 0.2}
    args = (base, weights, {})
    initialize_worker(*args)
    tasks = [({}, float(i)) for i in range(8)]
    expected = list(map(evaluate_candidate, tasks))
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker, initargs=args) as pool:
        actual = list(pool.map(evaluate_candidate, tasks))
        again = list(pool.map(evaluate_candidate, tasks))
    for before, after, repeated in zip(expected, actual, again):
        assert after[0] == pytest.approx(before[0])
        assert repeated[0] == pytest.approx(before[0])
        assert after[1]['oos']['equity_final'] == before[1]['oos']['equity_final']
    compat.load_source.cache_clear()
    compat.get_kline.cache_clear()


def test_local_search_respects_budget_bounds_and_improves():
    from fast_trade.ml.legacy_evolution.genetic_algorithm import GeneticAlgorithm
    from fast_trade.ml.legacy_evolution.models import GeneDefinition, OptimizationConfig

    ga = GeneticAlgorithm.__new__(GeneticAlgorithm)
    ga.genes = [GeneDefinition(name='x', type='int', args=[0, 10])]
    ga.config = OptimizationConfig(local_search_evaluations=8)
    ga._generate_extra_components = lambda candidate: None
    observed = []

    def evaluate(candidates):
        observed.extend(candidates)
        return [(-(c['x'] - 6)**2, {}) for c in candidates]

    ga._evaluate_population = evaluate
    winner, result = ga._local_search({'x': 0}, (-36, {}))
    assert len(observed) <= 8
    assert all(0 <= c['x'] <= 10 and isinstance(c['x'], int) for c in observed)
    assert result[0] > -36
    assert result[0] == -(winner['x'] - 6)**2
