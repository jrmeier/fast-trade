from collections import Counter

import polars as pl

from scripts.run_million_search import choose_finalists


def test_finalists_obey_frozen_diversification_and_ignore_later_return_columns():
    selection = {'final_shortlist_limit': 20, 'final_diversification': {
        'max_per_asset_timeframe_family': 1, 'max_per_asset': 4, 'max_per_asset_family': 2}}
    frame = pl.DataFrame([
        {'config_id': f'{symbol}_{family}_{minutes}_{variant}', 'symbol': symbol, 'family': family,
         'minutes': minutes, 'return_pct': 20.0 - variant - 0.1 * symbol_index,
         'max_drawdown_pct': 2.0, 'later_return': variant * 1000.0}
        for symbol_index, symbol in enumerate(['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF'])
        for family in ['ema_cross', 'momentum', 'rsi_reversion']
        for minutes in [5, 15, 30, 60] for variant in range(3)
    ])
    chosen = choose_finalists(frame, selection)
    assert chosen.height == 20
    assert max(Counter(chosen['symbol'].to_list()).values()) <= 4
    assert max(Counter(chosen.select('symbol', 'family').rows()).values()) <= 2
    assert len(set(chosen.select('symbol', 'family', 'minutes').rows())) == 20
    assert chosen['config_id'].str.ends_with('_0').all()
    assert chosen['config_id'].to_list() == choose_finalists(
        frame.reverse().with_columns(-pl.col('later_return')), selection)['config_id'].to_list()
    assert choose_finalists(frame.head(0), selection).is_empty()
