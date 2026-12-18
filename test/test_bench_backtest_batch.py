import datetime as dt

import polars as pl

from scripts import bench_backtest_batch as batch


def candles(length, first, step):
    close = [first + step * index for index in range(length)]
    return pl.DataFrame({
        "date": [dt.datetime(2026, 1, 1) + dt.timedelta(minutes=index) for index in range(length)],
        "open": close,
        "high": [price + 0.5 for price in close],
        "low": [price - 0.5 for price in close],
        "close": close,
        "volume": [10.0] * length,
    })


def test_multi_asset_workload_preserves_asset_identity(tmp_path):
    for symbol in ("AAA", "BBB"):
        candles(50, 100.0, 1.0).write_parquet(tmp_path / f"{symbol}.parquet")

    paths, strategies = batch.build_workload(tmp_path, "unused", "hyperliquid", "1Min")

    assert set(paths) == {"AAA", "BBB"}
    assert len(strategies) == 200
    assert len({strategy["name"] for strategy in strategies}) == 200
    assert sum(strategy["symbol"] == "AAA" for strategy in strategies) == 100
    assert sum(strategy["symbol"] == "BBB" for strategy in strategies) == 100
    assert all(strategy["name"].startswith(strategy["symbol"] + "_") for strategy in strategies)

    _, single = batch.build_workload(tmp_path / "AAA.parquet", "AAA", "hyperliquid", "1Min")
    assert len(single) == 100
    assert single[0]["name"] == "001_ema_cross_0_0"


def test_worker_uses_its_strategys_asset_data(tmp_path, monkeypatch):
    candles(50, 100.0, 1.0).write_parquet(tmp_path / "AAA.parquet")
    candles(80, 200.0, -1.0).write_parquet(tmp_path / "BBB.parquet")
    paths, _ = batch.build_workload(tmp_path, "unused", "hyperliquid", "1Min")
    monkeypatch.setattr(batch, "_CANDLES", {})
    batch._initialize(paths)

    results = {}
    for symbol in paths:
        strategy = batch.generate_strategies(symbol, "hyperliquid", "1Min")[0]
        strategy["exit_on_end"] = False
        results[symbol] = batch._run_one(strategy)

    assert results["AAA"]["strategy"]["symbol"] == "AAA"
    assert results["BBB"]["strategy"]["symbol"] == "BBB"
    assert results["AAA"]["total_tics"] == 50
    assert results["BBB"]["total_tics"] == 80
    assert results["AAA"]["buy_and_hold_perc"] > 0
    assert results["BBB"]["buy_and_hold_perc"] < 0
