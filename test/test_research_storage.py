from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Barrier

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fast_trade.research.storage import Store


def test_roundtrip_and_search(tmp_path):
    store = Store(tmp_path)
    config = {"assets": ["BTC_USD"], "rule": {"threshold": 5}}
    fingerprints = {"source": "75405f5", "data": {"BTC_USD": "abc"}}
    first = store.start(config, fingerprints)
    assert store.show(first)["status"] == "running"
    tables = {
        "equity": pl.DataFrame({"date": [date(2024, 1, 1)], "value": [100.5]}),
        "trades": pl.DataFrame(schema={"price": pl.Float64}),
    }
    store.finish(first, {"count": 0}, tables)
    store = Store(tmp_path)
    result = store.show(first)
    assert result["id"] == first
    assert result["status"] == "completed"
    assert result["config"] == config
    assert result["fingerprints"] == fingerprints
    assert result["summary"] == {"count": 0}
    assert result["error"] is None
    for name, frame in tables.items():
        assert_frame_equal(store.table(first, name), frame)
    second = store.start({"assets": ["BTCXUSD"]}, {})
    store.fail(second, "bad input")
    failed = store.show(second)
    assert failed["summary"] is None
    assert failed["error"] == "bad input"
    assert store.list() == [failed, result]
    assert store.list("btc_usd") == [result]
    assert store.list("BTC", "failed") == [failed]
    assert store.list("%") == []
    assert store.list("bad input") == []
    with pytest.raises(KeyError):
        store.table(second, "trades")


@pytest.mark.parametrize("failed", [True, False])
def test_terminal_is_immutable(tmp_path, failed):
    store = Store(tmp_path)
    run = store.start({}, {})
    if failed:
        store.fail(run, "original")
    else:
        store.finish(run, {}, {})
    original = store.show(run)
    with pytest.raises(ValueError, match="terminal"):
        store.fail(run, "replacement")
    with pytest.raises(ValueError, match="terminal"):
        store.finish(run, {}, {"trades": pl.DataFrame({"x": [1]})})
    assert store.show(run) == original
    assert not list(tmp_path.glob("*.parquet"))


def test_bad_inputs_and_partial_write(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(KeyError):
        store.show(42)
    with pytest.raises(KeyError):
        store.fail(42, "oops")
    with pytest.raises(KeyError):
        store.finish(42, {}, {})
    with pytest.raises(ValueError):
        store.start({"nan": float("nan")}, {})
    run = store.start({}, {})
    frame = pl.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="Invalid table"):
        store.finish(run, {}, {"valid": frame, "../escape": frame})
    with pytest.raises(ValueError, match="Invalid table"):
        store.table(run, "/outside")
    assert not list(tmp_path.glob("*.parquet"))
    assert store.show(run)["status"] == "running"
    store.fail(run, "invalid table")


def test_write_failure_can_be_recorded(tmp_path, monkeypatch):
    def interrupted_write(self, stream):
        stream.write(b"partial")
        raise OSError("disk full")

    store = Store(tmp_path)
    run = store.start({}, {})
    monkeypatch.setattr(pl.DataFrame, "write_parquet", interrupted_write)
    with pytest.raises(OSError, match="disk full") as failure:
        store.finish(run, {}, {"trades": pl.DataFrame({"x": [1]})})
    store.fail(run, str(failure.value))
    assert store.show(run)["error"] == "disk full"
    assert not list(tmp_path.glob("*.parquet"))


def test_integrity_and_symlink(tmp_path):
    store = Store(tmp_path / "store")
    run = store.start({}, {})
    store.finish(run, {}, {"trial": pl.DataFrame({"x": [1]})})
    path, = store.root.glob("*.parquet")
    target = tmp_path / "outside"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(ValueError, match="Unsafe"):
        store.table(run, "trial")
    path.unlink()
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        store.table(run, "trial")


def test_concurrent_starts_and_competing_finishes(tmp_path):
    barrier = Barrier(4)

    def start(i):
        barrier.wait()
        return Store(tmp_path).start({"i": i}, {})

    def finish(i):
        store = Store(tmp_path)
        barrier.wait()
        try:
            store.finish(run, {"winner": i}, {"trial": pl.DataFrame({"x": [i]})})
            return i
        except ValueError as exc:
            assert "terminal" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(start, range(4)))
        assert len(set(ids)) == 4
        run = ids[0]
        winner, = [i for i in pool.map(finish, range(4)) if i is not None]
    store = Store(tmp_path)
    assert store.show(run)["summary"] == {"winner": winner}
    assert store.table(run, "trial").item() == winner
    assert len(list(tmp_path.glob("*.parquet"))) == 1
