"""Defensive checks on research inputs, artifacts and numerical edge cases."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.research.discovery import candidates, scan, search
from fast_trade.research.forecast import ranked_signals
from fast_trade.research.portfolio import simulate
from fast_trade.research.signals import signals, study
from fast_trade.research.storage import Store


def test_unsafe_storage_paths(tmp_path, monkeypatch):
    path = tmp_path / "runs.sqlite3"
    path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="Unsafe database"):
        Store(tmp_path)
    path.unlink()
    store = Store(tmp_path)
    monkeypatch.setattr(store, "show", lambda _: {"artifacts": {"data": {"file": "../foreign.parquet"}}})
    with pytest.raises(ValueError, match="Unsafe artifact"):
        store.table(1, "data")


def panel(prices):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(len(prices))]
    return {"A": pl.DataFrame(dict(date=days, open=prices, close=prices))}


def test_reject_invalid_studies_and_searches():
    data = panel([1., 0., 1.])
    flags = {"A": np.ones(3, dtype=bool)}
    with pytest.raises(ValueError, match="empty panel"):
        signals({}, dict(family="momentum", lookback=1, trend=3))
    with pytest.raises(ValueError, match="universe"):
        study(data, {}, [1], 0, 0, 1)
    with pytest.raises(ValueError, match="per-side"):
        study(data, flags, [1], -1, 0, 1)
    with pytest.raises(ValueError, match="opens"):
        study(data, flags, [1], 0, 0, 1)
    with pytest.raises(ValueError, match="nonempty"):
        ranked_signals({}, {}, {})
    with pytest.raises(ValueError, match="threshold"):
        ranked_signals(data, {"threshold": np.inf}, {})
    with pytest.raises(ValueError, match="grid"):
        candidates({}, "grid", 1, 42)
    with pytest.raises(ValueError, match="method"):
        search({}, "invalid", 1, 42, float)
    with pytest.raises(ValueError, match="lookback"):
        scan(data, flags, {"lookback": 0})
    assert scan(data, flags, {"lookback": 1}) == []


def test_clustered_events_do_not_support_confidence_interval():
    flags = np.zeros(200, dtype=bool)
    flags[100:102] = True
    rows = study(panel(np.ones(200)), {"A": flags}, [7], 0, 0, 4)
    assert rows[0]["excess_ci95"] is None


@pytest.mark.parametrize("prices, message", [
    ([1., 0., 1.], "opens"),
    ([1., 1e-310, 1.], "position size"),
    ([1., 1., 1e308], "proceeds"),
    ([1e-310, 1., 1.], "nonfinite simulation"),
])
def test_simulation_rejects_bad_prices_and_overflows(prices, message):
    with np.errstate(all="ignore"), pytest.raises(ValueError, match=message):
        simulate(panel(prices), {"A": np.ones(3, bool)}, {"horizon": 1}, 0, 3, 0, 0, 1000, 42)


def test_close_stop_requires_valid_prices():
    data = panel([1., 2., 3.])
    data["A"] = data["A"].with_columns(pl.lit(0.).alias("close"))
    with pytest.raises(ValueError, match="closes"):
        simulate(data, {"A": np.ones(3, bool)}, {"horizon": 1, "stop_loss": .1}, 0, 3, 0, 0, 1000, 42)
