"""Chronology, physical controls and global scoring barrier checks."""
import json

import numpy as np
import pytest

from fast_trade.ml.adaptive_portfolio import PortfolioPanel
from scripts.run_adaptive_campaign import control_path, evaluate, origin_windows, schedule, shift_months, slice_panel


def panel(days=20, assets=2, start="2023-12-25"):
    dates = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(days, "D"))
    prices = np.full((days, assets), 100., dtype=np.float64)
    targets = np.zeros((days, assets, 50), dtype=np.uint8)
    targets[:, :, 1] = 1
    return PortfolioPanel(dates, prices, prices, targets, np.zeros((days, assets, 4)),
                          tuple(str(a) for a in range(assets)), np.full((days, assets), .5))


def record(origin, seed=1):
    return dict(origin=origin, seed=seed, result=dict(status="completed", winners={
        m: {"genes": [0] * 32 + [4, 4, 0, 0, 3, 0, 0, 4]} for m in ("ga", "random")}))


def test_calendar_windows_reserve_day_and_never_cross_inner():
    from datetime import date

    dates = np.arange("2020-01-01", "2026-10-24", dtype="datetime64[D]")
    windows = origin_windows(dates)
    assert len(windows) == 35
    for window in windows:
        cutoff = np.datetime64(window["cutoff_exclusive"])
        assert np.datetime64(window["origin"]) - cutoff == np.timedelta64(1, "D")
        assert dates[window["panel_stop"] - 1] == cutoff - np.timedelta64(1, "D")
        folds = window["fitness_folds"]
        assert all(a < b for a, b in folds)
        assert all(folds[i][1] == folds[i + 1][0] for i in range(4))
        assert folds[-1][1] == window["inner_bounds"][0]
        assert window["inner_bounds"][1] == window["panel_stop"]
    assert str(shift_months(date(2024, 8, 31), -6)) == "2024-02-29"


def test_truncated_panel_owns_no_future_arrays():
    source = panel()
    truncated = slice_panel(source, stop=10)
    assert len(truncated.dates) == 10
    for name in ("dates", "opens", "closes", "features", "annual_vol", "expert_targets"):
        assert getattr(truncated, name).base is None
        assert not np.shares_memory(getattr(source, name), getattr(truncated, name))


def test_policy_issued_at_previous_close_and_cadence_subsets():
    source = panel(days=100)
    records = [record("2024-01-01"), record("2024-01-31"), record("2024-03-01")]
    _, mapping = schedule(source, records, "ga", 1, 30)
    assert mapping[5] == -1
    assert mapping[6] == 0  # December31 close issues January1 policy.
    assert mapping[35] == 0
    assert mapping[36] == 1
    _, mapping60 = schedule(source, records, "ga", 1, 60)
    assert mapping60[36] == 0
    assert mapping60[66] == 1
    _, mapping90 = schedule(source, records, "ga", 1, 90)
    assert mapping90[-1] == 0


def test_reference_hold_pays_one_entry_and_one_exit():
    source = panel()
    fee, slip = .006, .0002
    result, nav = control_path(source, dict(name="hold", kind="hold", asset=0), 1, 20, fee, slip)
    expected = (1 - fee) * (1 - slip) / ((1 + fee) * (1 + slip))
    assert result["final_equity"] == pytest.approx(expected, abs=1e-12)
    assert result["transaction_count"] == 2
    assert len(nav) == 19
    assert result["cost"] == pytest.approx(1 - expected)
    assert result["max_drawdown_pct"] == pytest.approx(100 * (1 - expected))


def test_reference_cash_exactly_one():
    result, nav = control_path(panel(), dict(name="cash", kind="cash"), 1, 20, .006, .0002)
    assert result["final_equity"] == 1
    assert result["transaction_count"] == result["cost"] == result["utility"] == 0
    assert nav == [1.] * 19


def test_reference_delay_shifts_first_fill_and_calendar_rebalance(monkeypatch):
    from dataclasses import replace
    from scripts import run_portfolio_momentum as reference

    source = panel(days=20, start="2024-01-25")
    prices = source.opens.copy()
    prices[:, 0] += np.arange(20)
    source = replace(source, opens=prices, closes=prices)
    calls = []
    original = reference.rebalance

    def spy(cash, quantities, prices, weights, fee, slip):
        calls.append(int(prices[0] - 100))
        return original(cash, quantities, prices, weights, fee, slip)

    monkeypatch.setattr(reference, "rebalance", spy)
    _, nav = control_path(source, dict(name="equal", kind="equal", cadence="monthly"), 1, 20, .006, .0002, 3)
    assert calls == [4, 10]  # January26/February1 intended fills execute January29/February4.
    assert nav[:3] == [1., 1., 1.]


@pytest.mark.parametrize("records", [[], [record("2024-01-01"), record("2024-01-01")]])
def test_global_selection_barrier_rejects_missing_duplicate_before_panel_read(tmp_path, records):
    from scripts.run_adaptive_campaign import sha

    manifest = dict(pins={}, spec={"seeds": [1]}, data={"windows": [dict(origin="2024-01-01")]})
    (tmp_path / "prepared.json").write_text(json.dumps(manifest))
    selection = dict(prepared_sha256=sha(tmp_path / "prepared.json"), results=records)
    (tmp_path / "selected.json").write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="Incomplete or duplicated"):
        evaluate(tmp_path)


def test_supervised_pair_jobs_freeze_then_automatically_report(tmp_path, monkeypatch):
    """Real spawn workers and PyGAD, synthetic prices only, tiny fixed search."""
    from dataclasses import replace
    import pickle

    from scripts import run_adaptive_campaign as campaign

    source = panel(days=410, start="2023-01-01")
    prices = 100 * np.exp(np.linspace(0, .2, 410))[:, None] * np.ones((1, 2))
    targets = source.expert_targets.copy()
    targets[:, :, 2:] = 1
    source = replace(source, opens=prices, closes=prices, expert_targets=targets)
    full_path = tmp_path / "panel.pickle"
    full_path.write_bytes(pickle.dumps(source, protocol=5))
    windows = []
    for origin in ("2024-01-01", "2024-01-31"):
        cutoff = np.datetime64(origin) - np.timedelta64(1, "D")
        stop = int(np.searchsorted(source.dates, cutoff))
        path = tmp_path / f"{origin}.pickle"
        path.write_bytes(pickle.dumps(campaign.slice_panel(source, stop=stop), protocol=5))
        inner_start = stop - 64
        folds = [[inner_start - 300 + k * 60, inner_start - 300 + (k + 1) * 60] for k in range(5)]
        windows.append(dict(origin=origin, cutoff_exclusive=str(cutoff), panel_stop=stop,
                            panel_path=str(path), panel_sha256=campaign.sha(path),
                            fitness_folds=folds, inner_bounds=[inner_start, stop]))
    search = dict(costs=dict(fee=.006, slip=.0002), workers=2,
                  genetic_algorithm=dict(population=16, generations=2, parents=4, selection="tournament",
                      tournament_size=3, crossover="uniform", mutation="random", mutation_percent_genes=20,
                      keep_elitism=2),
                  execution=dict(cache_capacity=64, elite_capacity=16, checkpoint_every=1, batch_size=8,
                                 max_job_seconds=120, memory_budget_bytes=8 * 2**30))
    spec = dict(seeds=[1], search=search, limitations=["Synthetic verification only"],
                runtime=dict(workers=2, wall_seconds=120, memory_budget_bytes=8 * 2**30,
                             minimum_available_bytes=0, minimum_disk_free_bytes=0),
                evaluation=dict(cadences=[30, 60, 90], neighbor_genes=[32],
                                scenarios={"base": dict(fee=.006, slip=.0002, delay=0),
                                           "delay1": dict(fee=.006, slip=.0002, delay=1)}))
    manifest = dict(pins={}, spec=spec, data=dict(windows=windows, panel_path=str(full_path)))
    campaign.write_json(tmp_path / "prepared.json", manifest)
    monkeypatch.setattr(campaign.os, "nice", lambda _: None)
    result = campaign.run(tmp_path)
    assert result["status"] == "completed"
    selected = json.loads((tmp_path / "selected.json").read_text())
    assert len(selected["results"]) == 2
    assert selected["financial_evaluation_performed"] is False
    assert result["completed_utc"] >= selected["frozen_utc"]
    assert (tmp_path / "report.html").exists()
    assert (tmp_path / "daily_paths.parquet").exists()
    assert result["primary_pairs"][0]["seed"] == 1
    assert campaign.evaluate(tmp_path) == result  # Deterministic completion/recovery path.


def test_prepare_rejects_changed_daily_file_before_reading(tmp_path):
    from scripts import run_adaptive_campaign as campaign

    inputs = tmp_path / "candles"
    inputs.mkdir()
    (inputs / "BTC.parquet").write_bytes(b"modified")
    fingerprints = tmp_path / "inputs.yml"
    fingerprints.write_text("data:\n  BTC: expected\n")
    with pytest.raises(ValueError, match="identity changed: BTC"):
        campaign.prepare_data(tmp_path / "out", inputs, fingerprints)
