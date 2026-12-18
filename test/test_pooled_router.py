"""Synthetic date alignment, exclusion, as-of timing and reproduction checks."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "pooled_router_runner", Path(__file__).parents[1] / "scripts/run_pooled_router.py")
router = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = router
spec.loader.exec_module(router)


def asset(symbol, first=0, size=700, features=3):
    days = np.arange(first, first + size, dtype=np.int64)
    rng = np.random.default_rng(182 + first)
    raw = rng.normal(size=(size, features))
    raw[:, 0] = days
    labels = {}
    for h in (30, 60, 90):
        metrics = np.zeros((size, 50, 4))
        metrics[:, 1:, 0] = rng.normal(0, .03, (size, 49))
        metrics[:, 1:, 1] = rng.uniform(0, .01, (size, 49))
        labels[h] = metrics
    eligible = np.ones(size, bool)
    eligible[0] = False
    return router.AssetInputs(symbol, days, raw, eligible, labels)


@pytest.mark.parametrize("horizon", [30, 60, 90])
def test_maturity_uses_actual_dates_and_equality(horizon):
    origin = 600
    # Make origin-H Monday: NumPy epoch day4 is Monday.
    origin += (4 - (origin - horizon) % 7) % 7
    a = asset("A", 0)
    b = asset("B", 140)
    for x in (a, b):
        selected = router.training_indices(x, horizon, origin, lookback=300)
        actual = x.days[selected]
        assert origin - horizon in actual
        assert np.all(actual + horizon <= origin)
        assert np.all(actual >= origin - 300)
        assert np.all(actual % 7 == 4)
    a_dates = a.days[router.training_indices(a, horizon, origin, 300)]
    b_dates = b.days[router.training_indices(b, horizon, origin, 300)]
    np.testing.assert_array_equal(a_dates, b_dates)
    assert router.training_indices(a, horizon, origin, 300)[0] != router.training_indices(b, horizon, origin, 300)[0]


def test_donor_exclusion_and_prior_close_rows():
    assets = {"A": asset("A"), "B": asset("B", 100)}
    selected = {s: router.training_indices(a, 60, 650) for s, a in assets.items()}
    x, y, counts = router.donor_matrix(assets, selected, "A", router.POLICIES[2], 60)
    assert counts["A"] == 0 and counts["B"] == len(selected["B"])
    np.testing.assert_array_equal(x, assets["B"].raw[selected["B"] - 1])
    expected = assets["B"].labels[60][selected["B"]]
    np.testing.assert_array_equal(y, expected[:, :, 0] - .5 * expected[:, :, 1])
    np.testing.assert_array_equal(y[:, 0], 0)


def test_ineligible_and_incomplete_historical_rows_excluded():
    a = asset("A")
    a.eligible[396] = False
    a.labels[60][403, 2, 1] = np.nan
    a.raw[409] = np.nan  # Monday410 uses prior-close row409.
    selected = router.training_indices(a, 60, 650)
    assert not set((396, 403, 410)) & set(selected)


def test_same_asset_finite_predictions_equal_original_estimator():
    a = asset("A")
    assets = {"A": a, "B": asset("B", 80)}
    chosen = router.training_indices(a, 60, 650)
    metrics = a.labels[60][chosen]
    y = metrics[:, :, 0] - .5 * metrics[:, :, 1]
    expected = router.fit_predict("trees", a.raw[chosen - 1], y, a.raw[649:650], seed=router.SEED)[0]
    records, predicted = router.predict_date(assets, 60, 650, [("A", 650)])
    assert all(r["status"] == "fitted" for r in records)
    np.testing.assert_array_equal(predicted[0][2][0], expected)


def test_query_prior_close_and_pooled_single_batch(monkeypatch):
    assets = {"A": asset("A"), "B": asset("B", 100)}
    calls = []

    def capture(method, x, y, query, **kwargs):
        calls.append((x.copy(), query.copy()))
        return np.zeros((len(query), 50))
    monkeypatch.setattr(router, "fit_predict", capture)
    records, _ = router.predict_date(assets, 60, 650, [("A", 650), ("B", 550)])
    assert len(calls) == 5  # Two same, two LTO, one shared pooled model.
    assert sum(len(q) == 2 for _, q in calls) == 1
    assert all(np.all(q[:, 0] == 649) for _, q in calls)
    assert all(np.all(x[:, 0] <= 589) for x, _ in calls)
    assert all(r["query_feature_date"] == router.day_string(649) for r in records)


def test_no_future_query_or_training_contamination(monkeypatch):
    assets = {"A": asset("A"), "B": asset("B", 100)}

    def prediction(method, x, y, query, **kwargs):
        values = y.mean(axis=0) + query[:, :1] * 1e-8
        values[:, 0] = 0
        return values
    monkeypatch.setattr(router, "fit_predict", prediction)
    before = router.predict_date(assets, 60, 650, [("A", 650)])[1][0][2]
    for a in assets.values():
        a.raw[a.days >= 650] = 1e20
        a.labels[60][a.days + 60 > 650, :, :] = np.nan
    after = router.predict_date(assets, 60, 650, [("A", 650)])[1][0][2]
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("ineligible", [True, False])
def test_original_target_eligibility_gates_every_policy(monkeypatch, ineligible):
    assets = {"A": asset("A"), "B": asset("B", 100)}
    if ineligible:
        assets["A"].eligible[650] = False
    else:
        assets["A"].eligible[:] = False
        assets["A"].eligible[650] = True
    monkeypatch.setattr(router, "fit_predict", lambda *a, **k: pytest.fail("Ineligible target must never fit"))
    records, predictions = router.predict_date(assets, 60, 650, [("A", 650)])
    assert len(records) == 3 and all(r["status"] == "cash_fallback" for r in records)
    np.testing.assert_array_equal(predictions[0][2], 0)


def test_failed_predictions_retained_as_cash(monkeypatch):
    assets = {"A": asset("A"), "B": asset("B", 100)}

    def failed(*args, **kwargs):
        raise ValueError("synthetic failure")
    monkeypatch.setattr(router, "fit_predict", failed)
    records, predicted = router.predict_date(assets, 60, 650, [("A", 650)])
    assert all(r["status"] == "cash_fallback" and r["reason"] == "fit_or_prediction_failed" and
               "synthetic failure" in r["error"] for r in records)
    np.testing.assert_array_equal(predicted[0][2], 0)


def test_target_exclusion_immune_to_target_labels(monkeypatch):
    assets = {"A": asset("A"), "B": asset("B", 100)}

    def means(method, x, y, query, **kwargs):
        return np.tile(y.mean(axis=0), (len(query), 1))
    monkeypatch.setattr(router, "fit_predict", means)
    old = router.predict_date(assets, 60, 650, [("A", 650)])[1][0][2]
    assets["A"].labels[60][:, 1:, 0] += 100
    new = router.predict_date(assets, 60, 650, [("A", 650)])[1][0][2]
    np.testing.assert_array_equal(old[2], new[2])
    assert not np.array_equal(old[1], new[1])


def test_bad_origin_date_rejected():
    with pytest.raises(ValueError, match="exact retained UTC"):
        router.predict_date({"A": asset("A")}, 60, 650, [("A", 649)])
