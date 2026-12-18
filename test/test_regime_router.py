"""Synthetic analytical, causality, validation, and fixed-spec router checks."""

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor

from fast_trade.ml import regime_router as router


METHODS = ("mean", "ridge", "analog", "trees", "hmm")


@pytest.fixture
def sample():
    rng = np.random.default_rng(614)
    probability = np.linspace(.05, .95, 100)
    train_x = np.column_stack((rng.normal(size=(100, 3)) * [1, 100, .01], probability, 1 - probability))
    train_y = np.column_stack((np.zeros(100), train_x[:, [0, 3]] @ rng.normal(size=(2, 49))))
    query_x = np.column_stack((rng.normal(size=(7, 3)) * [1, 100, .01], np.arange(1, 8) / 8,
                               1 - np.arange(1, 8) / 8))
    return train_x, train_y, query_x


@pytest.mark.parametrize("method", METHODS)
def test_all_methods_fifty_targets_deterministic_finite_and_immutable(method, sample):
    train_x, train_y, query_x = sample
    originals = [a.copy() for a in sample]
    for values in sample:
        values.setflags(write=False)
    first = router.fit_predict(method, train_x, train_y, query_x, state_columns=(3, 4))
    second = router.fit_predict(method, train_x, train_y, query_x, state_columns=(3, 4))
    assert first.shape == (7, 50) and first.dtype == np.float64
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first[:, 0], 0)
    np.testing.assert_array_equal(first, second)
    for values, original in zip(sample, originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("method", METHODS)
def test_query_prefix_invariant_to_future_perturbation_and_batch_size(method, sample):
    train_x, train_y, query_x = sample
    baseline = router.fit_predict(method, train_x, train_y, query_x, state_columns=[3, 4])
    changed = query_x.copy()
    changed[3:, :3] = [1e8, -1e7, 1e6]
    changed[3:, 3:] = [1, 0]
    perturbed = router.fit_predict(method, train_x, train_y, changed, state_columns=[3, 4])
    prefix = router.fit_predict(method, train_x, train_y, query_x[:3], state_columns=[3, 4])
    single = router.fit_predict(method, train_x, train_y, query_x[1:2], state_columns=[3, 4])
    np.testing.assert_allclose(baseline[:3], perturbed[:3], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(baseline[:3], prefix, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(baseline[1:2], single, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_masked_fit_is_invariant_to_unmatured_and_outside_lookback_rows(method, sample):
    train_x, train_y, query_x = sample
    mask = router.temporal_train_mask(np.arange(100), horizon=5, forecast_start=75, lookback_days=40)
    np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(35, 71))
    baseline = router.fit_predict(method, train_x[mask], train_y[mask], query_x, state_columns=[3, 4])
    future_x, future_y = train_x.copy(), train_y.copy()
    future_x[~mask, :3] = 1e8
    future_x[~mask, 3:] = [0, 1]
    future_y[~mask, 1:] = -1e9
    changed = router.fit_predict(method, future_x[mask], future_y[mask], query_x, state_columns=[3, 4])
    np.testing.assert_array_equal(baseline, changed)


@pytest.mark.parametrize("method", METHODS)
def test_empty_query_and_single_observation_cash_only_target(method, sample):
    train_x, train_y, query_x = sample
    empty = router.fit_predict(method, train_x, train_y, query_x[:0], state_columns=np.array([3, 4]))
    assert empty.shape == (0, 50) and empty.dtype == np.float64
    cash = router.fit_predict(method, np.ones((1, 1)), np.zeros((1, 1)), np.ones((2, 1)),
                              state_columns=[0], seed=np.int64(20261024))
    np.testing.assert_array_equal(cash, np.zeros((2, 1)))


def test_mean_is_unconditional_training_mean():
    got = router.fit_predict("mean", np.array([[100], [-2], [50]]),
                             np.array([[0, -3, 2], [0, 4, 8], [0, 5, -1]]), np.array([[1e9], [-1e9]]))
    np.testing.assert_array_equal(got, [[0, 2, 3], [0, 2, 3]])


def test_ridge_has_analytical_train_only_scaling_intercept_and_alpha():
    # Training standardized sum of squares is 3; alpha 100 gives denominator 103.
    # A constant training feature has zero coefficient even for a large query value.
    train_x = np.array([[99, 7], [100, 7], [101, 7]])
    train_y = np.array([[0, 3, -6], [0, 5, -10], [0, 7, -14]])
    query_x = np.array([[102, 1e8], [98, -1e8], [1e9, 7]])
    got = router.fit_predict("ridge", train_x, train_y, query_x)
    expected = 5 + (query_x[:, 0] - 100) * 6 / 103
    np.testing.assert_allclose(got[:, 1], expected, rtol=1e-13)
    np.testing.assert_allclose(got[:, 2], -2 * expected, rtol=1e-13)


def test_analog_train_scaling_uniform_weights_and_stable_boundary_ties():
    # All 40 distances tie after training-only scaling. First 32 means 20 A + 12 B.
    # Raw distances (or a scaler contaminated by the second query) favor B instead.
    train_x = np.repeat([[0., 100.], [10., 0.]], 20, axis=0)
    train_y = np.column_stack((np.zeros(40), np.repeat([1., 10.], 20)))
    query_x = np.array([[0., 0.], [1e8, 0.]])
    got = router.fit_predict("analog", train_x, train_y, query_x)
    assert got[0, 1] == (20 + 12 * 10) / 32
    np.testing.assert_array_equal(got, router.fit_predict("analog", train_x, train_y, query_x))
    scale, offset = np.array([100., .01]), np.array([-1000., 10.])
    np.testing.assert_array_equal(
        got, router.fit_predict("analog", train_x * scale + offset, train_y, query_x * scale + offset),
    )


def test_analog_nearest_thirty_two_and_small_training_neighbor_cap():
    train_x = np.arange(64.)[:, None]
    train_y = np.column_stack((np.zeros(64), train_x[:, 0], -train_x[:, 0]))
    got = router.fit_predict("analog", train_x, train_y, np.array([[0.], [63.]]))
    np.testing.assert_array_equal(got, [[0, 15.5, -15.5], [0, 47.5, -47.5]])
    small = router.fit_predict("analog", np.array([[0], [1], [9]]),
                               np.array([[0, 1], [0, 9], [0, 20]]), np.array([[0], [100]]))
    np.testing.assert_array_equal(small, [[0, 10], [0, 10]])


def test_hmm_analytical_soft_counts_shrinkage_mixture_and_unseen_state():
    train_x = np.zeros((3, 5))
    query_x = np.zeros((4, 5))
    columns = [4, 1, 3]
    train_x[:, columns] = [[1, 0, 0], [.5, .5, 0], [0, 1, 0]]
    query_x[:, columns] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.25, .5, .25]]
    train_y = np.array([[0, 6, -3], [0, 0, 3], [0, -6, 6]])
    # Global mean = [0,0,2]; effective state counts = [1.5,1.5,0].
    expected = np.array([[0, 12 / 43, 77 / 43], [0, -12 / 43, 95 / 43], [0, 0, 2],
                         [0, -3 / 43, .25 * 77 / 43 + .5 * 95 / 43 + .5]])
    got = router.fit_predict("hmm", train_x, train_y, query_x, state_columns=columns)
    np.testing.assert_allclose(got, expected, rtol=1e-14)
    train_x[:, [0, 2]] = [[1e8, -2e8], [-1e7, 3e8], [4e7, 9e8]]
    query_x[:, [0, 2]] = [-1e9, 1e9]
    np.testing.assert_array_equal(got, router.fit_predict("hmm", train_x, train_y, query_x, state_columns=columns))
    np.testing.assert_allclose(
        got, router.fit_predict("hmm", train_x, train_y, query_x, state_columns=columns[::-1]), rtol=1e-14,
    )


def test_hmm_single_state_reduces_to_global_mean():
    got = router.fit_predict("hmm", np.ones((3, 1)), np.array([[0, 3], [0, 6], [0, -3]]),
                             np.ones((2, 1)), state_columns=[0])
    np.testing.assert_array_equal(got, [[0, 2], [0, 2]])


@pytest.mark.parametrize("rows,leaf", [(9, 10), (200, 10), (201, 11)])
def test_trees_fixed_parameters_raw_training_rows_and_leaf_floor(monkeypatch, rows, leaf):
    fitted = []

    class RecordingTrees(ExtraTreesRegressor):
        def fit(self, values, targets):
            fitted.append((self, values.copy()))
            return super().fit(values, targets)

    monkeypatch.setattr(router, "ExtraTreesRegressor", RecordingTrees)
    train_x = np.arange(rows * 2, dtype=float).reshape(rows, 2) + 100
    train_y = np.column_stack((np.zeros(rows), np.arange(rows) ** 2, -np.arange(rows)))
    got = router.fit_predict("trees", train_x, train_y, train_x[[0, -1]], seed=2**32 - 1)
    model, used_x = fitted[0]
    parameters = model.get_params()
    for name, value in {"n_estimators": 256, "max_depth": 5, "min_samples_leaf": leaf,
                        "max_features": 1.0, "random_state": 2**32 - 1, "n_jobs": 1}.items():
        assert parameters[name] == value
    np.testing.assert_array_equal(used_x, train_x)
    assert len(model.estimators_) == 256
    assert all(tree.get_depth() <= 5 for tree in model.estimators_)
    if rows == 9:
        np.testing.assert_allclose(got, np.tile(train_y.mean(axis=0), (2, 1)), rtol=1e-14)
    else:
        assert got[0, 1] < got[1, 1]


@pytest.mark.parametrize("method", ["MEAN", "forest", "", None, 3, ["mean"]])
def test_invalid_method(method, sample):
    with pytest.raises(ValueError, match="method"):
        router.fit_predict(method, *sample)


@pytest.mark.parametrize("name,index", [("train_x", 0), ("train_y", 1), ("query_x", 2)])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_reject_nonfinite_inputs(name, index, bad, sample):
    values = list(sample)
    values[index][0, 0] = bad
    with pytest.raises(ValueError, match=name + ".*finite"):
        router.fit_predict("mean", *values)


@pytest.mark.parametrize("bad", [np.array(1), np.ones(3), np.ones((2, 2, 2)),
                                 np.ones((2, 2), dtype=complex), np.ones((2, 2), dtype=bool),
                                 np.array([["1"]]), np.array([[None]], dtype=object)])
def test_reject_nonmatrix_and_nonreal_inputs(bad, sample):
    with pytest.raises(ValueError, match="two-dimensional real"):
        router.fit_predict("mean", bad, sample[1], sample[2])


@pytest.mark.parametrize("index,shape,message", [
    (0, (0, 5), "nonempty"), (0, (100, 0), "nonempty"), (1, (100, 0), "nonempty"),
    (1, (99, 50), "must match"), (1, (0, 50), "must match"), (2, (3, 4), "must match"),
])
def test_reject_incompatible_shapes(index, shape, message, sample):
    values = list(sample)
    values[index] = np.zeros(shape)
    with pytest.raises(ValueError, match=message):
        router.fit_predict("mean", *values)


def test_reject_nonzero_cash_targets(sample):
    sample[1][20, 0] = np.finfo(float).tiny
    with pytest.raises(ValueError, match="zero cash"):
        router.fit_predict("mean", *sample)


@pytest.mark.parametrize("seed", [None, True, np.bool_(False), 1.5, -1, 2**32])
def test_reject_invalid_seed(seed, sample):
    with pytest.raises(ValueError, match="seed"):
        router.fit_predict("mean", *sample, seed=seed)


@pytest.mark.parametrize("columns", [None, [], 0, [[0, 1]], [0., 1.], [True, False], [-1, 1], [0, 5],
                                     [0, 0], np.array([2**64 - 1], dtype=np.uint64)])
def test_hmm_requires_explicit_valid_unique_state_columns(columns, sample):
    with pytest.raises(ValueError, match="state_columns"):
        router.fit_predict("hmm", *sample, state_columns=columns)


@pytest.mark.parametrize("index", [0, 2])
@pytest.mark.parametrize("bad", [[-.1, 1.1], [1.1, 0], [.4, .4], [0, 0]])
def test_hmm_rejects_invalid_probability_rows(index, bad, sample):
    sample[index][0, 3:] = bad
    with pytest.raises(ValueError, match="probabilities"):
        router.fit_predict("hmm", *sample, state_columns=[3, 4])


def test_empty_query_still_validates_hmm_states(sample):
    train_x, train_y, query_x = sample
    with pytest.raises(ValueError, match="state_columns"):
        router.fit_predict("hmm", train_x, train_y, query_x[:0])


@pytest.mark.parametrize("method", ["mean", "ridge", "analog", "trees"])
def test_non_hmm_methods_ignore_state_column_selection(method, sample):
    np.testing.assert_array_equal(router.fit_predict(method, *sample),
                                  router.fit_predict(method, *sample, state_columns=[-100]))


def test_nonfinite_predictions_rejected_even_with_finite_inputs():
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="Nonfinite predicted"):
        router.fit_predict("mean", np.ones((2, 1)), np.array([[0, 1e308], [0, 1e308]]), np.ones((1, 1)))


def test_analog_rejects_overflowing_distances_instead_of_arbitrary_neighbors():
    with pytest.raises(ValueError, match="Nonfinite analog distances"):
        router.fit_predict("analog", np.array([[-1.], [1.]]), np.array([[0, 1], [0, 2]]), np.array([[1e200]]))


def test_choose_expert_positive_only_first_tie_and_empty_queries():
    predicted = np.array([[0, 1, 1], [0, 0, 0], [0, -1, -2], [-2, -1, -3],
                          [0, 1e-300, -1], [2, 2, 0], [0, -1, 4]])
    before = predicted.copy()
    chosen = router.choose_expert(predicted)
    np.testing.assert_array_equal(chosen, [1, 0, 0, 0, 1, 0, 2])
    np.testing.assert_array_equal(predicted, before)
    assert chosen.dtype.kind in "iu"
    empty = router.choose_expert(np.empty((0, 3)))
    assert empty.shape == (0,) and empty.dtype.kind in "iu"


@pytest.mark.parametrize("bad", [np.empty((2, 0)), np.empty((0, 0)), np.ones(3),
                                 np.array([[0, np.nan]]), np.array([[0, np.inf]]),
                                 np.array([[0, -np.inf]]), np.array([[1j]])])
def test_choose_expert_rejects_invalid_predictions(bad):
    with pytest.raises(ValueError):
        router.choose_expert(bad)


def test_temporal_mask_inclusive_boundaries_default_lookback_and_order():
    starts = np.array([500, 405, 404, 1480, 1481, 1500, 2000, -1, 1480], dtype=np.int64)
    before = starts.copy()
    got = router.temporal_train_mask(starts, np.int64(20), np.int64(1500))
    np.testing.assert_array_equal(got, [True, True, False, True, False, False, False, False, True])
    np.testing.assert_array_equal(starts, before)
    assert got.dtype == bool
    assert router.temporal_train_mask(np.array([], dtype=int), 1, 0).shape == (0,)
    assert not router.temporal_train_mask(starts, 20, 1500, lookback_days=0).any()
    assert not router.temporal_train_mask(starts, 20, 1500, lookback_days=19).any()
    np.testing.assert_array_equal(router.temporal_train_mask(np.array([-6, -5, -4, -3]), 2, -2, 3),
                                  [False, True, True, False])


@pytest.mark.parametrize("dtype,starts,horizon,origin,lookback,expected", [
    (np.int64, [2**63 - 2, 2**63 - 1], 2, 2**63 - 1, 100, [False, False]),
    (np.int64, [-2**63, -2**63 + 1], 1, -2**63 + 1, 100, [True, False]),
    (np.uint64, [0, 1, 2**64 - 1], 2, 1, 100, [False, False, False]),
    (np.uint64, [2**64 - 2, 2**64 - 1], 1, 2**64, 2, [True, True]),
    (np.int64, [0, 1], 10**30, 10**30, 10**30, [True, False]),
])
def test_temporal_mask_never_wraps_integer_arithmetic(dtype, starts, horizon, origin, lookback, expected):
    np.testing.assert_array_equal(router.temporal_train_mask(np.array(starts, dtype=dtype), horizon, origin, lookback),
                                  expected)


@pytest.mark.parametrize("starts", [np.array(1), np.ones((2, 1), dtype=int), np.ones(3),
                                    np.array([True]), np.array(["1"]), np.array([None], dtype=object)])
def test_temporal_mask_rejects_noninteger_or_nonvector_starts(starts):
    with pytest.raises(ValueError, match="starts"):
        router.temporal_train_mask(starts, 1, 100)


@pytest.mark.parametrize("name,value", [("horizon", 0), ("horizon", -1), ("horizon", 1.5),
                                        ("horizon", True), ("forecast_start", 1.5), ("forecast_start", False),
                                        ("lookback_days", -1), ("lookback_days", 1.5),
                                        ("lookback_days", np.bool_(True))])
def test_temporal_mask_rejects_invalid_integer_parameters(name, value):
    kwargs = dict(horizon=1, forecast_start=100, lookback_days=1095)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        router.temporal_train_mask(np.array([1, 2, 3]), **kwargs)
