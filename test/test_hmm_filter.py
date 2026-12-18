"""Independent endpoint, streaming, feature-causality and numerical-guard checks."""

import copy
import warnings
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from fast_trade.ml import hmm_filter as hf


START = datetime(2017, 1, 1)


def feature_frame(values, offset=0):
    values = np.asarray(values, float)
    return pl.DataFrame({"date": [START + timedelta(days=offset + i) for i in range(len(values))],
                         **{c: values[:, j] for j, c in enumerate(hf.FEATURE_COLUMNS)}})


def candles(n=80, volume=None):
    rng = np.random.default_rng(271)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .01, n)))
    opening = close * 1.001
    return pl.DataFrame({"date": [START + timedelta(days=i) for i in range(n)], "open": opening,
                         "high": opening * 1.02, "low": close * .98, "close": close,
                         "volume": np.exp(rng.normal(3, .4, n)) if volume is None else volume})


@pytest.fixture
def manual():
    raw_means = np.array([[.002, .04, .03, .1, .2], [-.003, .01, .01, -.1, -.2]])
    rng = np.random.default_rng(179)
    x = raw_means[np.arange(24) % 2] + rng.normal(0, [.001, .002, .002, .02, .05], (24, 5))
    scaler = StandardScaler().fit(x)
    hmm = GaussianHMM(n_components=2, covariance_type="diag", init_params="", params="")
    hmm.n_features = 5
    hmm.means_ = scaler.transform(raw_means)
    hmm.covars_ = np.array([[.6, 1., .8, .4, 1.2], [1., .8, .7, .9, .5]])
    hmm.startprob_ = np.array([.6, .4])
    hmm.transmat_ = np.array([[.8, .2], [.15, .85]])
    order = np.array([1, 0])
    scaled = scaler.transform(x)
    # At the LAST observation, the backward pass has no future and equals filtering.
    probabilities = np.array([hmm.predict_proba(scaled[:i + 1])[-1, order] for i in range(len(x))])
    train = feature_frame(x)
    model = hf.FilterModel(scaler, hmm, order, raw_means[order], train["date"], probabilities,
                           probabilities[-1].copy(), pl.DataFrame(), 11, hmm.score(scaled), True,
                           5, 200, False, .0001)
    test = feature_frame(x[:15] + [.001, .001, .001, .01, .02], offset=len(x))
    return model, train, test


def test_features_have_exact_causal_arithmetic_and_no_fabricated_warmup():
    frame = candles()
    got = hf.make_causal_features(frame)
    log_close, log_volume = np.log(frame["close"].to_numpy()), np.log1p(frame["volume"].to_numpy())
    returns = np.diff(log_close)
    assert got.columns == ["date", *hf.FEATURE_COLUMNS]
    assert got["log_return"][0] is None
    for column in ("realized_vol", "momentum20", "volume_z"):
        assert got[column].head(20).null_count() == 20
    assert got["realized_vol"][20] == pytest.approx(returns[:20].std(ddof=1))
    assert got["momentum20"][20] == pytest.approx(log_close[20] - log_close[0])
    assert got["range_pct"][20] == pytest.approx((frame["high"][20] - frame["low"][20]) / frame["close"][20])
    assert got["volume_z"][20] == pytest.approx((log_volume[20] - log_volume[:20].mean()) / log_volume[:20].std())
    constant = hf.make_causal_features(candles(volume=np.ones(80) * 5))
    assert constant["volume_z"].head(20).null_count() == 20
    assert (constant["volume_z"].slice(20) == 0).all()
    with pytest.raises(ValueError, match="warmup"):
        hf.fit_filter(got)


def test_feature_prefix_future_invariance_and_price_scale_invariance():
    frame = candles()
    before = hf.make_causal_features(frame)
    future = frame.with_columns([pl.when(pl.int_range(pl.len()) >= 50).then(pl.col(c) * 10)
                                 .otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close", "volume")])
    assert before.head(50).equals(hf.make_causal_features(future).head(50))
    assert before.head(35).equals(hf.make_causal_features(frame.head(35)))
    scaled = frame.with_columns([pl.col(c) * 123 for c in ("open", "high", "low", "close")])
    np.testing.assert_allclose(before.select(hf.FEATURE_COLUMNS).to_numpy(),
                               hf.make_causal_features(scaled).select(hf.FEATURE_COLUMNS).to_numpy(),
                               equal_nan=True, atol=1e-12)


def test_cold_filter_matches_last_smoothed_probability_of_every_prefix(manual):
    model, _, test = manual
    got = hf.filter_probabilities(model, test, continuation=False)
    x = model.scaler.transform(test.select(hf.FEATURE_COLUMNS).to_numpy())
    expected = np.array([model.hmm.predict_proba(x[:i + 1])[-1, model.state_order] for i in range(len(x))])
    np.testing.assert_allclose(got, expected, atol=1e-12)
    np.testing.assert_allclose(got.sum(axis=1), 1, atol=1e-14)


def test_continuation_matches_concatenated_filter_and_one_initial_transition(manual):
    model, train, test = manual
    got = hf.filter_probabilities(model, test)
    all_features = pl.concat([train, test])
    np.testing.assert_allclose(got, hf.filter_probabilities(model, all_features, False)[len(train):], atol=1e-12)
    order = model.state_order
    emissions = model.hmm._compute_log_likelihood(model.scaler.transform(test.select(hf.FEATURE_COLUMNS).to_numpy()))
    prior = model.last_posterior @ model.hmm.transmat_[np.ix_(order, order)]
    expected = prior * np.exp(emissions[0, order] - emissions[0, order].max())
    np.testing.assert_allclose(got[0], expected / expected.sum(), atol=1e-12)


def test_filter_prefix_future_invariance_and_model_immutability(manual):
    model, _, test = manual
    before = copy.deepcopy(model)
    result = hf.filter_probabilities(model, test)
    changed = test.with_columns([pl.when(pl.int_range(pl.len()) >= 7).then(pl.col(c) + 100)
                                .otherwise(pl.col(c)).alias(c) for c in hf.FEATURE_COLUMNS])
    np.testing.assert_array_equal(result[:7], hf.filter_probabilities(model, changed)[:7])
    np.testing.assert_array_equal(result[:7], hf.filter_probabilities(model, test.head(7)))
    np.testing.assert_array_equal(result, hf.filter_probabilities(model, test))
    for name in ("state_order", "last_posterior", "training_probabilities", "raw_state_means"):
        np.testing.assert_array_equal(getattr(model, name), getattr(before, name))
    np.testing.assert_array_equal(model.scaler.mean_, before.scaler.mean_)
    np.testing.assert_array_equal(model.hmm.transmat_, before.hmm.transmat_)
    assert hf.filter_probabilities(model, test.head(0)).shape == (0, 2)


def synthetic_training():
    rng = np.random.default_rng(718)
    states = np.repeat(np.arange(3), 60)
    means = np.array([[.001, .01, .02, .03, 0], [-.002, .03, .05, -.04, .3], [.003, .06, .08, .02, -.4]])
    return feature_frame(means[states] + rng.normal(0, [.003, .001, .004, .02, .5], (180, 5)))


def test_synthetic_fit_train_only_scaling_state_order_and_conservation():
    features = synthetic_training()
    with warnings.catch_warnings(record=True):
        model = hf.fit_filter(features, n_iter=60)
    raw = model.scaler.inverse_transform(model.hmm.means_)
    expected_order = np.argsort(raw[:, 1], kind="stable")
    np.testing.assert_array_equal(model.state_order, expected_order)
    np.testing.assert_allclose(model.raw_state_means, raw[expected_order])
    assert np.all(np.diff(model.raw_state_means[:, 1]) >= 0)
    np.testing.assert_allclose(model.scaler.mean_, features.select(hf.FEATURE_COLUMNS).to_numpy().mean(axis=0))
    np.testing.assert_allclose(model.training_probabilities, hf.filter_probabilities(model, features, False), atol=1e-12)
    np.testing.assert_allclose(model.training_probabilities.sum(axis=1), 1, atol=1e-14)
    assert model.training_dates.equals(features["date"])
    assert model.train_log_likelihood == model.diagnostics["likelihood"].max()
    assert np.isfinite(model.train_log_likelihood)


def install_seed_factory(monkeypatch, template, scores, failures=None, history=(-100., -99.9995), iterations=3):
    failures, fitted = failures or {}, []

    def factory(**kwargs):
        hmm = copy.deepcopy(template)
        seed = kwargs["random_state"]
        hmm.monitor_ = SimpleNamespace(history=history, iter=iterations, converged=True)

        def fit(values):
            fitted.append((seed, values.copy()))
            if failures.get(seed) == "fit":
                raise ValueError("synthetic fit failure")
            if failures.get(seed) == "covariance":
                hmm._covars_[0, 0] = np.nan
            if failures.get(seed) == "transition":
                hmm.transmat_[0] = 0
            return hmm

        hmm.fit, hmm.score = fit, lambda values: scores[seed]
        return hmm

    monkeypatch.setattr(hf, "GaussianHMM", factory)
    return fitted


def test_seed_selection_rejects_invalid_trials_and_uses_highest_valid_train_likelihood(manual, monkeypatch):
    model, train, _ = manual
    seeds = (11, 29, 47, 61, 73, 79)
    scores = dict(zip(seeds, [1, 1000, np.nan, 10, 20, 2000]))
    fitted = install_seed_factory(monkeypatch, model.hmm, scores,
                                  {11: "fit", 29: "covariance", 79: "transition"})
    selected = hf.fit_filter(train, n_states=2, seeds=seeds)
    assert selected.seed == 73 and selected.train_log_likelihood == 20 and selected.converged
    assert selected.diagnostics["status"].to_list() == ["rejected"] * 3 + ["valid", "valid", "rejected"]
    assert selected.diagnostics["message"].filter(selected.diagnostics["status"] == "rejected").str.len_chars().min() > 0
    assert all(values.shape == (len(train), 5) for _, values in fitted)
    assert all(np.allclose(values.mean(axis=0), 0, atol=1e-14) for _, values in fitted)
    np.testing.assert_allclose(selected.raw_state_means, selected.scaler.inverse_transform(selected.hmm.means_)[selected.state_order])
    # Equal likelihoods keep the first valid requested seed.
    install_seed_factory(monkeypatch, model.hmm, {29: 20, 11: 20})
    assert hf.fit_filter(train, n_states=2, seeds=(29, 11)).seed == 29


@pytest.mark.parametrize("history,iterations,cap,gain", [
    ((-100., -99.), 2, 2, 1.), ((-100., -100.0001), 2, 200, -.0001),
    ((-100.,), 1, 1, None), ((-np.inf, -100.), 2, 200, None),
])
def test_convergence_distinguishes_cap_negative_gain_and_unavailable_gain(manual, monkeypatch, history, iterations, cap, gain):
    model, train, _ = manual
    install_seed_factory(monkeypatch, model.hmm, {11: 10}, history=history, iterations=iterations)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fitted = hf.fit_filter(train, 2, (11,), n_iter=cap)
    assert not fitted.converged and fitted.iteration_cap_reached == (iterations >= cap)
    assert fitted.iteration_cap == cap and fitted.iterations == iterations
    assert fitted.final_gain == pytest.approx(gain) if gain is not None else fitted.final_gain is None
    assert fitted.diagnostics["reported_converged"][0] and fitted.diagnostics["status"][0] == "valid_unconverged"


def test_all_invalid_seeds_raise_with_every_rejection_reason(manual, monkeypatch):
    model, train, _ = manual
    install_seed_factory(monkeypatch, model.hmm, {11: 0, 29: 0}, {11: "fit", 29: "transition"})
    with pytest.raises(RuntimeError, match="All HMM seeds invalid: 11: .*; 29:"):
        hf.fit_filter(train, 2, (11, 29))


@pytest.mark.parametrize("kwargs", [
    {"n_states": 0}, {"n_states": True}, {"n_states": 2.5}, {"n_iter": 0}, {"n_iter": True},
    {"tol": np.nan}, {"tol": -1}, {"tol": "bad"}, {"seeds": ()}, {"seeds": 11},
    {"seeds": (True,)}, {"seeds": (-1,)}, {"seeds": (2**32,)},
])
def test_fit_settings_rejected(manual, kwargs):
    with pytest.raises(ValueError):
        hf.fit_filter(manual[1], **kwargs)


def test_insufficient_or_constant_training_rejected(manual):
    with pytest.raises(ValueError, match="Insufficient"):
        hf.fit_filter(manual[1].head(1))
    with pytest.raises(ValueError, match="distinct"):
        hf.fit_filter(feature_frame(np.ones((5, 5))))


def test_date_and_ohlcv_guards_and_utc_conversion():
    frame = candles()
    for bad in [None, frame.drop("date"), frame.with_columns(pl.col("date").cast(pl.String)),
                frame.with_columns(pl.lit(None).cast(pl.Datetime).alias("date")), frame.head(0),
                frame.reverse(), frame.filter(pl.int_range(pl.len()) != 20),
                frame.with_columns(pl.col("date") + pl.duration(hours=1)),
                frame.with_columns(pl.col("date").cast(pl.Datetime("ns")) + pl.duration(nanoseconds=1))]:
        with pytest.raises(ValueError):
            hf.make_causal_features(bad)
    for bad in [frame.drop("open"), frame.with_columns(pl.lit(True).alias("volume")),
                frame.with_columns(pl.lit(np.nan).alias("close")), frame.with_columns(pl.lit(-1.).alias("volume")),
                frame.with_columns(pl.lit(1.).alias("high")), frame.with_columns(pl.lit(1000.).alias("low"))]:
        with pytest.raises(ValueError):
            hf.make_causal_features(bad)
    aware = frame.with_columns(pl.col("date").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York"))
    assert hf.make_causal_features(aware).equals(hf.make_causal_features(frame))


def test_feature_matrix_schema_numeric_and_finite_guards(manual):
    model, train, _ = manual
    for bad in [train.drop("momentum20"), train.with_columns(pl.lit(0).alias("extra")),
                train.with_columns(pl.lit(True).alias("volume_z")), train.with_columns(pl.lit("x").alias("volume_z")),
                train.with_columns(pl.lit(np.inf).alias("volume_z")),
                train.with_columns(pl.lit(None).cast(pl.Float64).alias("volume_z"))]:
        with pytest.raises(ValueError):
            hf.filter_probabilities(model, bad)


@pytest.mark.parametrize("failure", ["incomplete", "means", "covariance", "zero_variance", "transition", "start", "kind"])
def test_invalid_gaussian_parameters_rejected(manual, failure):
    model, _, test = manual
    if failure == "incomplete":
        model.hmm = None
    elif failure == "means":
        model.hmm.means_[0, 0] = np.nan
    elif failure == "covariance":
        model.hmm._covars_[0, 0] = np.nan
    elif failure == "zero_variance":
        model.hmm._covars_[0, 0] = 0
    elif failure == "transition":
        model.hmm.transmat_[0] = 0
    elif failure == "start":
        model.hmm.startprob_ = np.array([2., -1.])
    else:
        model.hmm.covariance_type = "full"
    with pytest.raises(ValueError):
        hf.filter_probabilities(model, test)


def test_invalid_model_scaler_order_and_endpoint_posterior_guards(manual):
    model, _, test = manual
    for bad, continuation in [(None, True), (model, 1)]:
        with pytest.raises(ValueError, match="FilterModel"):
            hf.filter_probabilities(bad, test, continuation)
    for bad_scaler in [None, StandardScaler()]:
        with pytest.raises(ValueError, match="scaler"):
            hf.filter_probabilities(replace(model, scaler=bad_scaler), test)
    for field, value in [("scale_", np.zeros(5)), ("var_", -np.ones(5)), ("mean_", np.full(5, np.nan))]:
        bad_scaler = copy.deepcopy(model.scaler)
        setattr(bad_scaler, field, value)
        with pytest.raises(ValueError, match="scaler"):
            hf.filter_probabilities(replace(model, scaler=bad_scaler), test)
    for order in [np.array([0, 0]), np.array([1., 0.]), np.array([0, 1])]:
        with pytest.raises(ValueError, match="state order"):
            hf.filter_probabilities(replace(model, state_order=order), test)
    for posterior in [np.array([0., 0.]), np.array([-1., 2.]), np.array([np.nan, 1.]), np.array([1.])]:
        with pytest.raises(ValueError, match="posterior"):
            hf.filter_probabilities(replace(model, last_posterior=posterior), test)


def test_forward_numerical_guards_and_zero_transition_support(manual):
    model, _, test = manual
    huge = test.with_columns(pl.lit(1e200).alias("volume_z"))
    with pytest.raises(ValueError, match="Gaussian emission"):
        hf.filter_probabilities(model, huge)
    with pytest.raises(ValueError, match="Impossible"):
        hf._forward(model.hmm, np.zeros((1, 5)), model.state_order, np.zeros(2), False)
    model.hmm.startprob_ = np.array([1., 0.])
    model.hmm.transmat_ = np.eye(2)
    result = hf.filter_probabilities(model, test, False)
    np.testing.assert_array_equal(result, np.tile([0., 1.], (len(test), 1)))
