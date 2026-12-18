"""Synthetic chronology, prospective-query, replay, and paired-diagnostic regressions."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml


ROOT = Path(__file__).parents[1]
module_spec = importlib.util.spec_from_file_location("regime_router_runner", ROOT / "scripts/run_regime_router.py")
runner = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(runner)


@pytest.fixture
def example_spec():
    return yaml.safe_load((ROOT / "research/campaigns/regime_router_example.yml").read_text())


@pytest.fixture(scope="module")
def synthetic_bank():
    """898 invented days; no archive, network, fitting, or outcome selection."""
    rng = np.random.default_rng(3801)
    day = np.arange(898)
    close = 100 * np.exp(.0004 * day + .08 * np.sin(day / 13) + .03 * np.cos(day / 31)
                         + rng.normal(0, .004, len(day)))
    opening = np.r_[close[0], close[:-1]] * (1 + .002 * np.sin(day * .7))
    frame = pl.DataFrame({
        "date": [datetime(2020, 1, 6) + timedelta(days=int(i)) for i in day],
        "open": opening, "close": close,
        "high": np.maximum(opening, close) * 1.01, "low": np.minimum(opening, close) * .99,
        "volume": np.exp(4 + .4 * np.sin(day / 5) + rng.normal(0, .2, len(day))),
    })
    return runner.build_experts(frame)


@pytest.fixture
def forecast_case(monkeypatch, synthetic_bank, example_spec):
    bank = synthetic_bank
    day = np.arange(len(bank.frame))
    raw_columns = ["momentum_20", "realized_vol_20", "marker"]
    columns = {"date": bank.frame["date"], "momentum_20": (day - 550) / 100,
               "realized_vol_20": .1 + day % 31 / 1000, "marker": 10. * day + 7}
    fallback = np.isin(day, [699, 799, 897])
    for states in (3, 4):
        weights = np.column_stack([1 + (day + j * 3) % (7 + 2 * j) for j in range(states)])
        probabilities = weights / weights.sum(axis=1)[:, None]
        probabilities[fallback] = 1 / states
        columns[f"hmm{states}_available"] = (~fallback).astype(float)
        for j in range(states):
            columns[f"hmm{states}_p{j}"] = probabilities[:, j]
        for horizon in example_spec["horizons"]:
            projected = .75 * probabilities + .25 / states
            for j in range(states):
                columns[f"hmm{states}_forward{horizon}_{j}"] = projected[:, j]
    eligible = day >= 321
    eligible[469] = False  # Monday with unavailable historical raw features.
    bundle = {"bank": bank, "context": pl.DataFrame(columns), "raw_columns": raw_columns,
              "eligible_origins": eligible}
    expert = np.arange(50)[None]
    labels = np.zeros((len(day), 50, 4))
    labels[:, :, 0] = .05 * np.sin(day[:, None] / 19 + expert / 7) + expert * .0001
    labels[:, :, 1] = .02 + .01 * np.cos(day[:, None] / 11 + expert)
    labels[:, :, 2:] = [2, .4]
    labels[:, 0] = 0
    labels[490, 3, 0] = np.nan  # One incomplete Monday label excludes the whole row.
    example_spec["routing"]["lookback_days"] = 350
    case = {"bundle": bundle, "labels": labels, "spec": example_spec, "loads": []}

    def cached_asset(symbol):
        assert symbol == "SYN"
        return case["bundle"]

    def cached_labels(symbol, horizon, scenario="base"):
        assert symbol == "SYN" and horizon in (30, 60, 90)
        case["loads"].append((symbol, horizon, scenario))
        return case["labels"]

    monkeypatch.setattr(runner, "cached_asset", cached_asset)
    monkeypatch.setattr(runner, "cached_labels", cached_labels)
    return case


def test_methods_match_declared_example(example_spec):
    assert tuple(example_spec["routing"]["methods"]) == runner.METHODS
    assert example_spec["routing"]["primary"] == runner.PRIMARY


@pytest.mark.parametrize("horizon,offset,lower,upper,expected", [
    (4, 0, "2020-01-03", "2020-01-15", [2, 6, 10]),
    (4, 1, "2020-01-03", "2020-01-15", [3, 7]),
    (5, 0, "2020-01-03", "2020-01-08", [2]),
    (5, 0, "2020-01-03", "2020-01-07", []),
    (5, 2, "2020-01-03", "2020-01-08", []),
])
def test_window_starts_exact_exclusive_bounds_nonoverlap_and_incomplete_tail(horizon, offset, lower, upper, expected):
    dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-02-01")).astype("datetime64[us]")
    starts = runner.window_starts(dates, horizon, offset, lower, upper)
    np.testing.assert_array_equal(starts, expected)
    assert starts.dtype == np.int64
    np.testing.assert_array_equal(np.diff(starts), np.full(max(0, len(starts) - 1), horizon))
    assert np.all(dates[starts] + horizon * runner.DAY <= np.datetime64(upper))
    if len(starts):
        assert dates[starts[0]] == np.datetime64(lower) + offset * runner.DAY
        assert dates[starts[-1]] + 2 * horizon * runner.DAY > np.datetime64(upper)


@pytest.mark.parametrize("missing", ["interior_origin", "beyond_retained_dates"])
def test_window_starts_requires_exact_retained_origins(missing):
    dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-02-01")).astype("datetime64[us]")
    dates = np.delete(dates, 6) if missing == "interior_origin" else dates[:5]
    with pytest.raises(ValueError, match="exact retained daily dates"):
        runner.window_starts(dates, 4, 0, "2020-01-03", "2020-01-15")


def test_occupancy_two_state_next_step_average_and_identity():
    transition = np.array([[.75, .25], [.5, .5]])
    np.testing.assert_array_equal(runner.occupancy_matrix(transition, 1), transition)
    # A^2 = [[.6875,.3125],[.625,.375]], excluding the present-state identity.
    expected = np.array([[.71875, .28125], [.5625, .4375]])
    got = runner.occupancy_matrix(transition, 2)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(got.sum(axis=1), [1, 1])
    np.testing.assert_array_equal(np.array([.2, .8]) @ got, np.array([.2, .8]) @ expected)
    np.testing.assert_array_equal(runner.occupancy_matrix(np.eye(2), 9), np.eye(2))
    np.testing.assert_array_equal(transition, [[.75, .25], [.5, .5]])


def test_quadrant_medians_are_train_only_with_strict_ties_and_twenty_row_shrinkage():
    train_x = np.array([[-2, -2, 100], [-1, 1, -100], [1, -1, 999], [2, 2, -999]])
    train_y = np.array([[0, 1], [0, 4], [0, 9], [0, 16]])
    before = train_x.copy()
    # Train medians are zero. Including the query in fitting would move both to .5
    # and place the query in the opposite quadrant because ties are not positive.
    query = np.array([[.5, .5, -1e9]])
    np.testing.assert_allclose(runner.quadrant_prediction(train_x, train_y, query, 0, 1), [[0, 166 / 21]])
    query[:, 2] = 1e9
    np.testing.assert_allclose(runner.quadrant_prediction(train_x, train_y, query, 0, 1), [[0, 166 / 21]])
    np.testing.assert_allclose(runner.quadrant_prediction(train_x, train_y, np.zeros((1, 3)), 0, 1), [[0, 151 / 21]])
    np.testing.assert_array_equal(train_x, before)
    np.testing.assert_array_equal(
        runner.quadrant_prediction(np.array([[-1, -1], [1, 1]]), np.array([[0, 2], [0, 6]]),
                                   np.array([[-1, 1]]), 0, 1), [[0, 4]],
    )


@pytest.mark.parametrize("values,block", [(np.full(7, 2.5), 3), (np.array([2.5]), 3),
                                          (np.array([-3., 1., 8.]), 3)])
def test_block_interval_constant_or_whole_circle_has_exact_bounds(values, block):
    expected = float(values.mean())
    assert runner.block_interval(values, seed=81, count=97, block=block) == (expected, expected, expected)


def test_block_interval_is_seed_deterministic_and_does_not_modify_values():
    values = np.array([-8., 2., 7., -1., 3., 12., 4.])
    original = values.copy()
    first = runner.block_interval(values, seed=127, count=257, block=3)
    assert first == runner.block_interval(values, seed=127, count=257, block=3)
    assert first[0] == pytest.approx(values.mean())
    assert values.min() <= first[1] < first[2] <= values.max()
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("values,count,block", [
    ([], 10, 3), ([[1]], 10, 3), ([np.nan], 10, 3), ([np.inf], 10, 3), ([-np.inf], 10, 3),
    ([1], 0, 3), ([1], -1, 3), ([1], 10, 0), ([1], 10, -1),
])
def test_block_interval_rejects_missing_nonfinite_or_nonpositive_inputs(values, count, block):
    with pytest.raises(ValueError, match="nonempty finite.*positive"):
        runner.block_interval(values, seed=1, count=count, block=block)


def expected_method_columns(bundle, horizon):
    raw = bundle["raw_columns"]
    state3 = [f"hmm3_p{i}" for i in range(3)]
    state4 = [f"hmm4_p{i}" for i in range(4)]
    forward = [f"hmm3_forward{horizon}_{i}" for i in range(3)]
    return {
        "mean": raw, "hmm3": state3, "hmm4": state4,
        "ridge_raw": raw, "analog_raw": raw, "trees_raw": raw,
        "ridge_hybrid3": raw + state3 + ["hmm3_available"],
        "analog_hybrid3": raw + state3 + ["hmm3_available"],
        "trees_hybrid3": raw + state3 + ["hmm3_available"],
        "trees_hybrid4": raw + state4 + ["hmm4_available"],
        "hmm3_forward": forward, "trees_forward3": raw + forward + ["hmm3_available"],
    }


@pytest.mark.parametrize("start,first,last,excluded", [(800, 455, 770, [469, 490]), (898, 553, 868, [])])
def test_forecast_uses_prior_close_historical_vintages_and_exact_maturity_boundary(
        monkeypatch, forecast_case, start, first, last, excluded):
    case = forecast_case
    bundle, labels, spec = case["bundle"], case["labels"], case["spec"]
    bank, context = bundle["bank"], bundle["context"]
    selected = np.array([i for i in range(first, last + 1, 7) if i not in excluded])
    expected_y = labels[selected, :, 0] - .5 * labels[selected, :, 1]
    captured, quadrants = [], []
    actual_fit, actual_quadrant = runner.fit_predict, runner.quadrant_prediction

    def observe_fit(method, train_x, train_y, query_x, **kwargs):
        captured.append((method, train_x.copy(), train_y.copy(), query_x.copy(), kwargs))
        return actual_fit(method, train_x, train_y, query_x, **kwargs)

    def observe_quadrant(train_x, train_y, query_x, trend, volatility):
        quadrants.append((train_x.copy(), train_y.copy(), query_x.copy(), trend, volatility))
        return actual_quadrant(train_x, train_y, query_x, trend, volatility)

    monkeypatch.setattr(runner, "fit_predict", observe_fit)
    monkeypatch.setattr(runner, "quadrant_prediction", observe_quadrant)
    record, prediction = runner.forecast_job(("SYN", 30, start, spec))
    assert record["status"] == "fitted" and record["train_rows"] == len(selected)
    assert record["train_start"] == str(bank.dates[first].astype("datetime64[D]"))
    assert record["last_training_label_close"] == str(bank.dates[start - 1].astype("datetime64[D]"))
    assert record["date"] == str((bank.dates[0] + start * runner.DAY).astype("datetime64[D]"))
    assert selected[-1] + 30 == start
    assert (selected + 30 <= start).all() and (selected >= start - 350).all()
    assert all(bank.frame["date"][int(i)].weekday() == 0 for i in selected)
    assert prediction.shape == (len(runner.METHODS), 50) and np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction[:, 0], 0)
    assert case["loads"] == [("SYN", 30, "base")]
    expected_columns = expected_method_columns(bundle, 30)
    assert len(captured) == len(expected_columns)
    for name, (method, train_x, train_y, query_x, kwargs) in zip(expected_columns, captured):
        matrix = context.select(expected_columns[name]).to_numpy()
        np.testing.assert_array_equal(train_x, matrix[selected - 1])
        np.testing.assert_array_equal(query_x, matrix[start - 1:start])
        np.testing.assert_array_equal(train_y, expected_y)
        assert method == ("hmm" if name.startswith("hmm") else name.split("_")[0])
        assert kwargs["seed"] == spec["seed"]
        if name.startswith("hmm"):
            np.testing.assert_array_equal(kwargs["state_columns"], np.arange(matrix.shape[1]))
        else:
            assert kwargs["state_columns"] is None
    raw = context.select(bundle["raw_columns"]).to_numpy()
    np.testing.assert_array_equal(quadrants[0][0], raw[selected - 1])
    np.testing.assert_array_equal(quadrants[0][1], expected_y)
    np.testing.assert_array_equal(quadrants[0][2], raw[start - 1:start])
    assert quadrants[0][3:] == (0, 1)
    np.testing.assert_allclose(prediction[runner.METHODS.index("mean")], expected_y.mean(axis=0))
    recent = selected + 30 >= start - 90
    np.testing.assert_allclose(prediction[runner.METHODS.index("recent")], expected_y[recent].mean(axis=0))
    # Uniform HMM-failure rows remain in the common training population and query.
    assert 700 in selected and context["hmm3_available"][699] == 0
    assert context["hmm3_available"][start - 1] == 0
    assert len(bank.frame) == 898 and len(context) == 898 and labels.shape[0] == 898


def test_forecast_is_unchanged_by_future_context_and_unmatured_label_perturbation(forecast_case):
    case = forecast_case
    job = ("SYN", 30, 800, case["spec"])
    before = runner.forecast_job(job)
    context = case["bundle"]["context"]
    replacements = []
    for column in context.columns:
        if column == "date":
            continue
        value = 1e6 if column in case["bundle"]["raw_columns"] else 0.
        if column.startswith("hmm") and not column.endswith("available"):
            value = 1 / int(column[3])
        replacements.append(pl.when(pl.int_range(pl.len()) >= 800).then(value)
                            .otherwise(pl.col(column)).alias(column))
    case["bundle"]["context"] = context.with_columns(replacements)
    # The first excluded label starts before the decision but terminates afterward.
    case["labels"][771:, 1:, 0] = 1e8
    case["labels"][771:, 1:, 1] = .99
    after = runner.forecast_job(job)
    assert after[0] == before[0]
    np.testing.assert_array_equal(after[1], before[1])


def test_prospective_prefix_equals_historical_forecast_without_any_future_bar(forecast_case):
    case = forecast_case
    job = ("SYN", 30, 800, case["spec"])
    historical = runner.forecast_job(job)
    original = case["bundle"]["bank"]
    case["bundle"]["bank"] = replace(
        original, frame=original.frame.head(800), dates=original.dates[:800],
        targets=original.targets[:, :800], context=original.context.head(800),
    )
    case["bundle"]["context"] = case["bundle"]["context"].head(800)
    case["bundle"]["eligible_origins"] = case["bundle"]["eligible_origins"][:800]
    case["labels"] = case["labels"][:800]
    prospective = runner.forecast_job(job)
    assert prospective[0] == historical[0]
    np.testing.assert_array_equal(prospective[1], historical[1])
    assert len(case["bundle"]["bank"].frame) == len(case["bundle"]["context"]) == len(case["labels"]) == 800


@pytest.mark.parametrize("reason", ["minimum_examples", "ineligible_query", "prospective_null", "prospective_nan"])
def test_cash_fallback_keeps_origin_and_never_attempts_estimation(monkeypatch, forecast_case, reason):
    case, start = forecast_case, 800
    if reason == "minimum_examples":
        case["spec"]["routing"]["minimum_examples"] = 45  # Exactly 44 eligible Monday labels.
    elif reason == "ineligible_query":
        case["bundle"]["eligible_origins"][start] = False
    else:
        start = len(case["bundle"]["bank"].frame)
        value = None if reason == "prospective_null" else np.nan
        case["bundle"]["context"] = case["bundle"]["context"].with_columns(
            pl.when(pl.int_range(pl.len()) == start - 1).then(value).otherwise(pl.col("marker")).alias("marker"))

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Cash fallback must not fit an estimator")

    monkeypatch.setattr(runner, "fit_predict", unexpected_fit)
    record, predictions = runner.forecast_job(("SYN", 30, start, case["spec"]))
    assert record["status"] == "cash_insufficient_features_or_history" and record["start"] == start
    assert record["train_rows"] > 0
    assert record["train_start"] is None and record["last_training_label_close"] is None
    np.testing.assert_array_equal(predictions, np.zeros((len(runner.METHODS), 50)))
    np.testing.assert_array_equal(runner.choose_expert(predictions), np.zeros(len(runner.METHODS), dtype=int))


def test_recent_falls_back_to_all_eligible_rows_when_no_recent_endpoints(monkeypatch, forecast_case):
    case = forecast_case
    case["bundle"]["eligible_origins"][600:] = False
    case["bundle"]["eligible_origins"][800] = True
    case["spec"]["routing"]["minimum_examples"] = 1
    monkeypatch.setattr(runner, "METHODS", ("recent",))
    selected = np.array([i for i in range(455, 600, 7) if i not in (469, 490)])
    labels = case["labels"][selected]
    record, prediction = runner.forecast_job(("SYN", 30, 800, case["spec"]))
    assert record["status"] == "fitted"
    np.testing.assert_allclose(prediction[0], (labels[:, :, 0] - .5 * labels[:, :, 1]).mean(axis=0))


@pytest.mark.parametrize("states", [3, 4])
def test_failed_hmm_fit_keeps_all_test_dates_uniform_states_and_unavailable_indicator(
        monkeypatch, tmp_path, example_spec, states):
    dates = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(12)]
    features = pl.DataFrame({"date": dates, **{c: np.ones(12) for c in runner.FEATURE_COLUMNS}})

    def fail_fit(*args, **kwargs):
        raise RuntimeError("synthetic all-seed failure")

    def unexpected_filter(*args, **kwargs):
        pytest.fail("Failed model must not filter or discard test observations")

    monkeypatch.setattr(runner, "fit_filter", fail_fit)
    monkeypatch.setattr(runner, "filter_probabilities", unexpected_filter)
    symbol, got_states, frame, record = runner.fit_hmm_job(
        ("SYN", states, features.head(8), features.tail(4), example_spec, tmp_path))
    assert (symbol, got_states, record["status"]) == ("SYN", states, "uniform_fallback")
    assert record["error"] == "synthetic all-seed failure"
    assert frame["date"].equals(features.tail(4)["date"])
    np.testing.assert_array_equal(frame[f"hmm{states}_available"].to_numpy(), 0)
    for column in frame.columns:
        if column not in ("date", f"hmm{states}_available"):
            np.testing.assert_allclose(frame[column].to_numpy(), 1 / states)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def schedule_case(monkeypatch, synthetic_bank, example_spec):
    bank, horizon, starts = synthetic_bank, 5, np.array([800, 805])
    example_spec["evaluation_start"] = str(bank.dates[800].astype("datetime64[D]"))
    example_spec["stop_exclusive"] = str(bank.dates[810].astype("datetime64[D]"))
    tables = {}
    for scenario, costs in example_spec["cost_scenarios"].items():
        tables[scenario] = np.full((len(bank.frame), 50, 4), np.nan)
        tables[scenario][starts] = runner.episode_metrics(bank, starts, horizon, **costs)
    decisions = {int(start): (np.arange(len(runner.METHODS)) * 3 + i) % 50 for i, start in enumerate(starts)}
    monkeypatch.setattr(runner, "cached_asset", lambda symbol: {"bank": bank})
    monkeypatch.setattr(runner, "cached_labels", lambda symbol, horizon, scenario="base": tables[scenario])
    return bank, starts, decisions, tables, example_spec


def test_evaluation_reuses_choices_across_costs_pools_paths_and_matches_native_labels(monkeypatch, schedule_case):
    bank, starts, decisions, tables, spec = schedule_case
    calls, paths = [], {}
    actual_paths = runner.episode_all_equity_points

    def observe_paths(bank, start, horizon, **costs):
        key = start, costs["fee"], costs["slip"]
        calls.append(key)
        paths[key] = actual_paths(bank, start, horizon, **costs)
        return paths[key]

    monkeypatch.setattr(runner, "episode_all_equity_points", observe_paths)
    summaries, episodes, nav = runner.evaluate_schedule(("SYN", 5, 0, 0, decisions, spec))
    expected_calls = [(int(start), costs["fee"], costs["slip"])
                      for costs in spec["cost_scenarios"].values() for start in starts]
    assert Counter(calls) == Counter(expected_calls)  # Exactly one 50-expert batch/window/cost.
    oracle_ids = np.argmax(tables["base"][starts, :, 0] - .5 * tables["base"][starts, :, 1], axis=1)
    for record in episodes:
        start, policy, scenario = record["start_index"], record["policy"], record["scenario"]
        if policy in runner.METHODS:
            assert record["expert_id"] == decisions[start][runner.METHODS.index(policy)]
        elif policy == "oracle_utility":
            assert record["expert_id"] == oracle_ids[list(starts).index(start)]
        elif policy in ("cash", "buy_hold"):
            assert record["expert_id"] == (0 if policy == "cash" else 1)
        if record["expert_id"] >= 0:
            metrics = tables[scenario][start, record["expert_id"]]
            assert record["utility"] == pytest.approx(metrics[0] - .5 * metrics[1], abs=1e-12)
        else:
            costs = spec["cost_scenarios"][scenario]
            pooled = paths[start, costs["fee"], costs["slip"]].mean(axis=0)
            pooled_peak = np.maximum.accumulate(np.r_[1., pooled])[1:]
            expected = np.log(pooled[-1]) - .5 * np.max(1 - pooled / pooled_peak)
            assert record["utility"] == pytest.approx(expected, abs=1e-12)
            sleeve_utilities = tables[scenario][start, :, 0] - .5 * tables[scenario][start, :, 1]
            assert not np.isclose(expected, sleeve_utilities.mean(), atol=1e-10, rtol=1e-10)
    policies = (*runner.METHODS, "cash", "buy_hold", "equal_mix", "oracle_utility")
    assert len(episodes) == 2 * 3 * len(policies)
    assert len(summaries) == 3 * (len(policies) + 1)
    assert len(nav) == 10 * (len(policies) + 1)
    for summary in summaries:
        if summary["policy"] == "buy_hold_continuous":
            continue
        rows = [r for r in episodes if (r["policy"], r["scenario"]) == (summary["policy"], summary["scenario"])]
        expected = np.prod([1 + r["net_return_pct"] / 100 for r in rows])
        assert summary["final_equity"] == pytest.approx(expected)
        assert rows[-1]["ending_equity"] == pytest.approx(expected)
        assert summary["episodes"] == 2


def test_evaluation_rejects_native_replay_disagreement(schedule_case):
    _, starts, decisions, tables, spec = schedule_case
    tables["base"][starts[0], 0, 0] += .1  # First policy chooses cash, whose actual path remains flat.
    with pytest.raises(AssertionError, match="Native episode metrics disagree"):
        runner.evaluate_schedule(("SYN", 5, 1, 0, decisions, spec))


@pytest.fixture
def diagnostics_case(monkeypatch, tmp_path, forecast_case):
    case = forecast_case
    policies = (runner.PRIMARY, "trees_raw", "mean", "recent", "trend_vol", "cash", "buy_hold", "equal_mix")
    rows = [{"symbol": "BTC", "horizon": 60, "offset_id": 0, "scenario": "base", "policy": policy,
             "start_index": start, "start_date": f"2022-0{i + 1}-01", "utility": float(policy == runner.PRIMARY)}
            for policy in policies for i, start in enumerate([400, 460, 520])]
    payload = {"episodes": pl.DataFrame(rows)}
    monkeypatch.setattr(runner.pl, "read_parquet", lambda path: payload["episodes"])
    monkeypatch.setattr(runner.np, "load", lambda *args, **kwargs: case["labels"])
    spec = deepcopy(case["spec"])
    spec["assets"] = ["BTC"]
    predictions = np.zeros((1, len(runner.METHODS), 50))
    arguments = (tmp_path, [{"symbol": "BTC", "horizon": 60, "start": 800}], predictions,
                 {"BTC": case["bundle"]}, spec)
    return payload, arguments


@pytest.mark.parametrize("primary_utility,passed", [(1., True), (-1., False)])
@pytest.mark.parametrize("primary_asset", [None, "BTC", "ETH"])
def test_diagnostics_pairs_keys_and_requires_two_configured_primary_comparisons(
        diagnostics_case, primary_utility, passed, primary_asset):
    payload, arguments = diagnostics_case
    symbol = primary_asset or "BTC"
    if primary_asset is None:
        arguments[-1].pop("primary_asset")
    else:
        arguments[-1]["primary_asset"] = primary_asset
    arguments[-1]["assets"] = [symbol]
    arguments[1][0]["symbol"] = symbol
    arguments[3][symbol] = arguments[3].pop("BTC")
    payload["episodes"] = payload["episodes"].with_columns(
        pl.when(pl.col("policy") == runner.PRIMARY).then(primary_utility).otherwise(0.).alias("utility"),
        pl.lit(symbol).alias("symbol"))
    payload["episodes"] = payload["episodes"].reverse()  # Input order is irrelevant; key alignment is explicit.
    finding = runner.summarize_diagnostics(*arguments)
    assert finding["primary_criterion_passed"] is passed
    assert finding["primary_asset"] == symbol
    assert {r["baseline"] for r in finding["primary_paired_comparisons"]} == {"trees_raw", "mean"}
    assert len(finding["primary_paired_comparisons"]) == 2
    for interval in finding["primary_paired_comparisons"]:
        assert interval["symbol"] == symbol
        assert interval["episodes"] == 3
        assert interval["mean_utility_difference"] == primary_utility
        assert interval["lower_95"] == interval["upper_95"] == primary_utility


@pytest.mark.parametrize("defect", ["empty_primary", "duplicate_primary", "missing_baseline", "duplicate_baseline",
                                    "changed_start_index", "changed_start_date", "nonfinite_utility",
                                    "no_btc", "duplicate_btc"])
def test_diagnostics_rejects_invalid_or_absent_pairs_instead_of_vacuous_success(diagnostics_case, defect):
    payload, arguments = diagnostics_case
    frame = payload["episodes"]
    primary = pl.col("policy") == runner.PRIMARY
    baseline = pl.col("policy") == "trees_raw"
    expected = "episode keys"
    if defect == "empty_primary":
        frame = frame.filter(~primary)
    elif defect == "duplicate_primary":
        frame = pl.concat([frame, frame.filter(primary).head(1)])
    elif defect == "missing_baseline":
        frame = frame.filter(~(baseline & (pl.col("start_index") == 460)))
    elif defect == "duplicate_baseline":
        frame = pl.concat([frame, frame.filter(baseline).head(1)])
    elif defect == "changed_start_index":
        frame = frame.with_columns(pl.when(baseline).then(pl.col("start_index") + 1)
                                   .otherwise(pl.col("start_index")).alias("start_index"))
    elif defect == "changed_start_date":
        frame = frame.with_columns(pl.when(baseline).then(pl.lit("2022-12-31"))
                                   .otherwise(pl.col("start_date")).alias("start_date"))
    elif defect == "nonfinite_utility":
        frame = frame.with_columns(pl.when(primary).then(float("nan")).otherwise(pl.col("utility")).alias("utility"))
        expected = "nonempty finite"
    elif defect == "no_btc":
        frame = frame.with_columns(pl.lit("ETH").alias("symbol"))
        arguments[-1]["assets"] = ["ETH"]
        expected = "Both predeclared primary-asset"
    else:
        arguments[-1]["assets"] = ["BTC", "BTC"]
        expected = "Both predeclared primary-asset"
    payload["episodes"] = frame
    with pytest.raises(ValueError, match=expected):
        runner.summarize_diagnostics(*arguments)
