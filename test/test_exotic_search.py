"""Causality, grammar, and exact-spot adaptation checks; no market-data fetches."""

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.finta import TA
from fast_trade.ml import exotic_search
from fast_trade.ml.exotic_search import (
    CATEGORIES, RULE_SCHEMA, THRESHOLDS, FeatureBank, _categories,
    _normalize, _parse_rules, build_feature_bank, evaluate_rules, generate_rules,
)
from fast_trade.ml.parameter_sweep import _kernel


ORIGIN = datetime(2015, 7, 20)  # Monday; fixture is synthetic, not historical BTC data.


@pytest.fixture(params=["native", "python"], autouse=True)
def execution(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(exotic_search, "_predicate", exotic_search._predicate.py_func)
        monkeypatch.setattr(exotic_search, "_compile_signals", exotic_search._compile_signals.py_func)
        monkeypatch.setattr(exotic_search, "_kernel", exotic_search._kernel.py_func)


def candles(count=900, close=None, opening=None, volume=None):
    t = np.arange(count)
    close = 100 * np.exp(.0008 * t + .06 * np.sin(t / 13)) if close is None else np.asarray(close, float)
    opening = close * (1 + .008 * np.sin(t / 4)) if opening is None else np.asarray(opening, float)
    return pl.DataFrame({"date": [ORIGIN + timedelta(days=i) for i in range(count)], "open": opening,
                         "high": np.maximum(opening, close) * 1.02, "low": np.minimum(opening, close) * .98,
                         "close": close, "volume": 1000 + 100 * np.sin(t / 7) if volume is None else volume})


@pytest.fixture(scope="module")
def bank():
    return build_feature_bank(candles())


def handwritten_bank(signals, opening=None, close=None, volume=None):
    """Deliberately controlled features for financial tests, not a TA registry."""
    n = len(signals)
    frame = candles(n, [100.] * n if close is None else close,
                    [100.] * n if opening is None else opening, [1.] * n if volume is None else volume)
    frame = frame.with_columns((pl.col("volume") > 0).alias("open_fillable"),
                               (pl.col("volume") > 0).alias("close_fillable"))
    signals = np.array(signals)
    features = np.array([np.where(signals == 1, 1., -1.), np.ones(n),
                         np.where(signals == -1, 1., -1.), -np.ones(n)])
    metadata = pl.DataFrame({"feature_id": np.arange(4), "category": list(CATEGORIES)})
    dates = frame["date"].to_numpy().astype("datetime64[us]").astype(np.int64)
    return FeatureBank(frame, dates, features, metadata)


def handwritten_rule(**changes):
    data = {name: 0. if dtype == pl.Float64 else 0 for name, dtype in RULE_SCHEMA.items()}
    for p in ("e0", "e1", "e2", "e3", "x0", "x1", "gate"):
        data[f"{p}_feature"] = -1
    data.update(e0_feature=0, e1_feature=1, e0_level=3, e1_level=3,
                x0_feature=2, x1_feature=3, x0_level=3, x1_level=3,
                entry_votes=2, exit_votes=1, max_holding=365)
    data.update(changes)
    return pl.DataFrame({"rule_id": [0], **{k: [v] for k, v in data.items()}},
                        schema={"rule_id": pl.UInt64, **RULE_SCHEMA})


def run(bank, rules=None, **kwargs):
    return evaluate_rules(bank, handwritten_rule() if rules is None else rules, ORIGIN,
                          ORIGIN + timedelta(days=len(bank.frame)), kwargs.pop("fee_rate", .006),
                          kwargs.pop("slippage_rate", .0002), **kwargs)


def test_registry_uses_43_actual_transformers_and_inspectable_metadata(bank):
    assert bank.features.shape == (95, 900)
    assert bank.metadata["transformer"].n_unique() == 43
    assert bank.metadata.filter(pl.col("valid_count") > 0)["transformer"].n_unique() > 30
    assert bank.metadata["feature_id"].to_list() == list(range(95))
    assert set(bank.metadata["category"]) == set(CATEGORIES)
    assert set(bank.metadata["frequency"]) == {"1d", "1w"}
    assert not {"WILLIAMS_FRACTAL", "ICHIMOKU", "VORTEX", "QSTICK"} & set(bank.metadata["transformer"])
    for row in bank.metadata.to_dicts():
        assert callable(getattr(TA, row["transformer"]))
        assert isinstance(json.loads(row["args"]), dict)
        assert "past_z" in row["normalization"] and row["valid_from"] is not None
    # Direct transformer arithmetic, not merely a repeated close-price feature.
    row = bank.metadata.filter((pl.col("transformer") == "SMA") & (pl.col("frequency") == "1d")).row(0, named=True)
    raw = bank.frame["close"].to_numpy() / TA.SMA(bank.frame, **json.loads(row["args"])).to_numpy() - 1
    expected = (raw[200] - np.mean(raw[137:200])) / np.std(raw[137:200])
    assert bank.features[row["feature_id"], 200] == pytest.approx(np.clip(expected, -8, 8))


def test_normalization_uses_only_past_scale_and_preserves_missing_values():
    values = np.sin(np.arange(120) / 5) + np.arange(120) / 100
    actual = _normalize(values, 63)
    assert np.isnan(actual[:63]).all()
    expected = (values[70] - values[7:70].mean()) / values[7:70].std()
    assert actual[70] == pytest.approx(expected)
    values[71:] = 10000
    np.testing.assert_allclose(actual[:71], _normalize(values, 63)[:71], equal_nan=True)
    values[75] = np.nan
    assert np.isnan(_normalize(values, 63)[75:120]).all()


def test_future_perturbation_preserves_features_catalog_and_sampling(bank):
    original = candles()
    altered = original.with_columns([
        pl.when(pl.int_range(pl.len()) >= 800).then(pl.col(c) * 100).otherwise(pl.col(c)).alias(c)
        for c in ("open", "high", "low", "close", "volume")])
    future = build_feature_bank(altered)
    np.testing.assert_allclose(bank.features[:, :800], future.features[:, :800], equal_nan=True)
    catalog_columns = [c for c in bank.metadata.columns if c not in ("valid_from", "valid_count")]
    assert bank.metadata.select(catalog_columns).equals(future.metadata.select(catalog_columns))
    assert generate_rules(bank, 1000, 17).equals(generate_rules(future, 1000, 17))


def test_complete_week_values_have_no_partial_week_leakage(bank):
    count = 7 * 110 + 3  # partial current week: Monday through Wednesday
    prefix = build_feature_bank(candles().head(count))
    np.testing.assert_allclose(prefix.features, bank.features[:, :count], equal_nan=True)
    weekly_ids = bank.metadata.filter(pl.col("frequency") == "1w")["feature_id"].to_numpy()
    first = bank.metadata.filter(pl.col("frequency") == "1w")["valid_from"].min()
    assert first.weekday() == 6  # values first become known at Sunday close
    for i in range(7 * 110, count):
        np.testing.assert_allclose(bank.features[weekly_ids, i], bank.features[weekly_ids, 7 * 110 - 1], equal_nan=True)


def test_undefined_weekly_values_are_not_forward_filled():
    frame = candles()
    close = frame["close"].to_numpy().copy()
    close[300:] = 100
    bank = build_feature_bank(candles(close=close, opening=close))
    idx = bank.metadata.filter((pl.col("frequency") == "1w") & (pl.col("transformer") == "SMA"))["feature_id"][0]
    assert np.isfinite(bank.features[idx, :450]).any()
    assert np.isnan(bank.features[idx, -7:]).all()


def test_unique_vectorized_generation_crosses_chunk_boundary(bank):
    rules = generate_rules(bank, 65540, seed=17)
    assert len(rules) == 65540
    assert rules["rule_id"].dtype == pl.UInt64
    assert rules["rule_id"].to_list() == list(range(65540))
    assert rules.drop("rule_id").unique().height == len(rules)
    assert rules.equals(generate_rules(bank, 65540, seed=17))
    assert not rules.head(10).equals(generate_rules(bank, 10, seed=18))
    for column, dtype in RULE_SCHEMA.items():
        assert rules[column].dtype == dtype
    terms, votes, _ = _parse_rules(bank, rules, _categories(bank))
    assert set((terms[:, :4, 0] >= 0).sum(axis=1)) == {2, 3, 4}
    assert set(votes[:, 0]) == {1, 2, 3, 4}
    assert generate_rules(bank, 0).is_empty()


@pytest.mark.parametrize("signals", [
    [0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, -1, 0], [1, -1, 1, -1, 1],
])
def test_grammar_matches_reviewed_ledger_on_handwritten_signal_paths(signals):
    bank = handwritten_bank(signals, opening=[100, 120, 110, 90, 105], close=[100, 110, 115, 95, 100])
    rule = handwritten_rule()
    got = run(bank, rule).row(0, named=True)
    indicators = np.zeros((7, 1, len(signals)))
    indicators[6, 0] = signals
    parameters = np.array([[0, 0, .5, -.5, 1, 0, 0, 365, 0.]])
    expected = _kernel(bank.frame["open"].to_numpy(), bank.frame["close"].to_numpy(),
                       bank.frame["open_fillable"].to_numpy(), indicators, np.zeros(len(signals) + 1),
                       0., 4, parameters, 0, len(signals), .006, .0002, True)[0]
    for i, name in enumerate(("return_pct", "max_drawdown_pct", "completed_trades", "exposure_pct",
                              "final_equity", "funding_pnl", "bankrupt")):
        assert got[name] == pytest.approx(expected[i])


def test_next_open_spot_fee_reservation_and_cash_conservation():
    signals = [1, 0, -1, 0, 1, 0, -1, 0]
    opening = [100, 120, 120, 130, 110, 100, 100, 90]
    bank = handwritten_bank(signals, opening=opening, close=opening)
    fee, slip, cash = .006, .0002, 1.
    for entry_index, exit_index in [(1, 3), (5, 7)]:
        buy, sell = opening[entry_index] * (1 + slip), opening[exit_index] * (1 - slip)
        notional = cash / (1 + fee)
        units = notional / buy
        remainder = cash - notional - notional * fee
        assert remainder >= -1e-15  # zero borrowing, unlike full-notional plus separate fee
        cash = remainder + units * sell - units * sell * fee
        assert cash > 0
    got = run(bank).row(0, named=True)
    assert got["final_equity"] == pytest.approx(cash)
    assert got["return_pct"] == pytest.approx((cash - 1) * 100)
    assert got["completed_trades"] == 2
    assert got["exposure_pct"] == 50


def test_exit_precedence_votes_and_regime_gate():
    bank = handwritten_bank([1, 0, -1, 0, 0])
    bank.features[0, 2] = 1  # both entry and exit true: exit wins
    rule = handwritten_rule()
    terms, votes, _ = _parse_rules(bank, rule, _categories(bank))
    np.testing.assert_array_equal(exotic_search._compile_signals(bank.features, terms, votes, 0, 5)[0], [1, 0, -1, 0, 0])
    gated = handwritten_rule(gate_feature=0, gate_op=1, gate_level=3)
    assert run(bank, gated)["completed_trades"][0] == 0  # opposite gate suppresses entry
    bank.features[1] = -1
    assert run(bank, rule)["completed_trades"][0] == 0  # AND requires both entry terms
    assert run(bank, handwritten_rule(entry_votes=1))["completed_trades"][0] == 1


def test_native_compiler_matches_independent_python_grammar(bank):
    rules = generate_rules(bank, 30, seed=91)
    terms, votes, _ = _parse_rules(bank, rules, _categories(bank))
    expected = []
    for row in rules.to_dicts():
        def predicate(prefix, i):
            feature, op, level = (row[f"{prefix}_{key}"] for key in ("feature", "op", "level"))
            value, threshold = bank.features[feature, i], THRESHOLDS[level]
            previous = bank.features[feature, i - 1] if i else np.nan
            available = np.isfinite(value) and (op < 2 or np.isfinite(previous))
            truth = (value > threshold, value < threshold, previous <= threshold < value,
                     previous >= threshold > value, value - previous > threshold, value - previous < threshold)[op]
            return available, truth

        def aggregate(prefixes, required, i):
            values = [predicate(p, i) for p in prefixes if row[f"{p}_feature"] >= 0]
            return all(valid for valid, _ in values) and sum(truth for _, truth in values) >= required

        path = []
        for i in range(500, 700):
            exit_true = aggregate(["x0", "x1"], row["exit_votes"], i)
            entry_true = aggregate(["e0", "e1", "e2", "e3"], row["entry_votes"], i)
            if row["gate_feature"] >= 0:
                valid, truth = predicate("gate", i)
                entry_true = entry_true and valid and truth
            path.append(-1 if exit_true else 1 if entry_true else 0)
        expected.append(path)
    np.testing.assert_array_equal(exotic_search._compile_signals(bank.features, terms, votes, 500, 700), expected)


@pytest.mark.parametrize("op,values,expected", [
    (2, [-1, -.5, .5, 2, 1, np.nan, 3], [0, 0, 1, 0, 0, 0, 0]),
    (3, [-1, 1, -1, 1, -1, np.nan, 1], [0, 0, 1, 0, 1, 0, 0]),
    (4, [-1, -.5, .5, 2, 1, np.nan, 3], [0, 0, 1, 1, 0, 0, 0]),
    (5, [-1, -.5, .5, 2, 1, np.nan, 3], [0, 0, 0, 0, 1, 0, 0]),
])
def test_crossing_and_slope_predicates_require_available_prior_value(op, values, expected):
    bank = handwritten_bank([0] * len(values))
    bank.features[0] = values
    rule = handwritten_rule(e0_op=op, e0_level=4 if op == 4 else 3)
    terms, votes, _ = _parse_rules(bank, rule, _categories(bank))
    np.testing.assert_array_equal(exotic_search._compile_signals(bank.features, terms, votes, 0, len(values))[0], expected)


@pytest.mark.parametrize("change", [
    {"e0_feature": 99}, {"e0_feature": -1}, {"e0_op": 6}, {"e0_level": len(THRESHOLDS)},
    {"e1_feature": 0}, {"entry_votes": 0}, {"entry_votes": 5}, {"exit_votes": 3},
    {"gate_feature": 1}, {"gate_feature": 0, "gate_op": 2}, {"stop_loss": -.1},
    {"max_holding": 0}, {"cooldown": -1}, {"e3_op": 1},
])
def test_malformed_grammar_rejected_before_ledger(change):
    with pytest.raises(ValueError):
        run(handwritten_bank([0] * 5), handwritten_rule(**change))


def test_schema_ids_and_unsafe_integer_parameters_rejected():
    bank, rules = handwritten_bank([0] * 5), handwritten_rule()
    with pytest.raises(ValueError, match="Missing grammar"):
        run(bank, rules.drop("e0_op"))
    with pytest.raises(ValueError, match="rule IDs"):
        run(bank, pl.concat([rules, rules]))
    for name, value in [("cooldown", 1e20), ("max_holding", 2**63 - 1), ("e0_feature", .5)]:
        with pytest.raises(ValueError, match="integer"):
            run(bank, rules.with_columns(pl.lit(value).alias(name)))


def test_unobserved_opens_wait_and_terminal_close_must_be_observed():
    bank = handwritten_bank([1, 0, 0, 0, 0], opening=[100, 20, 30, 120, 120], close=[100] * 4 + [120],
                            volume=[1., 0., 0., 1., 1.])
    got = run(bank, fee_rate=0, slippage_rate=0)
    assert got["final_equity"][0] == 1 and got["exposure_pct"][0] == 40
    bank.frame = bank.frame.with_columns(pl.when(pl.int_range(pl.len()) == 4).then(False)
                                         .otherwise(pl.col("close_fillable")).alias("close_fillable"))
    with pytest.raises(ValueError, match="terminal"):
        run(bank)


def test_window_and_batch_slices_are_fresh_and_equivalent():
    bank = handwritten_bank([1, 0, -1, 1, 0, -1, 0])
    rules = pl.concat([handwritten_rule(), handwritten_rule(stop_loss=.05).with_columns(
        pl.lit(15, dtype=pl.UInt64).alias("rule_id"))])
    assert run(bank, rules, batch_size=1).equals(run(bank, rules, batch_size=10))
    sliced = evaluate_rules(bank, rules.slice(1), ORIGIN + timedelta(days=3), ORIGIN + timedelta(days=7), .006, .0002)
    assert sliced["rule_id"][0] == 15 and sliced["completed_trades"][0] == 1
    with pytest.raises(ValueError, match="outside"):
        evaluate_rules(bank, rules, ORIGIN - timedelta(days=1), ORIGIN + timedelta(days=7), .006, .0002)


def test_missing_daily_input_rejected_and_empty_rules_supported(bank):
    with pytest.raises(ValueError, match="dense"):
        build_feature_bank(candles(100).filter(pl.int_range(pl.len()) != 50))
    empty = evaluate_rules(bank, generate_rules(bank, 0), datetime(2017, 1, 1), datetime(2017, 2, 1), .006, .0002)
    assert empty.height == 0 and "final_equity" in empty.columns


def test_invalid_ohlc_and_truncated_transformer_fail_closed(monkeypatch):
    with pytest.raises(ValueError, match="OHLC range"):
        build_feature_bank(candles(20).with_columns(pl.lit(1.).alias("high")))
    original = TA.SMA
    monkeypatch.setattr(TA, "SMA", lambda frame, **kwargs: original(frame, **kwargs).slice(0, len(frame) - 1))
    with pytest.raises(ValueError, match="truncated series"):
        build_feature_bank(candles(20))


def test_bank_shape_category_and_sampling_guards():
    malformed = handwritten_bank([0] * 5)
    malformed.features = malformed.features[:3]
    with pytest.raises(ValueError, match="shape or catalog"):
        generate_rules(malformed, 10)
    malformed = handwritten_bank([0] * 5)
    malformed.metadata = malformed.metadata.with_columns(pl.lit("unknown").alias("category"))
    with pytest.raises(ValueError, match="Unknown feature"):
        generate_rules(malformed, 10)
    malformed.metadata = malformed.metadata.with_columns(pl.lit("momentum").alias("category"))
    with pytest.raises(ValueError, match="at least two categories"):
        generate_rules(malformed, 10)
    for bad_count in [-1, 1.5, True]:
        with pytest.raises(ValueError, match="nonnegative integer"):
            generate_rules(handwritten_bank([0] * 5), bad_count)


def test_sampler_retries_actual_duplicate_parameter_tuples(bank, monkeypatch):
    original, sizes = exotic_search._sample_rules, []

    def sample_with_initial_duplicate(*args):
        sampled = original(*args)
        sizes.append(len(sampled))
        return pl.concat([sampled.head(len(sampled) - 1), sampled.head(1)]) if len(sizes) == 1 else sampled

    monkeypatch.setattr(exotic_search, "_sample_rules", sample_with_initial_duplicate)
    rules = generate_rules(bank, 20, 17)
    assert sizes == [20, 1]
    assert len(rules) == rules.drop("rule_id").unique().height == 20
    assert rules["rule_id"].to_list() == list(range(20))


def test_unavailable_history_keeps_fixed_catalog_and_sampling_probabilities(bank):
    short = build_feature_bank(candles(6))  # no complete week, nor sufficient daily scaling history
    assert short.metadata["name"].to_list() == bank.metadata["name"].to_list()
    assert np.isnan(short.features).all()
    assert generate_rules(short, 100, 91).equals(generate_rules(bank, 100, 91))


def test_missing_nonnumeric_and_noncanonical_rules_rejected():
    bank, rule = handwritten_bank([0] * 5), handwritten_rule()
    for value in [None, "bad"]:
        with pytest.raises(ValueError, match="Non-numeric or missing"):
            run(bank, rule.with_columns(pl.lit(value).alias("stop_loss")))
    for changes in [{"e0_feature": 1, "e1_feature": 0}, {"e1_feature": -1, "e1_level": 0},
                    {"x1_feature": -1, "x1_level": 0}]:
        with pytest.raises(ValueError, match="active and canonically ordered"):
            run(bank, handwritten_rule(**changes))


def test_invalid_costs_batches_and_empty_windows_rejected():
    bank = handwritten_bank([0] * 5)
    for kwargs in [{"fee_rate": np.nan}, {"fee_rate": -1}, {"slippage_rate": 1},
                   {"batch_size": 0}, {"batch_size": 1.5}]:
        with pytest.raises(ValueError, match="Invalid fee, slippage, or batch size"):
            run(bank, **kwargs)
    with pytest.raises(ValueError, match="Empty evaluation window"):
        evaluate_rules(bank, handwritten_rule(), ORIGIN, ORIGIN, .006, .0002)
