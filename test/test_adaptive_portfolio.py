"""Synthetic allocator checks and an independent shared-cash inventory ledger."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fast_trade.ml import adaptive_portfolio as ap
from fast_trade.ml.regime_experts import build_experts


@pytest.fixture(params=["compiled", "python"], autouse=True)
def execution(request, monkeypatch):
    if request.param == "python":
        for name in ("_weights", "_mark", "_rebalance", "_simulate", "_training"):
            monkeypatch.setattr(ap, name, getattr(ap, name).py_func)


def panel(days=20, assets=3, seed=None):
    rng = np.random.default_rng(seed)
    opens = np.full((days, assets), 100., dtype=np.float64)
    closes = opens.copy()
    targets = np.ones((days, assets, 50), dtype=np.uint8)
    targets[:, :, 0] = 0
    features = np.zeros((days, assets, 4), dtype=np.float64)
    vols = np.full((days, assets), .2)
    if seed is not None:
        opens *= np.exp(rng.normal(0, .1, opens.shape))
        closes *= np.exp(rng.normal(0, .1, closes.shape))
        targets[:, :, 2:] = rng.integers(0, 2, (days, assets, 48), dtype=np.uint8)
        features[:] = rng.uniform(-1, 1, features.shape)
        features[:, :, 2] = rng.uniform(0, .4, (days, assets))
        vols[:] = rng.uniform(.05, 1.2, vols.shape)
    dates = np.datetime64("2020-01-01") + np.arange(days).astype("timedelta64[D]")
    return ap.PortfolioPanel(dates, opens, closes, targets, features, tuple(f"A{i}" for i in range(assets)), vols)


def genes():
    g = np.zeros(40, dtype=np.int64)
    g[8:16], g[16:32] = 1, 4
    g[32:40] = [4, 4, 0, 0, 3, 0, 0, 4]
    return g


def replay(p, g=None, **kwargs):
    arguments = dict(genes_by_policy=genes()[None] if g is None else np.atleast_2d(g),
                     policy_for_decision=np.zeros(len(p.dates), dtype=np.int64),
                     start=1, stop=len(p.dates), fee=.006, slip=.0002, return_path=True)
    arguments.update(kwargs)
    return ap.simulate_path(p, **arguments)


def reference_weights(p, g, t, mask):
    """Vectorized equations from the declared policy, no production helpers."""
    f, vol = p.features[t], p.annual_vol[t]
    eligible = mask & np.isfinite(f).all(axis=1) & np.isfinite(vol)
    eligible &= f[:, 2] <= [.1, .2, .3, .5, 1][g[39]]
    out = np.zeros(len(mask))
    if not eligible.any():
        return out
    f, vol = f[eligible], vol[eligible]
    family = np.maximum(0., g[8:16] + f[:, 0, None] * (g[16:24] - 4)
                        + f[:, 1, None] * (g[24:32] - 4))
    chosen = p.expert_targets[t, eligible][:, 2 + np.arange(8) * 6 + g[:8]]
    participation = np.divide((family * chosen).sum(axis=1), family.sum(axis=1),
                              out=np.zeros(len(f)), where=family.sum(axis=1) > 0)
    base = np.power(np.maximum(vol, .01), -[0, .5, 1][g[34]]) * np.exp([0, .5, 1, 2][g[35]] * f[:, 3])
    u = [.0, .25, .5, .75, 1][g[32]] * base / base.sum() * participation
    risk = np.dot(u, vol)
    scale = min(1., [.1, .2, .4, .8, 2][g[33]] / risk) if risk else 1.
    out[eligible] = np.minimum([.15, .2, .25, .35][g[36]], u * scale)
    return out


def reference_account(p, genome, policies, start, stop, fee, slip, delay=0, mask=None):
    """Inventory ledger with a bisection cash-budget solve, not kernel algebra."""
    mask = np.ones(len(p.assets), dtype=bool) if mask is None else mask
    quantity = np.zeros(len(p.assets))
    cash, last = 1., -100000
    points, holdings, allocations, exposures = [], [], [], []
    fees, slippage, turnover, buys, sells = 0., 0., 0., 0, 0
    for d in range(start, stop):
        before = cash + quantity @ p.opens[d]
        points.append(before)
        decision = d - 1 - delay
        which = policies[decision] if decision >= 0 else -1
        target = np.zeros(len(quantity))
        band, spacing = 0., 1
        if which >= 0 and genome[which, 32] > 0:
            g = genome[which]
            target = reference_weights(p, g, decision, mask)
            band, spacing = [0, .025, .05, .1, .2][g[37]], [1, 3, 7, 14, 30][g[38]]
        current = np.r_[quantity * p.opens[d] / before, cash / before]
        desired = np.r_[target, 1 - target.sum()]
        if np.abs(current - desired).sum() > max(band, 1e-12) and d - last >= spacing:
            # Find NAV for which the residual cash equals the desired cash.
            lower, upper = 0., before
            original_values = quantity * p.opens[d]
            for _ in range(100):
                nav = (lower + upper) / 2
                delta = target * nav - original_values
                purchases, sales = delta.clip(0).sum(), (-delta).clip(0).sum()
                leftover = cash + sales * (1 - slip) * (1 - fee) - purchases * (1 + slip) * (1 + fee)
                if leftover > (1 - target.sum()) * nav:
                    lower = nav
                else:
                    upper = nav
            desired_quantity = target * ((lower + upper) / 2) / p.opens[d]
            deltas = desired_quantity - quantity
            count = 0
            for buy in (False, True):
                for a in range(len(quantity)):
                    raw = abs(deltas[a]) * p.opens[d, a]
                    if raw <= 1e-14 * before or (deltas[a] > 0) != buy:
                        continue
                    fill = p.opens[d, a] * (1 + slip if buy else 1 - slip)
                    quote, charge = abs(deltas[a]) * fill, abs(deltas[a]) * fill * fee
                    cash += -(quote + charge) if buy else quote - charge
                    quantity[a] += deltas[a]
                    fees += charge
                    slippage += raw * slip
                    turnover += raw
                    buys += int(buy)
                    sells += int(not buy)
                    count += 1
            assert cash >= -1e-12 * before
            cash = max(cash, 0.)
            if count:
                last = d
        points.append(cash + quantity @ p.opens[d])
        close_before = cash + quantity @ p.closes[d]
        points.append(close_before)
        exposures.append(quantity @ p.closes[d] / close_before)
        if d == stop - 1:
            for a in range(len(quantity)):
                if quantity[a] > 0:
                    raw = quantity[a] * p.closes[d, a]
                    quote, charge = raw * (1 - slip), raw * (1 - slip) * fee
                    cash += quote - charge
                    fees += charge
                    slippage += raw * slip
                    turnover += raw
                    quantity[a] = 0.
                    sells += 1
        points.append(cash + quantity @ p.closes[d])
        holdings.append(quantity.copy())
        allocations.append(target)
    marked = np.r_[1., points]
    dd = np.max(1 - marked / np.maximum.accumulate(marked))
    metrics = [cash, 100 * (cash - 1), 100 * dd, np.log(cash) - .5 * dd, turnover,
               fees + slippage, buys, sells, np.mean(exposures), fees, slippage]
    return np.array(metrics), np.array(points).reshape(-1, 4), np.array(holdings), np.array(allocations)


@pytest.mark.parametrize("fee,slip,delay", [(0, 0, 0), (.006, .0002, 0), (.008, .0005, 2), (.5, .4, 1)])
def test_physical_shared_account_matches_independent_ledger(fee, slip, delay):
    p = panel(30, 4, 310)
    genome = ap.sample_genes(np.random.default_rng(812), 5)
    genome[0] = genes()
    genome[1, 32], genome[1, 38] = 4, 0
    policies = np.repeat(np.arange(5), 6).astype(np.int64)
    expected, points, quantities, weights = reference_account(p, genome, policies, 1, 30, fee, slip, delay)
    result = replay(p, genome, policy_for_decision=policies, fee=fee, slip=slip, delay=delay)
    np.testing.assert_allclose([result[n] for n in ap.METRIC_NAMES], expected, rtol=1e-11, atol=2e-12)
    np.testing.assert_allclose(result["path"]["equity_points"], points, rtol=1e-11, atol=2e-12)
    np.testing.assert_allclose(result["path"]["quantities"], quantities, rtol=1e-11, atol=2e-12)
    np.testing.assert_allclose(result["path"]["target_weights"], weights, atol=1e-14)
    assert (result["path"]["cash"] >= 0).all()
    assert (result["path"]["quantities"] >= 0).all()
    assert result["transaction_count"] == result["buy_transactions"] + result["sell_transactions"]
    assert result["cost"] == pytest.approx(result["path"]["fees"].sum() + result["path"]["slippage"].sum())


def test_participation_halves_gross_and_does_not_renormalize():
    p = panel(3, 4)
    targets = p.expert_targets.copy()
    targets[:, :, 2 + 4 * 6:] = 0  # four of eight equal family weights
    half = replace(p, expert_targets=targets)
    full_result, half_result = replay(p, fee=0, slip=0), replay(half, fee=0, slip=0)
    np.testing.assert_allclose(full_result["path"]["target_weights"], .25)
    np.testing.assert_allclose(half_result["path"]["target_weights"], .125)
    assert half_result["average_exposure"] == pytest.approx(.5)
    assert half_result["path"]["cash"][0] == pytest.approx(.5)


def test_volatility_then_asset_cap_no_redistribution_and_tilt_formula():
    p = panel(4, 3)
    vols = np.tile([.1, .2, .8], (4, 1))
    features = p.features.copy()
    features[:, :, 3] = [-.5, 0, .5]
    p = replace(p, annual_vol=vols, features=features)
    g = genes()
    g[33:37] = [0, 2, 3, 0]
    expected = reference_weights(p, g, 0, np.ones(3, dtype=bool))
    raw_base = np.array([10 * np.exp(-1), 5., 1.25 * np.exp(1)])
    u = raw_base / raw_base.sum()
    np.testing.assert_allclose(expected, np.minimum(.15, u * (.1 / (u @ vols[0]))))
    r = replay(p, g, fee=0, slip=0)
    np.testing.assert_allclose(r["path"]["target_weights"][0], expected)
    assert expected.sum() < 1 and expected.max() <= .15
    # Volatility below reference never scales UP an underinvested portfolio.
    g[32], g[33] = 1, 4
    assert replay(p, g, fee=0, slip=0)["path"]["target_weights"][0].sum() <= .25


def test_missing_gated_and_masked_assets_excluded_from_base_normalization():
    p = panel(4, 5)
    f, vol = p.features.copy(), p.annual_vol.copy()
    f[:, 0, 0], f[:, 1, 2], vol[:, 2] = np.nan, .5, np.nan
    p = replace(p, features=f, annual_vol=vol)
    g = genes()
    g[32], g[39] = 1, 0
    r = replay(p, g, asset_mask=np.array([True, True, True, False, True]))
    np.testing.assert_allclose(r["path"]["target_weights"], np.tile([0, 0, 0, 0, .25], (3, 1)))
    r = replay(p, g, asset_mask=np.zeros(5, dtype=bool))
    assert r["final_equity"] == 1 and r["transaction_count"] == 0
    # Gate equality is eligible; zero vol remains finite through the .01 floor.
    f[:, 1, 2], vol[:, 4] = .1, 0
    r = replay(replace(p, features=f, annual_vol=vol), g)
    assert r["path"]["target_weights"][0, 1] > 0


def test_zero_family_weights_cash_and_cash_canonicalization_across_refit():
    p, g = panel(5, 2), genes()
    g[8:16], g[16:32] = 0, 4
    assert replay(p, g)["transaction_count"] == 0
    cash = genes()
    cash[32], cash[37:39] = 0, 4  # bypass controls, even after a recent buy
    np.testing.assert_array_equal(ap.canonical_genes(cash), np.zeros((1, 40), dtype=np.int64))
    policies = np.array([0, 1, 1, 1, 1])
    r = replay(p, np.stack([genes(), cash]), policy_for_decision=policies)
    assert (r["path"]["quantities"][0] > 0).all()
    assert (r["path"]["quantities"][1:] == 0).all()
    same = replay(p, np.stack([genes(), np.zeros(40, dtype=np.int64)]), policy_for_decision=policies)
    np.testing.assert_array_equal(r["path"]["nav"], same["path"]["nav"])


def test_band_includes_cash_spacing_counts_executions_and_cash_policy_exits():
    p, g = panel(7, 1), genes()
    g[36:39] = [0, 4, 1]  # .15 cap, .20 band, every 3 days
    targets = p.expert_targets.copy()
    targets[1:4, :, 2:] = 0
    p = replace(p, expert_targets=targets)
    r = replay(p, g, fee=0, slip=0)
    # L1 .15 asset + .15 cash exceeds .20; cannot trade again until day4.
    np.testing.assert_array_equal(r["path"]["rebalanced"], [True, False, False, True, False, False])
    np.testing.assert_allclose(r["path"]["quantities"][:3, 0], .0015)
    assert r["path"]["quantities"][3, 0] == 0
    policies = np.array([0, -1, -1, -1, -1, -1, -1])
    r = replay(p, g, fee=0, slip=0, policy_for_decision=policies)
    assert r["path"]["quantities"][1, 0] == 0


def test_delayed_execution_uses_then_current_policy_and_no_current_close():
    p = panel(5, 1)
    policies = np.array([0, 1, 1, 1, 1])
    genome = np.stack([genes(), np.zeros(40, dtype=np.int64)])
    r = replay(p, genome, policy_for_decision=policies, delay=1, fee=0, slip=0)
    np.testing.assert_array_equal(r["path"]["decision_index"], [-1, 0, 1, 2])
    np.testing.assert_array_equal(r["path"]["policy_index"], [-1, 0, 1, 1])
    assert r["path"]["quantities"][0, 0] == 0
    assert r["path"]["quantities"][1, 0] > 0  # original policy, despite current cash policy
    assert r["path"]["quantities"][2, 0] == 0
    assert replay(p, start=0)["path"]["quantities"][0, 0] == 0


def test_policy_boundary_carries_inventory_and_final_close_only_liquidates():
    p = panel(6, 3)
    g = genes()
    other = g.copy()
    other[:8] = 5  # equivalent targets in fixture; distinct policy ID
    r = replay(p, np.stack([g, other]), policy_for_decision=np.array([0, 0, 1, 1, 1, 1]))
    single = replay(p, g)
    np.testing.assert_array_equal(r["path"]["equity_points"], single["path"]["equity_points"])
    assert r["buy_transactions"] == r["sell_transactions"] == 3
    assert r["path"]["turnover"][1:-1].sum() == 0
    assert (r["path"]["quantities"][-1] == 0).all()
    assert r["path"]["equity_points"][-1, 3] < r["path"]["equity_points"][-1, 2]


def test_open_gap_drawdown_marks_and_single_day_terminal_cost():
    p = panel(4, 3)
    opens, closes = p.opens.copy(), p.closes.copy()
    opens[2], closes[1] = 50, 200
    p = replace(p, opens=opens, closes=closes)
    g = genes()
    g[37:39] = [4, 4]  # retain inventory through gap
    r = replay(p, g, fee=0, slip=0)
    assert r["max_drawdown_pct"] == pytest.approx(75)
    assert r["path"]["equity_points"][1, 0] == pytest.approx(.5)
    one = replay(panel(2, 3), stop=2)
    expected = (1 - .0002) * (1 - .006) / ((1 + .0002) * (1 + .006))
    assert one["final_equity"] == pytest.approx(expected)
    assert one["cost"] == pytest.approx(1 - expected)
    assert one["max_drawdown_pct"] == pytest.approx(100 * (1 - expected))


def test_batch_training_matches_reference_and_independent_fold_resets():
    p = panel(25, 3, 412)
    genome = ap.sample_genes(np.random.default_rng(304), 6)
    genome[0] = genes()
    genome[1] = 0
    folds = [(1, 10), (10, 20), (20, 25)]
    actual = ap.evaluate_training(p, genome, folds, .006, .0002)
    assert actual.shape == (6, 3, 4) and actual.dtype == np.float64
    for i, g in enumerate(genome):
        for j, (start, stop) in enumerate(folds):
            ref, _, _, _ = reference_account(p, g[None], np.zeros(25, dtype=np.int64), start, stop, .006, .0002)
            np.testing.assert_allclose(actual[i, j], [ref[0], ref[2], ref[4], ref[6] + ref[7]], atol=2e-12)
    np.testing.assert_array_equal(actual[1], [[1, 0, 0, 0]] * 3)
    assert ap.evaluate_training(p, np.empty((0, 40), dtype=np.int64), folds, 0, 0).shape == (0, 3, 4)


def test_future_suffix_cannot_change_past_allocations_or_training():
    p = panel(40, 3, 51)
    g = genes()[None]
    names = ("features", "annual_vol", "opens", "closes", "expert_targets")
    f, v, o, c, t = [getattr(p, name).copy() for name in names]
    f[20:], v[20:], o[20:], c[20:], t[20:, :, 2:] = 0, 5, 10000, 30000, 0
    altered = replace(p, features=f, annual_vol=v, opens=o, closes=c, expert_targets=t)
    np.testing.assert_array_equal(ap.evaluate_training(p, g, [(1, 20)], .006, .0002),
                                  ap.evaluate_training(altered, g, [(1, 20)], .006, .0002))
    # At open20 allocation is still based on close19, despite a radically different close20 context.
    original, changed = replay(p), replay(altered)
    np.testing.assert_array_equal(original["path"]["target_weights"][:20], changed["path"]["target_weights"][:20])


def candles(n=400, start=0, flat=False):
    i = np.arange(start, start + n)
    close = np.full(n, 100.) if flat else 100 * np.exp(.001 * i + .1 * np.sin(i / 11))
    return pl.DataFrame({"date": [datetime(2018, 1, 1) + timedelta(days=int(j)) for j in i],
                         "open": close, "high": close * 1.01, "low": close * .99,
                         "close": close, "volume": np.full(n, 100.)})


def test_panel_reuses_full_history_experts_preserves_order_and_feature_equations():
    a, b = candles(400), candles(300, 100)
    p = ap.build_panel({"SECOND": b, "FIRST": a})
    assert p.assets == ("SECOND", "FIRST") and len(p.dates) == 300
    bank = build_experts(a)
    np.testing.assert_array_equal(p.expert_targets[:, 1], bank.targets[:, 100:].T)
    assert np.isnan(p.features[:119, 0, 2]).all()
    assert np.isfinite(p.features[20, 1]).all()  # history before common start retained
    i = 250
    c = a["close"].to_numpy()
    returns = np.diff(np.log(c))
    v20, v60 = np.std(returns[i - 20:i], ddof=1), np.std(returns[i - 60:i], ddof=1)
    expected = [np.clip(np.log(c[i] / c[i - 60]) / (v60 * np.sqrt(60)), -1, 1),
                np.clip(v20 / v60 - 1, -1, 1), 1 - c[i] / max(c[i - 119:i + 1]),
                np.clip(np.log(c[i] / c[i - 20]) / (v20 * np.sqrt(20)), -1, 1)]
    np.testing.assert_allclose(p.features[i - 100, 1], expected, atol=1e-12)
    assert p.annual_vol[i - 100, 1] == pytest.approx(v20 * np.sqrt(365))
    assert not p.features.flags.writeable and not p.opens.flags.writeable
    flat = ap.build_panel({"FLAT": candles(200, flat=True)})
    np.testing.assert_array_equal(flat.features[119:], 0)
    np.testing.assert_array_equal(flat.annual_vol[119:], 0)


def test_build_panel_prefix_and_future_perturbation_invariance():
    a = candles()
    p = ap.build_panel({"A": a})
    prefix = ap.build_panel({"A": a.head(350)})
    future = a.with_columns([pl.when(pl.int_range(pl.len()) >= 350).then(pl.col(c) * 7)
                            .otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close", "volume")])
    changed = ap.build_panel({"A": future})
    for name in ("features", "annual_vol", "expert_targets"):
        np.testing.assert_allclose(getattr(p, name)[:350], getattr(prefix, name), equal_nan=True, atol=1e-11)
        np.testing.assert_allclose(getattr(p, name)[:350], getattr(changed, name)[:350], equal_nan=True, atol=1e-11)


def test_sampling_reproducible_canonical_owned_and_no_global_rng():
    a = ap.sample_genes(np.random.default_rng(11), 20)
    np.random.seed(900)
    b = ap.sample_genes(np.random.default_rng(11), 20)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.int64 and a.shape == (20, 40)
    assert ((a >= 0) & (a < ap.GENE_SIZES)).all()
    assert ap.sample_genes(np.random.default_rng(1), 0).shape == (0, 40)
    copied = ap.canonical_genes(a)
    copied[:] = 0
    assert a.any()


@pytest.mark.parametrize("value", [np.zeros(40), np.zeros((2, 39), dtype=int), np.zeros((1, 1, 40), dtype=int),
                                   np.full(40, -1), np.full(40, 100), np.ones(40, dtype=bool)])
def test_bad_genomes_rejected(value):
    with pytest.raises(ValueError):
        ap.canonical_genes(value)


@pytest.mark.parametrize("kwargs", [dict(start=-1), dict(stop=0), dict(start=True), dict(stop=21),
                                    dict(delay=-1), dict(delay=1.5), dict(return_path=1),
                                    dict(fee=True), dict(fee=np.nan), dict(fee=1), dict(slip=-.1),
                                    dict(asset_mask=np.ones(3)), dict(asset_mask=np.ones(2, dtype=bool)),
                                    dict(policy_for_decision=np.zeros(20)),
                                    dict(policy_for_decision=np.full(20, -2)),
                                    dict(policy_for_decision=np.ones(20, dtype=int)),
                                    dict(policy_for_decision=np.zeros(19, dtype=int))])
def test_invalid_replay_requests_fail_closed(kwargs):
    with pytest.raises(ValueError):
        replay(panel(), **kwargs)


@pytest.mark.parametrize("folds", [[], [[1, 2, 3]], [[1., 2.]], [[-1, 2]], [[1, 50]], [[2, 2]]])
def test_invalid_training_folds_fail_closed(folds):
    with pytest.raises(ValueError):
        ap.evaluate_training(panel(), genes(), folds, 0, 0)


@pytest.mark.parametrize("field,value", [
    ("assets", ("A", "A", "C")), ("assets", ("", "B", "C")),
    ("dates", np.array(["2020-01-01"], dtype="datetime64[us]")),
    ("dates", np.array(["2020-01-01", "2020-01-03"], dtype="datetime64[D]")),
    ("dates", np.array(["NaT"], dtype="datetime64[D]")),
    ("opens", np.zeros((20, 3))), ("closes", np.full((20, 3), np.inf)),
    ("features", np.full((20, 3, 4), 2.)), ("features", np.full((20, 3, 4), -.5)),
    ("annual_vol", np.full((20, 3), -.1)), ("annual_vol", np.full((20, 3), np.inf)),
    ("expert_targets", np.full((20, 3, 50), 2, dtype=np.uint8)),
    ("expert_targets", np.zeros((20, 3, 50), dtype=np.uint8)),
    ("opens", np.ones((20, 2))), ("features", np.ones((20, 3, 4), dtype=np.float32))])
def test_invalid_panels_fail_closed(field, value):
    with pytest.raises(ValueError):
        replace(panel(), **{field: value})


def test_invalid_build_and_generator_and_panel_requests():
    for frames in ({}, [], {"": candles()}, {"A": candles(10), "B": candles(10, 100)}):
        with pytest.raises(ValueError):
            ap.build_panel(frames)
    for rng, count in ((None, 2), (np.random.default_rng(1), -1), (np.random.default_rng(1), True)):
        with pytest.raises(ValueError):
            ap.sample_genes(rng, count)
    with pytest.raises(ValueError):
        ap.evaluate_training(None, genes(), [(1, 2)], 0, 0)
    with pytest.raises(ValueError):
        ap.simulate_path(None, genes()[None], np.zeros(2, dtype=np.int64), 1, 2, 0, 0)


def test_price_overflow_fails_closed_and_empty_policies_can_stay_cash():
    p = panel(3, 3)
    prices = p.opens.copy()
    prices[1], prices[2] = 1e-300, 1e300
    broken = replace(p, opens=prices, closes=prices)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="Nonpositive or nonfinite"):
            replay(broken, fee=0, slip=0)
    cash = replay(p, np.empty((0, 40), dtype=np.int64), policy_for_decision=np.full(3, -1), return_path=False)
    assert cash["final_equity"] == 1 and cash["utility"] == 0 and "path" not in cash


def test_internal_inventory_guards_reject_corrupt_states():
    # A failed checkpoint/integration must not silently pass these accounting
    # guards, even though validated public paths cannot create such states.
    for cash, quantity, before, message in [
            (-1., 0., 1., "Unfunded"), (1., np.nan, 1., "quantity"),
            (1., 0., 2., "self-financing")]:
        with pytest.raises(ValueError, match=message):
            ap._rebalance(cash, np.array([quantity]), np.array([100.]), np.zeros(1), before, 0., 0.)


def test_finite_equity_with_overflowing_return_metric_fails_closed():
    p = panel(2, 3)
    opens, closes = p.opens.copy(), p.closes.copy()
    opens[1], closes[1] = 1., 1e307
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="Nonfinite portfolio metrics"):
            replay(replace(p, opens=opens, closes=closes), fee=0, slip=0)


def test_complete_sales_leave_no_rounding_residual_inventory():
    rng = np.random.default_rng(501)
    quantities, prices = rng.uniform(.001, .5, 20), rng.uniform(.01, 2000, 20)
    before = 1 + quantities @ prices
    cash, _, _, _, buys, sells = ap._rebalance(1., quantities, prices, np.zeros(20), before, .006, .0002)
    np.testing.assert_array_equal(quantities, 0.)
    assert buys == 0 and sells == 20 and cash > 0
