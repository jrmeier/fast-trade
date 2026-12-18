"""Economic identities and causal timing for the portfolio research ledger."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("portfolio", Path(__file__).parents[1] / "scripts/run_portfolio_momentum.py")
portfolio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(portfolio)


def test_buy_and_sale_physical_costs():
    fee, slip = .006, .0002
    cash, qty, traded, cost = portfolio.rebalance(1., [0.], [10.], [1.], fee, slip)
    assert cash == pytest.approx(0, abs=1e-14)
    assert qty[0] == pytest.approx(1 / (10 * (1 + fee) * (1 + slip)))
    cash2, qty2, _, _ = portfolio.rebalance(cash, qty, [15.], [0.], fee, slip)
    assert cash2 == pytest.approx(qty[0] * 15 * (1 - fee) * (1 - slip))
    assert qty2[0] == 0


def test_unchanged_weights_have_no_turnover():
    cash, qty, traded, cost = portfolio.rebalance(.4, [.3, .3], [1., 1.], [.3, .3], .006, .0002)
    np.testing.assert_allclose(qty, [.3, .3], atol=1e-14)
    assert cash == pytest.approx(.4)
    assert traded < 1e-14 and abs(cost) < 1e-14


def test_multiasset_switch_is_self_financing():
    cash, qty, traded, cost = portfolio.rebalance(.1, [.9, 0.], [1., 2.], [.2, .6], .01, .02)
    physical_cash = .1 + (.9 - qty[0]) * .98 * .99 - qty[1] * 2 * 1.02 * 1.01
    equity = cash + qty @ np.array([1., 2.])
    assert cash == pytest.approx(physical_cash)
    assert cash / equity == pytest.approx(.2)
    np.testing.assert_allclose(qty * [1., 2.] / equity, [.2, .6])
    assert equity + cost == pytest.approx(1.)


def test_future_prices_cannot_change_current_target():
    policy = dict(kind="momentum", lookback=2, slots=2, positive=True)
    close = np.array([[10., 10., 10.], [11., 10., 9.], [12., 9., 8.], [13., 99., 77.], [1., 1., 1.]])
    expected = portfolio.target_weights(policy, close, 3)
    np.testing.assert_array_equal(expected, [.5, 0., 0.])
    close[3:] *= 100
    np.testing.assert_array_equal(portfolio.target_weights(policy, close, 3), expected)


def test_cash_and_hold_path():
    dates = np.arange(np.datetime64("2023-01-01"), np.datetime64("2023-01-04"))
    opens, closes = np.array([[10.], [11.], [12.]]), np.array([[11.], [12.], [15.]])
    row, _ = portfolio.simulate(dates, opens, closes, dict(name="cash", kind="cash"),
                                "2023-01-01", "2023-01-04", .006, .0002)
    assert row["final_equity"] == 1 and row["one_way_turnover"] == 0
    row, _ = portfolio.simulate(dates, opens, closes, dict(name="hold", kind="hold", asset=0),
                                "2023-01-01", "2023-01-04", .006, .0002)
    expected = 1.5 * (1 - .006) * (1 - .0002) / ((1 + .006) * (1 + .0002))
    assert row["final_equity"] == pytest.approx(expected)


@pytest.mark.parametrize("weights", [[-.1, .5], [.8, .8], [np.nan, 0.]])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        portfolio.rebalance(1., [0., 0.], [10., 10.], weights, .006, .0002)
