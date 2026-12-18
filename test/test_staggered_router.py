import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("staggered", Path(__file__).parents[1] / "scripts/run_staggered_router.py")
staggered = importlib.util.module_from_spec(spec)
spec.loader.exec_module(staggered)


def replay(choices, exits, targets=None, fee=.006, slip=.0002):
    opens, closes = np.array([10., 10., 11., 12.]), np.array([10., 11., 12., 15.])
    if targets is None:
        targets = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8)
    return staggered.sleeve_path(opens, closes, targets, choices, exits, 1, 4, fee, slip)


def test_cash_and_hold_half_sleeves_sum_physical_wealth():
    choices = np.array([[0] * 4, [1] * 4])
    metrics, marks = replay(choices, np.zeros_like(choices, dtype=bool))
    hold = 1.5 * .994 * .9998 / (1.006 * 1.0002)
    assert metrics[0] == pytest.approx(.5 + .5 * hold)
    assert metrics[2] == metrics[3] == 1
    assert marks[-1, -1] == metrics[0]


def test_duplicate_sleeves_dont_multiply_capital_or_returns():
    single = np.ones((1, 4), dtype=np.int64)
    many = np.ones((15, 4), dtype=np.int64)
    a, ap = replay(single, np.zeros_like(single, dtype=bool))
    b, bp = replay(many, np.zeros_like(many, dtype=bool))
    np.testing.assert_allclose(ap, bp, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(a[[0, 1, 4, 5, 6, 7]], b[[0, 1, 4, 5, 6, 7]], rtol=1e-13, atol=1e-13)


def test_boundary_sale_and_reentry_charge_both_sides():
    choices = np.ones((1, 4), dtype=np.int64)
    exits = np.zeros_like(choices, dtype=bool)
    exits[0, 2] = True
    metrics, _ = replay(choices, exits)
    ratio = .994 * .9998 / (1.006 * 1.0002)
    assert metrics[0] == pytest.approx((12 / 10) * (15 / 12) * ratio ** 2)
    assert metrics[2] == metrics[3] == 2


def test_target_uses_previous_completed_close():
    choices = np.ones((1, 4), dtype=np.int64)
    targets = np.array([[0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int8)
    metrics, marks = replay(choices, np.zeros_like(choices, dtype=bool), targets, fee=0, slip=0)
    assert marks[0, 1] == marks[1, 1] == 1
    assert metrics[0] == pytest.approx(15 / 12)


def test_missing_choice_rejected():
    choices = np.full((1, 4), -1, dtype=np.int64)
    with pytest.raises(ValueError):
        replay(choices, np.zeros_like(choices, dtype=bool))
