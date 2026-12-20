"""Pytest entrypoint wrapping the fast-trade offline eval suite."""

from __future__ import annotations

import pytest

from evals.runner import EVAL_REGISTRY


@pytest.mark.parametrize("name,category,fn", EVAL_REGISTRY, ids=[e[0] for e in EVAL_REGISTRY])
def test_offline_eval(name, category, fn):
    details = fn()
    assert isinstance(details, dict)
