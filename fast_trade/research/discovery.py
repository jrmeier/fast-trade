"""Seeded, finite searches and a latest-close swing signal scanner."""

from collections.abc import Callable
from math import isfinite, prod
from random import Random

import numpy as np
import polars as pl


KEYS = ("family", "lookback", "trend", "threshold", "horizon")
OPTIONAL_KEYS = ("stop_loss", "confirm")


def _pool(grid: dict, trials: int, rng: Random | None, *, adaptive: bool = False) -> list[dict]:
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 0:
        raise ValueError("trials must be a nonnegative integer")
    keys = KEYS + tuple(key for key in OPTIONAL_KEYS if key in grid)
    if set(grid) != set(keys) or any(not isinstance(grid[key], list) for key in keys):
        raise ValueError(f"grid requires lists for {KEYS} and optionally {OPTIONAL_KEYS}")
    axes = [list(dict.fromkeys(grid[key])) for key in keys]
    size = prod(map(len, axes))
    count = min(max(256, 4 * trials) if adaptive and trials else trials, size)
    # Decode sampled positions in product order without materializing the grid.
    positions = range(count) if rng is None else rng.sample(range(size), count)
    result = []
    for position in positions:
        values = []
        for axis in reversed(axes):
            position, index = divmod(position, len(axis))
            values.append(axis[index])
        result.append(dict(zip(keys, reversed(values))))
    return result


def candidates(grid: dict, method: str, trials: int, seed: int) -> list[dict]:
    """Take a product prefix in KEYS then OPTIONAL_KEYS order or sample without replacement."""
    if method not in ("grid", "random"):
        raise ValueError("candidates supports grid and random")
    return _pool(grid, trials, Random(seed) if method == "random" else None)


def _offspring(history: list, pool: list[dict], rng: Random) -> int:
    """Cross two elite parents, mutate one gene and choose the closest unused rule."""
    elite = sorted(history, key=lambda pair: pair[1], reverse=True)[:4]
    first, second = rng.sample(elite, 2)
    keys = tuple(first[0])
    child = {key: rng.choice((first, second))[0][key] for key in keys}
    gene = rng.choice(keys)
    child[gene] = rng.choice(pool)[gene]
    return max(range(len(pool)), key=lambda i: sum(pool[i][key] == child[key] for key in keys))


def _upper_confidence(history: list, pool: list[dict]) -> int:
    """Fit a fixed-kernel Gaussian process and maximize mean plus two standard deviations."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern

    rules = [rule for rule, _ in history] + pool
    categorical = ("family", "confirm")
    numeric = [key for key in rules[0] if key not in categorical]
    # One-hot encode each axis separately, including an explicit null confirmation.
    levels = [(key, value) for key in categorical if key in rules[0]
              for value in dict.fromkeys(rule[key] for rule in rules)]
    features = np.array([
        [rule[key] == value for key, value in levels] + [rule[key] for key in numeric]
        for rule in rules
    ], dtype=float)
    span = np.ptp(features, axis=0)
    features = (features - features.min(axis=0)) / np.where(span == 0, 1, span)
    split = len(history)
    model = GaussianProcessRegressor(kernel=Matern(), optimizer=None, normalize_y=True, alpha=1e-6)
    model.fit(features[:split], [score for _, score in history])
    mean, std = model.predict(features[split:], return_std=True)
    return int(np.argmax(mean + 2 * std))


def search(grid: dict, method: str, trials: int, seed: int,
           objective: Callable[[dict], float]) -> list[tuple[dict, float]]:
    """Maximize a finite score, returning all evaluations in order.

    Adaptive methods start with four seeded draws and consider at most
    max(256, 4 * trials) distinct rules, including the initial draws.
    """
    if method in ("grid", "random"):
        pool = candidates(grid, method, trials, seed)
    elif method in ("genetic", "bayesian"):
        rng = Random(seed)
        pool = _pool(grid, trials, rng, adaptive=True)
    else:
        raise ValueError(f"unknown search method: {method}")

    history = []
    for step in range(min(trials, len(pool))):
        if method in ("grid", "random"):
            rule = pool[step]
        elif step < 4 or len(pool) == 1:
            rule = pool.pop(0)
        elif method == "genetic":
            rule = pool.pop(_offspring(history, pool, rng))
        else:
            rule = pool.pop(_upper_confidence(history, pool))
        score = float(objective(rule.copy()))
        if not isfinite(score):
            raise ValueError("objective must return a finite score")
        history.append((rule, score))
    return history


def scan(panel: dict[str, pl.DataFrame], flags: dict[str, np.ndarray], candidate: dict) -> list[dict]:
    """Rank latest signals by fractional close return over lookback bars, highest first."""
    lookback = candidate["lookback"]
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")
    ideas = []
    for asset, frame in panel.items():
        signals = flags[asset]
        if signals.shape != (frame.height,):
            raise ValueError(f"signals must align with {asset}")
        if frame.height <= lookback or not signals[-1]:
            continue
        close = frame["close"]
        start, end = close[-lookback - 1], close[-1]
        if any(value is None or not isfinite(value) or value <= 0 for value in (start, end)):
            continue
        ideas.append({"asset": asset, "date": frame["date"][-1].isoformat(), "score": end / start - 1})
    return sorted(ideas, key=lambda row: (-row["score"], row["asset"]))
