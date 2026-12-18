"""Fixed utility estimators fitted solely to caller-supplied matured observations.

The caller owns chronology, feature/HMM fitting, labels, and rolling selection.
Target column zero is cash; all other columns retain their caller-supplied IDs.
"""

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


_METHODS = ("mean", "ridge", "analog", "trees", "hmm")


def _finite_matrix(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a two-dimensional real numeric array")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _state_probabilities(values: np.ndarray, columns: np.ndarray) -> np.ndarray:
    probabilities = values[:, columns]
    if ((probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError("state_columns must select probabilities in [0,1] whose rows sum to one")
    return probabilities


def fit_predict(method: str, train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, *,
                state_columns: Sequence[int] | np.ndarray | None = None, seed: int = 20261024) -> np.ndarray:
    """Predict utility with a predeclared mean, ridge, analog, trees, or hmm router.

    Require finite real matrices (n,p), (n,k), (m,p), with n,p,k positive.
    Cash targets (column 0) must be exactly zero. Empty queries are supported.
    Scaling for ridge/analog is fitted on train_x only. HMM routing uses only
    the probability columns explicitly selected by unique integer indices,
    shrinking each soft-state target mean toward the global mean by 20 rows.
    No inputs are modified. Invalid inputs/nonfinite results raise ValueError.
    """
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    train_x = _finite_matrix(train_x, "train_x")
    train_y = _finite_matrix(train_y, "train_y")
    query_x = _finite_matrix(query_x, "query_x")
    if not len(train_x) or not train_x.shape[1] or not train_y.shape[1]:
        raise ValueError("training rows, features, and targets must be nonempty")
    if len(train_y) != len(train_x) or query_x.shape[1] != train_x.shape[1]:
        raise ValueError("train rows and train/query feature widths must match")
    if (train_y[:, 0] != 0).any():
        raise ValueError("train_y column 0 must be exactly zero cash utility")
    seed = _integer(seed, "seed")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be in [0, 2**32-1]")
    if method == "hmm":
        columns = np.asarray(state_columns)
        if (columns.ndim != 1 or not columns.size or columns.dtype.kind not in "iu"
                or (columns < 0).any() or (columns >= train_x.shape[1]).any()
                or len(np.unique(columns)) != len(columns)):
            raise ValueError("state_columns must be nonempty unique integer feature indices in range")
        train_p = _state_probabilities(train_x, columns)
        query_p = _state_probabilities(query_x, columns)
    if not len(query_x):
        return np.empty((0, train_y.shape[1]), dtype=np.float64)

    if method == "mean":
        predicted = np.tile(train_y.mean(axis=0), (len(query_x), 1))
    elif method == "hmm":
        state_means = (train_p.T @ train_y + 20 * train_y.mean(axis=0)) / (train_p.sum(axis=0)[:, None] + 20)
        predicted = query_p @ state_means
    elif method == "trees":
        model = ExtraTreesRegressor(
            n_estimators=256, max_depth=5, min_samples_leaf=max(10, (len(train_x) + 19) // 20),
            max_features=1.0, random_state=seed, n_jobs=1,
        )
        targets = train_y[:, 0] if train_y.shape[1] == 1 else train_y
        predicted = model.fit(train_x, targets).predict(query_x)
    else:
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(train_x)
        scaled_query = scaler.transform(query_x)
        if method == "ridge":
            predicted = Ridge(alpha=100).fit(scaled_train, train_y).predict(scaled_query)
        else:
            predicted = np.empty((len(query_x), train_y.shape[1]), dtype=np.float64)
            for row, query in enumerate(scaled_query):
                # Direct differences avoid cancellation in the norm expansion.
                with np.errstate(over="ignore", invalid="ignore"):
                    delta = scaled_train - query
                    distances = np.einsum("ij,ij->i", delta, delta)
                if not np.isfinite(distances).all():
                    raise ValueError("Nonfinite analog distances")
                neighbors = np.argsort(distances, kind="stable")[:min(32, len(train_x))]
                predicted[row] = train_y[neighbors].mean(axis=0)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(len(query_x), train_y.shape[1])
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite predicted utility")
    predicted[:, 0] = 0.0
    return predicted


def choose_expert(predicted: np.ndarray) -> np.ndarray:
    """Return first best target ID per row if utility > 0; otherwise cash ID 0."""
    predicted = _finite_matrix(predicted, "predicted")
    if not predicted.shape[1]:
        raise ValueError("predicted must include at least the cash target")
    best = np.argmax(predicted, axis=1)
    return np.where(predicted[np.arange(len(predicted)), best] > 0, best, 0)


def temporal_train_mask(starts: np.ndarray, horizon: int, forecast_start: int,
                        lookback_days: int = 1095) -> np.ndarray:
    """Select matured starts within the inclusive daily-ordinal lookback window.

    Label END is exclusive: starts + horizon == forecast_start is already known.
    The caller supplies daily integer indices, not timestamps in smaller units.
    """
    starts = np.asarray(starts)
    if starts.ndim != 1 or starts.dtype.kind not in "iu":
        raise ValueError("starts must be a one-dimensional integer array")
    horizon = _integer(horizon, "horizon")
    forecast_start = _integer(forecast_start, "forecast_start")
    lookback_days = _integer(lookback_days, "lookback_days")
    if horizon <= 0 or lookback_days < 0:
        raise ValueError("horizon must be positive and lookback_days nonnegative")
    # Python integer arithmetic also handles int64/uint64 boundaries without wraparound.
    starts = starts.astype(object)
    return (starts <= forecast_start - horizon) & (starts >= forecast_start - lookback_days)
