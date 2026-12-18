"""Train-only Gaussian HMM fitting and causal, forward-only daily filtering."""

import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ("log_return", "realized_vol", "range_pct", "momentum20", "volume_z")
DAY_US = 86_400_000_000


@dataclass
class FilterModel:
    scaler: StandardScaler
    hmm: GaussianHMM
    state_order: np.ndarray
    raw_state_means: np.ndarray
    training_dates: pl.Series
    training_probabilities: np.ndarray
    last_posterior: np.ndarray
    diagnostics: pl.DataFrame
    seed: int
    train_log_likelihood: float
    converged: bool
    iterations: int
    iteration_cap: int
    iteration_cap_reached: bool
    final_gain: float | None


def _dated(frame, allow_empty=False):
    if not isinstance(frame, pl.DataFrame) or "date" not in frame.columns:
        raise ValueError("Require a Polars frame with date")
    dtype = frame.schema["date"]
    if not isinstance(dtype, pl.Datetime) or frame["date"].null_count():
        raise ValueError("date must contain non-null UTC datetimes")
    expr = pl.col("date")
    if dtype.time_zone:
        expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    normalized = frame.with_columns(expr.cast(pl.Datetime("us")))
    dates = normalized["date"].cast(pl.Int64).to_numpy()
    if ((not len(frame) and not allow_empty) or (dates % DAY_US != 0).any()
            or (np.diff(dates) != DAY_US).any() or (frame["date"].dt.nanosecond().to_numpy() != 0).any()):
        raise ValueError("Require nonempty, ordered, dense UTC midnight daily dates")
    return normalized


def make_causal_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Daily close features; warmup is null, never a fabricated zero return.

    Return volatility uses 20 returns including today, ddof=1. Volume z-score
    uses log1p(volume) against the PREVIOUS 20 observations, ddof=0.
    """
    frame = _dated(frame)
    columns = ("open", "high", "low", "close", "volume")
    if not set(columns).issubset(frame.columns) or any(
            not frame.schema[c].is_numeric() or frame.schema[c] == pl.Boolean for c in columns):
        raise ValueError("Require numeric OHLCV columns")
    values = frame.select(columns).to_numpy().astype(np.float64)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any()
            or (values[:, 1] < values[:, [0, 2, 3]].max(axis=1)).any()
            or (values[:, 2] > values[:, [0, 1, 3]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV values or high/low range")
    log_close, log_volume = pl.col("close").cast(pl.Float64).log(), pl.col("volume").cast(pl.Float64).log1p()
    past = log_volume.shift(1)
    mean, scale = past.rolling_mean(20), past.rolling_std(20, ddof=0)
    volume_z = pl.when(scale == 0).then(0.).otherwise((log_volume - mean) / scale)
    return frame.select("date", log_close.diff().alias("log_return"),
                        log_close.diff().rolling_std(20, ddof=1).alias("realized_vol"),
                        ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("range_pct"),
                        (log_close - log_close.shift(20)).alias("momentum20"), volume_z.alias("volume_z"))


def _matrix(features, allow_empty=False):
    features = _dated(features, allow_empty)
    if set(features.columns) != {"date", *FEATURE_COLUMNS} or any(
            not (features.schema[c].is_integer() or features.schema[c].is_float()) for c in FEATURE_COLUMNS):
        raise ValueError("Require date and exactly five numeric feature columns")
    values = features.select(FEATURE_COLUMNS).to_numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Feature values must be finite; remove warmup before fitting/filtering")
    return features, values


def _check_hmm(hmm):
    try:
        n = hmm.n_components
        means, covariance = np.asarray(hmm.means_, float), np.asarray(hmm.covars_, float)
        start, transition = np.asarray(hmm.startprob_, float), np.asarray(hmm.transmat_, float)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Incomplete Gaussian HMM parameters") from error
    width = len(FEATURE_COLUMNS)
    if (not isinstance(n, (int, np.integer)) or n < 1 or getattr(hmm, "covariance_type", None) != "diag"
            or means.shape != (n, width) or covariance.shape != (n, width, width)
            or not np.isfinite(means).all() or not np.isfinite(covariance).all()):
        raise ValueError("Invalid HMM means, dimensions, or covariance")
    variance = np.diagonal(covariance, axis1=1, axis2=2)
    if (variance <= 0).any():
        raise ValueError("HMM diagonal variances must be positive")
    if (start.shape != (n,) or transition.shape != (n, n) or not np.isfinite(start).all()
            or not np.isfinite(transition).all() or (start < 0).any() or (transition < 0).any()
            or (start > 1).any() or (transition > 1).any() or not np.isclose(start.sum(), 1, atol=1e-8, rtol=0)
            or not np.allclose(transition.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError("Invalid stochastic start/transition probabilities")
    return means, variance, start, transition


def _forward(hmm, values, order, initial, transition_first):
    means, variance, _, transition = _check_hmm(hmm)
    means, variance, transition = means[order], variance[order], transition[np.ix_(order, order)]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        residual = (values[:, None, :] - means[None, :, :]) / np.sqrt(variance)[None, :, :]
        emissions = -.5 * (len(FEATURE_COLUMNS) * np.log(2 * np.pi) + np.log(variance).sum(axis=1)[None, :]
                           + (residual ** 2).sum(axis=2))
        log_transition, posterior = np.log(transition), np.log(initial)
    if not np.isfinite(emissions).all():
        raise ValueError("Nonfinite Gaussian emission likelihood")
    output = np.empty((len(values), len(order)))
    for i in range(len(values)):
        if i or transition_first:
            posterior = np.logaddexp.reduce(posterior[:, None] + log_transition, axis=0)
        posterior = posterior + emissions[i]
        normalizer = np.logaddexp.reduce(posterior)
        if not np.isfinite(normalizer):
            raise ValueError("Impossible or nonfinite forward-filter observation")
        posterior = posterior - normalizer
        output[i] = np.exp(posterior)
    return output


def _check_scaler(scaler):
    arrays = [np.asarray(getattr(scaler, name, []), float) for name in ("mean_", "scale_", "var_")]
    if (not isinstance(scaler, StandardScaler) or getattr(scaler, "n_features_in_", None) != len(FEATURE_COLUMNS)
            or any(a.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(a).all() for a in arrays)
            or (arrays[1] <= 0).any() or (arrays[2] < 0).any()):
        raise ValueError("Invalid fitted feature scaler")


def fit_filter(features: pl.DataFrame, n_states: int = 3, seeds=(11, 29, 47),
               n_iter: int = 200, tol: float = 1e-3) -> FilterModel:
    """Fit only these rows; choose maximum valid train likelihood across seeds.

    Valid iteration-limited/nonconverged models remain eligible, with an explicit
    warning if selected. Numerical/structural failures are rejected per seed.
    """
    features, values = _matrix(features)
    try:
        seeds = tuple(seeds)
    except TypeError as error:
        raise ValueError("seeds must be a nonempty integer sequence") from error
    if (not isinstance(n_states, (int, np.integer)) or isinstance(n_states, bool) or n_states < 1
            or not isinstance(n_iter, (int, np.integer)) or isinstance(n_iter, bool) or n_iter < 1
            or not isinstance(tol, (int, float, np.floating)) or not np.isfinite(tol) or tol <= 0
            or not seeds or any(not isinstance(s, (int, np.integer)) or isinstance(s, bool)
                                or not 0 <= s <= 2**32 - 1 for s in seeds)):
        raise ValueError("Invalid HMM states, seeds, iteration cap, or tolerance")
    if len(values) < max(2, n_states) or len(np.unique(values, axis=0)) < n_states:
        raise ValueError("Insufficient distinct training observations")
    scaler = StandardScaler().fit(values)
    _check_scaler(scaler)
    scaled, records, best = scaler.transform(values), [], None
    for seed in seeds:
        record = dict(seed=int(seed), status="rejected", likelihood=None, converged=False, iterations=0,
                      iteration_cap=int(n_iter), cap_reached=False, final_gain=None,
                      reported_converged=False, message="")
        try:
            hmm = GaussianHMM(n_components=int(n_states), covariance_type="diag", implementation="log",
                              random_state=int(seed), n_iter=int(n_iter), tol=tol).fit(scaled)
            _check_hmm(hmm)
            likelihood = float(hmm.score(scaled))
            if not np.isfinite(likelihood):
                raise ValueError("Nonfinite training likelihood")
            history = np.asarray(hmm.monitor_.history, float)
            gain = float(history[-1] - history[-2]) if len(history) >= 2 else np.nan
            gain = gain if np.isfinite(gain) else None
            converged = gain is not None and 0 <= gain < tol
            iterations = int(hmm.monitor_.iter)
            raw_means = scaler.inverse_transform(hmm.means_)
            order = np.argsort(raw_means[:, 1], kind="stable")
            probabilities = _forward(hmm, scaled, order, hmm.startprob_[order], False)
            record.update(status="valid" if converged else "valid_unconverged", likelihood=likelihood,
                          converged=converged, iterations=iterations, cap_reached=iterations >= n_iter,
                          final_gain=gain, reported_converged=bool(hmm.monitor_.converged))
            if best is None or likelihood > best[0]:
                best = (likelihood, hmm, order, raw_means[order], probabilities, record)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            record["message"] = str(error)
        records.append(record)
    if best is None:
        raise RuntimeError("All HMM seeds invalid: " + "; ".join(f"{r['seed']}: {r['message']}" for r in records))
    likelihood, hmm, order, raw_means, probabilities, selected = best
    diagnostics = pl.DataFrame(records).with_columns(pl.col("likelihood", "final_gain").cast(pl.Float64))
    if not selected["converged"]:
        warnings.warn(f"Selected HMM seed {selected['seed']} did not converge: iterations={selected['iterations']}, "
                      f"cap={n_iter}, final_gain={selected['final_gain']}", RuntimeWarning, stacklevel=2)
    return FilterModel(scaler, hmm, order, raw_means, features["date"].clone(), probabilities,
                       probabilities[-1].copy(), diagnostics, selected["seed"], likelihood, selected["converged"],
                       selected["iterations"], int(n_iter), selected["cap_reached"], selected["final_gain"])


def filter_probabilities(model: FilterModel, features: pl.DataFrame, continuation: bool = True) -> np.ndarray:
    """Immutable forward filtering in risk order; one transition before test row 1.

    Calendar adjacency is the caller's responsibility. Repeated continuation
    calls always start at the fixed training endpoint, never at a mutable cursor.
    """
    _, values = _matrix(features, allow_empty=True)
    if not isinstance(model, FilterModel) or not isinstance(continuation, bool):
        raise ValueError("Require a FilterModel and Boolean continuation")
    _check_scaler(model.scaler)
    means, _, start, _ = _check_hmm(model.hmm)
    order, posterior = np.asarray(model.state_order), np.asarray(model.last_posterior)
    n = len(means)
    if (order.shape != (n,) or order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n))
            or not np.array_equal(order, np.argsort(model.scaler.inverse_transform(means)[:, 1], kind="stable"))):
        raise ValueError("Invalid volatility state order")
    if (posterior.shape != (n,) or not np.isfinite(posterior).all() or (posterior < 0).any()
            or (posterior > 1).any() or not np.isclose(posterior.sum(), 1, atol=1e-8, rtol=0)):
        raise ValueError("Invalid training-end posterior")
    if not len(values):
        return np.empty((0, n))
    initial = posterior.copy() if continuation else start[order].copy()
    return _forward(model.hmm, model.scaler.transform(values), order, initial, continuation)
