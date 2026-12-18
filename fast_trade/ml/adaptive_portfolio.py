"""Causal allocation of a fixed expert bank in one physical spot account.

Features, all available at their row's CLOSE, are in this order:
  trend = clip(momentum60 / (max(vol60, 1e-12) * sqrt(60)), -1, 1)
  relative_vol = clip(vol20 / max(vol60, 1e-12) - 1, -1, 1)
  market_drawdown = 1 - close / rolling_max(close, 120), in [0, 1]
  momentum = clip(momentum20 / (max(vol20, 1e-12) * sqrt(20)), -1, 1).
Here momentumN is the N-day log price change; volN is trailing sample standard
deviation of N daily log returns. Relative vol is zero when both vols are zero.
annual_vol is vol20 * sqrt(365), explicitly separate from bounded features.

For each eligible asset, family weights are max(0, intercept + trend_coef *
trend + vol_coef * relative_vol). Participation p is their weighted mean of
the eight selected binary experts (zero if no family weight). Base tilts are
b = max(annual_vol, .01)**(-power) * exp(momentum_tilt * momentum), normalized
across finite, unmasked assets passing the market drawdown gate. Preliminary
weights u = gross * b * p; s = min(1, vol_reference / sum(u * annual_vol))
(s=1 if the denominator is zero); final weights = min(asset_cap, s * u).
Residual is cash: never redistribute participation losses or capped excess.

Open d uses the close d-1-delay and the policy known at THAT close. L1 bands
include cash; spacing counts days since the last executed rebalance. Gates
restrict targets, not emergency liquidation outside these rebalance controls.
Explicit cash policies (-1 or gross=0) liquidate regardless of band/spacing.
Rebalancing solves for exact weights AFTER costs, sells before buys, and never
borrows. Refits do not reset holdings. Only the last close liquidates the path.
Turnover is raw-price traded notional in initial-capital units, including exit;
cost is actual quote fees plus adverse slippage, also in initial-capital units.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit

from fast_trade.ml.regime_experts import build_experts


GENE_SIZES = np.array([6] * 8 + [9] * 24 + [5, 5, 3, 4, 4, 5, 5, 5], dtype=np.int64)
GENE_SIZES.setflags(write=False)
GROSS = (0., .25, .5, .75, 1.)
VOL_REFERENCE = (.10, .20, .40, .80, 2.)
VOL_POWER = (0., .5, 1.)
MOMENTUM_TILT = (0., .5, 1., 2.)
ASSET_CAP = (.15, .20, .25, .35)
BAND = (0., .025, .05, .10, .20)
SPACING = (1, 3, 7, 14, 30)
MARKET_GATE = (.10, .20, .30, .50, 1.)
METRIC_NAMES = ("final_equity", "return_pct", "max_drawdown_pct", "utility", "turnover", "cost",
                "buy_transactions", "sell_transactions", "average_exposure", "fees", "slippage")
TRAINING_METRICS = ("final_equity", "max_drawdown_pct", "turnover", "transaction_count")


@dataclass(frozen=True)
class PortfolioPanel:
    """Validated, owned, read-only dense daily arrays; NaN features mean cash.

    dates[T] is datetime64[D]; opens/closes/annual_vol[T,A] and features[T,A,4]
    are float64; expert_targets[T,A,50] is uint8. Assets retain caller order.
    Construction validates/copies once, not once per candidate fitness call.
    """

    dates: np.ndarray
    opens: np.ndarray
    closes: np.ndarray
    expert_targets: np.ndarray
    features: np.ndarray
    assets: tuple
    annual_vol: np.ndarray

    def __post_init__(self):
        if (not isinstance(self.assets, tuple) or not self.assets
                or any(not isinstance(a, str) or not a for a in self.assets)
                or len(set(self.assets)) != len(self.assets)):
            raise ValueError("Require a nonempty tuple of unique asset names")
        dates = self.dates
        if (not isinstance(dates, np.ndarray) or dates.ndim != 1 or not len(dates)
                or dates.dtype != np.dtype("datetime64[D]") or np.isnat(dates).any()
                or (np.diff(dates).astype(np.int64) != 1).any()):
            raise ValueError("Require dense nonempty daily datetime64[D] dates")
        t, a = len(dates), len(self.assets)
        shapes = {"dates": ((t,), "datetime64[D]"), "opens": ((t, a), "float64"),
                  "closes": ((t, a), "float64"), "expert_targets": ((t, a, 50), "uint8"),
                  "features": ((t, a, 4), "float64"), "annual_vol": ((t, a), "float64")}
        for name, (shape, dtype) in shapes.items():
            value = getattr(self, name)
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid {name} shape or dtype")
            value = np.array(value, copy=True, order="C")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (not np.isfinite(self.opens).all() or not np.isfinite(self.closes).all()
                or (self.opens <= 0).any() or (self.closes <= 0).any()):
            raise ValueError("Require finite positive prices")
        if ((self.expert_targets > 1).any() or self.expert_targets[:, :, 0].any()
                or not self.expert_targets[:, :, 1].all()):
            raise ValueError("Require binary expert targets, cash=0 and buy_hold=1")
        if (np.isinf(self.features).any() or (np.abs(self.features) > 1).any()
                or (self.features[:, :, 2] < 0).any()
                or np.isinf(self.annual_vol).any() or (self.annual_vol < 0).any()):
            raise ValueError("Invalid bounded features or annual volatility; only NaN denotes missingness")


def build_panel(frames: dict[str, pl.DataFrame]) -> PortfolioPanel:
    """Compute full-history frozen experts/features, then intersect dense dates.

    No forward/backfill or global normalization. Dictionary insertion order
    defines asset order. The caller chooses any later campaign date truncation.
    """
    if (not isinstance(frames, dict) or not frames
            or any(not isinstance(a, str) or not a for a in frames)):
        raise ValueError("Require a nonempty asset-to-Polars-frame dictionary")
    banks = [build_experts(frame) for frame in frames.values()]
    first = max(bank.dates[0] for bank in banks)
    last = min(bank.dates[-1] for bank in banks)
    if first > last:
        raise ValueError("Assets have no overlapping daily dates")
    opens, closes, targets, features, vols = [], [], [], [], []
    for bank in banks:
        bounds = slice(np.searchsorted(bank.dates, first), np.searchsorted(bank.dates, last) + 1)
        c = bank.context
        v20, v60 = c["realized_vol_20"].to_numpy(), c["realized_vol_60"].to_numpy()
        trend = np.clip(c["momentum_60"].to_numpy() / (np.maximum(v60, 1e-12) * np.sqrt(60)), -1, 1)
        relative = np.clip(v20 / np.maximum(v60, 1e-12) - 1, -1, 1)
        relative = np.where((v20 == 0) & (v60 == 0), 0., relative)
        momentum = np.clip(c["momentum_20"].to_numpy() / (np.maximum(v20, 1e-12) * np.sqrt(20)), -1, 1)
        features.append(np.column_stack((trend, relative, -c["drawdown_120"].to_numpy(), momentum))[bounds])
        vols.append((v20 * np.sqrt(365))[bounds])
        opens.append(bank.frame["open"].to_numpy()[bounds])
        closes.append(bank.frame["close"].to_numpy()[bounds])
        targets.append(bank.targets[:, bounds].T)
    dates = np.arange(first.astype("datetime64[D]"), last.astype("datetime64[D]") + np.timedelta64(1, "D"))
    return PortfolioPanel(dates, np.column_stack(opens), np.column_stack(closes), np.stack(targets, axis=1),
                          np.stack(features, axis=1), tuple(frames), np.column_stack(vols))


def canonical_genes(genes) -> np.ndarray:
    """Return an owned int64 [n,40] matrix; only gross-zero collapses to cash.

    A single vector is accepted and returned as one row. Cash policies bypass
    rebalance restrictions, making this canonicalization valid across refits.
    """
    values = np.asarray(genes)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if (values.ndim != 2 or values.shape[1] != 40 or values.dtype.kind not in "iu"
            or (values < 0).any() or (values >= GENE_SIZES).any()):
        raise ValueError("Require integer genes within the 40 declared ranges")
    result = np.array(values, dtype=np.int64, copy=True, order="C")
    result[result[:, 32] == 0] = 0
    return result


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def sample_genes(rng, n) -> np.ndarray:
    """Sample reproducibly from the supplied NumPy Generator; no global RNG."""
    if not isinstance(rng, np.random.Generator) or not _integer(n) or n < 0:
        raise ValueError("Require a NumPy Generator and nonnegative integer count")
    return canonical_genes(rng.integers(0, GENE_SIZES, size=(n, 40), dtype=np.int64))


def _costs(fee, slip):
    if any(not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, (bool, np.bool_))
           or not np.isfinite(v) or not 0 <= v < 1 for v in (fee, slip)):
        raise ValueError("Fee and slippage must be finite fractions in [0,1)")
    return float(fee), float(slip)


def _bounds(panel, start, stop):
    if not isinstance(panel, PortfolioPanel):
        raise ValueError("Require a PortfolioPanel")
    if not _integer(start) or not _integer(stop) or not 0 <= start < stop <= len(panel.dates):
        raise ValueError("Require nonempty integer bounds within the panel")


def _mask(panel, mask):
    if mask is None:
        return np.ones(len(panel.assets), dtype=np.bool_)
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (len(panel.assets),):
        raise ValueError("asset_mask must be a boolean vector in panel asset order")
    return np.ascontiguousarray(mask)


@njit(cache=True)
def _weights(targets, features, annual_vol, genes, decision, mask, weights, base):
    total = 0.
    for a in range(len(mask)):
        weights[a], base[a] = 0., 0.
        valid = mask[a] and np.isfinite(annual_vol[decision, a])
        for f in range(4):
            valid = valid and np.isfinite(features[decision, a, f])
        if not valid or features[decision, a, 2] > MARKET_GATE[genes[39]]:
            continue
        base[a] = max(annual_vol[decision, a], .01) ** (-VOL_POWER[genes[34]]) * np.exp(
            MOMENTUM_TILT[genes[35]] * features[decision, a, 3])
        total += base[a]
        numerator, denominator = 0., 0.
        for family in range(8):
            weight = max(0., genes[8 + family] + (genes[16 + family] - 4) * features[decision, a, 0]
                         + (genes[24 + family] - 4) * features[decision, a, 1])
            numerator += weight * targets[decision, a, 2 + family * 6 + genes[family]]
            denominator += weight
        if denominator > 0:
            weights[a] = numerator / denominator
    weighted_vol = 0.
    if total > 0:
        for a in range(len(mask)):
            weights[a] *= GROSS[genes[32]] * base[a] / total
            if base[a] > 0:
                weighted_vol += weights[a] * annual_vol[decision, a]
        scale = min(1., VOL_REFERENCE[genes[33]] / weighted_vol) if weighted_vol > 0 else 1.
        for a in range(len(mask)):
            weights[a] = min(ASSET_CAP[genes[36]], weights[a] * scale)


@njit(cache=True)
def _mark(equity, peak, drawdown):
    if not np.isfinite(equity) or equity <= 0:
        raise ValueError("Nonpositive or nonfinite portfolio equity")
    peak = max(peak, equity)
    return peak, max(drawdown, 1 - equity / peak)


@njit(cache=True)
def _rebalance(cash, quantities, prices, weights, before, fee, slip):
    """Solve piecewise-linear post-cost NAV, then transact from shared cash."""
    buy_drag = (1 + slip) * (1 + fee) - 1
    sell_drag = 1 - (1 - slip) * (1 - fee)
    nav = before
    # Convex cost equation: Newton from the upper bound crosses each asset's
    # buy/sell breakpoint at most once. No approximate iterative weight scaling.
    for _ in range(len(weights) + 2):
        intercept, slope = before, 1.
        for a in range(len(weights)):
            value = quantities[a] * prices[a]
            if weights[a] * nav > value:
                intercept += buy_drag * value
                slope += buy_drag * weights[a]
            else:
                intercept -= sell_drag * value
                slope -= sell_drag * weights[a]
        new_nav = intercept / slope
        converged = abs(new_nav - nav) <= 1e-14 * before
        nav = new_nav
        if converged:
            break
    fees, slippage, turnover, buys, sells = 0., 0., 0., 0, 0
    # Process sales before purchases, independent of asset ordering.
    for side in range(2):
        for a in range(len(weights)):
            change = weights[a] * nav - quantities[a] * prices[a]
            if (side == 0 and change < -1e-14 * before) or (side == 1 and change > 1e-14 * before):
                raw = abs(change)
                if side == 0:
                    quote = raw * (1 - slip)
                    charge = quote * fee
                    cash += quote - charge
                    sells += 1
                else:
                    quote = raw * (1 + slip)
                    charge = quote * fee
                    cash -= quote + charge
                    buys += 1
                # Assign the solved target directly: a complete sale must
                # leave exactly zero units, not a rounding-sized ghost trade.
                quantities[a] = weights[a] * nav / prices[a]
                fees += charge
                slippage += raw * slip
                turnover += raw
    if not np.isfinite(cash) or cash < -1e-12 * before:
        raise ValueError("Unfunded or nonfinite portfolio rebalance")
    cash = max(0., cash)
    after = cash
    for a in range(len(weights)):
        if not np.isfinite(quantities[a]) or quantities[a] < -1e-12 * before / prices[a]:
            raise ValueError("Negative or nonfinite portfolio quantity")
        quantities[a] = max(0., quantities[a])
        after += quantities[a] * prices[a]
    if abs(after - nav) > 1e-10 * before or abs(before - after - fees - slippage) > 1e-10 * before:
        raise ValueError("Portfolio self-financing residual")
    return cash, fees, slippage, turnover, buys, sells


@njit(cache=True)
def _simulate(opens, closes, targets, features, annual_vol, genes, policies, constant_policy,
              start, stop, fee, slip, delay, mask, record):
    assets = opens.shape[1]
    quantities, weights, base = np.zeros(assets), np.zeros(assets), np.zeros(assets)
    points = np.empty((stop - start if record else 0, 4))
    holdings = np.empty((stop - start if record else 0, assets))
    allocations = np.empty((stop - start if record else 0, assets))
    daily = np.empty((stop - start if record else 0, 8))
    cash, peak, dd, exposure, fees, slippage, turnover = 1., 1., 0., 0., 0., 0., 0.
    buys, sells, last_rebalance = 0, 0, -1_000_000_000
    for d in range(start, stop):
        before = cash
        for a in range(assets):
            before += quantities[a] * opens[d, a]
        peak, dd = _mark(before, peak, dd)
        decision = d - 1 - delay
        policy = -1 if decision < 0 else (policies[decision] if len(policies) else constant_policy)
        band, spacing = 0., 1
        weights[:] = 0.
        if policy >= 0 and genes[policy, 32] != 0:
            _weights(targets, features, annual_vol, genes[policy], decision, mask, weights, base)
            band, spacing = BAND[genes[policy, 37]], SPACING[genes[policy, 38]]
        l1, total_weight = 0., 0.
        for a in range(assets):
            l1 += abs(quantities[a] * opens[d, a] / before - weights[a])
            total_weight += weights[a]
        l1 += abs(cash / before - (1 - total_weight))
        f, s, traded, bought, sold = 0., 0., 0., 0, 0
        if l1 > max(band, 1e-12) and d - last_rebalance >= spacing:
            cash, f, s, traded, bought, sold = _rebalance(
                cash, quantities, opens[d], weights, before, fee, slip)
            if bought + sold > 0:
                last_rebalance = d
        rebalanced = bought + sold > 0
        after, close_before, invested = cash, cash, 0.
        for a in range(assets):
            after += quantities[a] * opens[d, a]
            invested += quantities[a] * closes[d, a]
        close_before += invested
        peak, dd = _mark(after, peak, dd)
        peak, dd = _mark(close_before, peak, dd)
        day_exposure = invested / close_before
        exposure += day_exposure
        if d == stop - 1:
            for a in range(assets):
                if quantities[a] > 0:
                    raw = quantities[a] * closes[d, a]
                    quote = raw * (1 - slip)
                    charge = quote * fee
                    cash += quote - charge
                    f += charge
                    s += raw * slip
                    traded += raw
                    quantities[a] = 0.
                    sold += 1
        close_after = cash if d == stop - 1 else close_before
        peak, dd = _mark(close_after, peak, dd)
        fees, slippage, turnover = fees + f, slippage + s, turnover + traded
        buys, sells = buys + bought, sells + sold
        if record:
            offset = d - start
            points[offset] = (before, after, close_before, close_after)
            holdings[offset] = quantities
            allocations[offset] = weights
            daily[offset] = (cash, f, s, traded, day_exposure, float(decision), float(policy), 1. if rebalanced else 0.)
    metrics = np.array([cash, 100 * (cash - 1), 100 * dd, np.log(cash) - .5 * dd, turnover,
                        fees + slippage, float(buys), float(sells), exposure / (stop - start), fees, slippage])
    if not np.isfinite(metrics).all():
        raise ValueError("Nonfinite portfolio metrics")
    return metrics, points, holdings, allocations, daily


def simulate_path(panel, genes_by_policy, policy_for_decision, start, stop, fee, slip,
                  delay=0, asset_mask=None, return_path=False) -> dict:
    """Replay [start, stop); policy_for_decision indexes CLOSE-time knowledge.

    Initial cash is 1. A start>0 can use pre-start features/targets; start=0 is
    initially cash. For a policy to execute at open S with delay=0, its ID must
    be present at policy_for_decision[S-1]. A delayed fill uses that old ID,
    never the subsequently refitted policy. -1 requests cash. Optional path
    arrays are daily, and quantities/cash are after any terminal liquidation.
    """
    _bounds(panel, start, stop)
    fee, slip = _costs(fee, slip)
    genes = canonical_genes(genes_by_policy)
    policies = policy_for_decision
    if (not isinstance(policies, np.ndarray) or policies.shape != (len(panel.dates),)
            or policies.dtype.kind not in "iu" or (policies < -1).any() or (policies >= len(genes)).any()):
        raise ValueError("Require one valid integer policy index or -1 per decision date")
    if not _integer(delay) or delay < 0 or not isinstance(return_path, (bool, np.bool_)):
        raise ValueError("Require nonnegative integer delay and boolean return_path")
    metrics, points, holdings, weights, daily = _simulate(
        panel.opens, panel.closes, panel.expert_targets, panel.features, panel.annual_vol, genes,
        np.ascontiguousarray(policies, dtype=np.int64), -1, int(start), int(stop), fee, slip, int(delay),
        _mask(panel, asset_mask), bool(return_path))
    result = dict(zip(METRIC_NAMES, metrics.tolist()))
    result["buy_transactions"], result["sell_transactions"] = int(metrics[6]), int(metrics[7])
    result["transaction_count"] = int(metrics[6] + metrics[7])
    if return_path:
        result["path"] = {"dates": panel.dates[start:stop].copy(), "equity_points": points,
                          "nav": points[:, 3].copy(), "quantities": holdings, "target_weights": weights,
                          "cash": daily[:, 0], "fees": daily[:, 1], "slippage": daily[:, 2],
                          "turnover": daily[:, 3], "exposure": daily[:, 4],
                          "decision_index": daily[:, 5].astype(np.int64),
                          "policy_index": daily[:, 6].astype(np.int64), "rebalanced": daily[:, 7].astype(bool)}
    return result


@njit(cache=True)
def _training(opens, closes, targets, features, annual_vol, genes, folds, fee, slip):
    result = np.empty((len(genes), len(folds), 4))
    empty, mask = np.empty(0, dtype=np.int64), np.ones(opens.shape[1], dtype=np.bool_)
    for candidate in range(len(genes)):
        for fold in range(len(folds)):
            metrics, _, _, _, _ = _simulate(opens, closes, targets, features, annual_vol, genes, empty,
                                            candidate, folds[fold, 0], folds[fold, 1], fee, slip, 0, mask, False)
            result[candidate, fold] = (metrics[0], metrics[2], metrics[4], metrics[6] + metrics[7])
    return result


def evaluate_training(panel, genes, folds, fee, slip) -> np.ndarray:
    """Compiled [candidate,fold,4]: equity, DD percent, raw turnover, fills.

    Each fold starts cash and liquidates once at its final close. Constant
    policy uses previous-close context, including history before fold start.
    No minimum trade filter, scoring/selection, candidate history or parallelism.
    """
    if not isinstance(panel, PortfolioPanel):
        raise ValueError("Require a PortfolioPanel")
    genes = canonical_genes(genes)
    fee, slip = _costs(fee, slip)
    bounds = np.asarray(folds)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds) or bounds.dtype.kind not in "iu":
        raise ValueError("Require nonempty integer fold pairs")
    for start, stop in bounds:
        _bounds(panel, start, stop)
    return _training(panel.opens, panel.closes, panel.expert_targets, panel.features, panel.annual_vol,
                     genes, np.ascontiguousarray(bounds, dtype=np.int64), fee, slip)
