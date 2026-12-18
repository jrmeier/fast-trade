"""Daily opportunity selection with funded spot trades and explicit weekly accounting."""

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import polars as pl


@dataclass(frozen=True)
class DailyPanel:
    assets: tuple[str, ...]
    dates: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray


def _calendar_day(value):
    if isinstance(value, str):
        return np.datetime64(date.fromisoformat(value))
    if isinstance(value, datetime):
        if value.tzinfo is not None or value.time() != datetime.min.time():
            raise ValueError('Require a timezone-free midnight daily label')
        return np.datetime64(value.date())
    if isinstance(value, date):
        return np.datetime64(value)
    raise ValueError('Require ISO YYYY-MM-DD or a daily date label')


def build_panel(frames: dict[str, pl.DataFrame]) -> DailyPanel:
    """Require authentic, dense calendars; align their intersection without filling."""
    if not frames:
        raise ValueError('At least one asset is required')
    assets = tuple(sorted(frames))
    dates = {}
    for asset in assets:
        frame = frames[asset]
        d = frame['date'].to_numpy().astype('datetime64[D]')
        exact_dates = frame['date'].to_numpy().astype('datetime64[us]')
        v = frame.select('open', 'high', 'low', 'close', 'volume').to_numpy()
        if (not len(d) or np.isnat(d).any() or not np.all(np.diff(d) == np.timedelta64(1, 'D'))
                or not np.array_equal(exact_dates, d.astype('datetime64[us]'))
                or not np.isfinite(v).all() or (v <= 0).any()
                or (v[:, 1] < np.maximum(v[:, 0], v[:, 3])).any()
                or (v[:, 2] > np.minimum(v[:, 0], v[:, 3])).any()):
            raise ValueError(f'Invalid real daily OHLCV or calendar: {asset}')
        dates[asset] = d
    first, last = max(d[0] for d in dates.values()), min(d[-1] for d in dates.values())
    if first > last:
        raise ValueError('Asset calendars do not overlap')
    calendar = np.arange(first, last + np.timedelta64(1, 'D'))
    arrays = {}
    for column in ('open', 'high', 'low', 'close'):
        arrays[column] = np.column_stack([
            frames[a][column].to_numpy()[(dates[a] >= first) & (dates[a] <= last)] for a in assets])
    return DailyPanel(assets, calendar, arrays['open'], arrays['high'], arrays['low'], arrays['close'])


def prediction_scores(panel: DailyPanel, predictions: pl.DataFrame) -> np.ndarray:
    """Align forecasts by decision date and asset; missing forecasts mean abstention."""
    required = {'date', 'asset', 'predicted_net_return'}
    if not required <= set(predictions.columns):
        raise ValueError('Predictions require date, asset and predicted_net_return')
    dates = np.asarray([_calendar_day(v) for v in predictions['date'].to_list()], dtype='datetime64[D]')
    assets = predictions['asset'].to_list()
    if len(set(zip(dates.astype(str), assets))) != len(predictions):
        raise ValueError('Duplicate forecast decision date and asset')
    unknown = set(assets) - set(panel.assets)
    if unknown:
        raise ValueError(f'Unknown forecast assets: {sorted(unknown)}')
    values = predictions['predicted_net_return'].to_numpy()
    scores = np.full(panel.opens.shape, np.nan)
    for a, asset in enumerate(panel.assets):
        rows = np.array([name == asset for name in assets])
        rows &= (dates >= panel.dates[0]) & (dates <= panel.dates[-1])
        positions = (dates[rows] - panel.dates[0]).astype(int)
        scores[positions, a] = values[rows]
    return scores


def summarize(daily, trades, marks, adverse_marks, capital, weekly_target, initial_cash=None):
    """Full Monday-Sunday weeks include cash; endpoints and partial weeks remain visible."""
    initial_cash = capital if initial_cash is None else initial_cash
    dates = np.array([r['date'] for r in daily], dtype='datetime64[D]')
    equity = np.array([initial_cash, *[r['equity_usd'] for r in daily]])
    week_ids = (dates.astype(np.int64) + 3) // 7
    weeks = []
    for week in np.unique(week_ids):
        rows = np.flatnonzero(week_ids == week)
        if len(rows) == 7:
            pnl = equity[rows[-1] + 1] - equity[rows[0]]
            weeks.append(dict(week_start=str(np.datetime64(int(week * 7 - 3), 'D')),
                              net_pnl_usd=float(pnl), return_on_allocation=float(pnl / capital),
                              meets_target=bool(pnl >= capital * weekly_target)))
    weekly = np.array([w['return_on_allocation'] for w in weeks])

    def drawdown(points):
        points = np.asarray(points)
        peaks = np.maximum.accumulate(points)
        return float(np.max(1 - points / peaks)), float(np.max(peaks - points))

    dd, dd_usd = drawdown(marks)
    adverse_dd, adverse_dd_usd = drawdown(adverse_marks)
    pnl_by_year = {}
    for i, row in enumerate(daily):
        year = row['date'][:4]
        pnl_by_year[year] = pnl_by_year.get(year, 0.) + equity[i + 1] - equity[i]
    report = dict(
        capital_usd=capital, starting_cash_usd=initial_cash, trade_cap_usd=capital,
        target_weekly_pnl_usd=capital * weekly_target,
        total_net_pnl_usd=float(equity[-1] - initial_cash), completed_trades=len(trades),
        full_calendar_weeks=len(weeks),
        mean_weekly_return=float(weekly.mean()) if len(weekly) else 0.,
        median_weekly_return=float(np.median(weekly)) if len(weekly) else 0.,
        target_week_fraction=float(np.mean(weekly >= weekly_target)) if len(weekly) else 0.,
        losing_week_fraction=float(np.mean(weekly < 0)) if len(weekly) else 0.,
        max_marked_drawdown=dd, max_marked_drawdown_usd=dd_usd,
        drawdown_on_trade_cap=dd_usd / capital,
        intraday_drawdown_on_trade_cap_upper_bound=adverse_dd_usd / capital,
        bankroll_note=(
            'Account drawdown divides by peak account equity; a larger cash reserve can reduce this fraction '
            'without improving deployed trade risk. Trade-cap drawdowns divide dollar drawdown by the fixed '
            'ticket cap and can exceed 100%; qualification uses account drawdown. No deposits or replenishment.'),
        intraday_drawdown_upper_bound=adverse_dd, intraday_drawdown_upper_bound_usd=adverse_dd_usd,
        drawdown_note='Net liquidation marks at open and close; intraday bound assumes high then low.',
        equity_convention='Cash plus position market value less hypothetical exit fee and slippage',
        gross_fees_usd=float(sum(t['fees_usd'] for t in trades)),
        win_fraction=float(np.mean([t['net_pnl_usd'] > 0 for t in trades])) if trades else None,
        mean_trade_return=float(np.mean([t['net_return'] for t in trades])) if trades else None,
        exposure_fraction=float(np.mean([r['asset'] is not None for r in daily])),
        mean_deployed_usd=float(np.mean([r['position_cost_usd'] for r in daily])),
        maximum_close_position_mark_usd=float(max(r['position_market_value_usd'] for r in daily)),
        blocked_by_budget_days=sum(r['flat_reason'] == 'insufficient_budget' for r in daily),
        first_underfunded_date=next((r['date'] for r in daily if r['flat_reason'] == 'insufficient_budget'), None),
        no_signal_days=sum(r['flat_reason'] in ('no_forecast', 'below_threshold') for r in daily),
        net_pnl_by_year={k: float(v) for k, v in pnl_by_year.items()},
        full_week_net_pnl_usd=float(sum(w['net_pnl_usd'] for w in weeks)),
        partial_week_net_pnl_usd=float(equity[-1] - initial_cash - sum(w['net_pnl_usd'] for w in weeks)),
    )
    return report, weeks


def simulate_opportunities(panel: DailyPanel, scores: np.ndarray, horizon: int, threshold: float,
                           start: str, stop: str, capital=1500., minimum_trade=1000., fee=.009,
                           slippage=.0002, weekly_target=.02, close_stop=None, close_take=None,
                           cooldown_days=0, exit_signals=None, initial_cash=None):
    """Buy the best eligible prior-close score; all exits execute at later opens.

    Stop/take levels are net marked returns checked at a daily close, NOT guaranteed
    intraday stop fills. The next open can gap through a level. A fixed maximum
    holding period bounds every trade. Exit proceeds can fund a new same-open trade.
    Capital is the fixed trade cap and weekly-return denominator; initial_cash
    is the funded account balance (defaults to capital), with no replenishment.
    """
    initial_cash = capital if initial_cash is None else initial_cash
    scores = np.asarray(scores, dtype=float)
    if exit_signals is not None:
        exit_signals = np.asarray(exit_signals)
        if exit_signals.shape != scores.shape or exit_signals.dtype != np.dtype(bool):
            raise ValueError('Close exit signals must be a boolean matrix matching scores')
    first, last = _calendar_day(start), _calendar_day(stop)
    indexes = np.flatnonzero((panel.dates >= first) & (panel.dates < last))
    parameters = [capital, minimum_trade, fee, slippage, weekly_target, threshold, initial_cash]
    if (scores.shape != panel.opens.shape or not len(indexes) or int(horizon) != horizon or horizon < 1
            or first < panel.dates[0] or last > panel.dates[-1] + np.timedelta64(1, 'D')
            or not np.isfinite(parameters).all() or initial_cash <= 0 or not 0 < minimum_trade <= capital
            or not 0 <= fee < 1 or not 0 <= slippage < 1 or cooldown_days < 0
            or int(cooldown_days) != cooldown_days
            or (close_stop is not None and not 0 < close_stop < 1)
            or (close_take is not None and not 0 < close_take)):
        raise ValueError('Invalid scores, window, horizon, budget, exit rules or costs')
    cash, quantity, held, entry, earliest_entry = initial_cash, 0., None, None, indexes[0]
    liquidation_factor = (1 - slippage) * (1 - fee)
    planned_exit, exit_reason = -1, None
    daily, trades, marks, adverse_marks = [], [], [initial_cash], [initial_cash]
    for i in indexes:
        before = cash + (quantity * panel.opens[i, held] * liquidation_factor if held is not None else 0.)
        marks.append(before)
        adverse_marks.append(before)
        if held is not None and i == planned_exit:
            sell_price = panel.opens[i, held] * (1 - slippage)
            exit_fee = quantity * sell_price * fee
            proceeds = quantity * sell_price - exit_fee
            cash += proceeds
            pnl = proceeds - entry['budget']
            trades.append(dict(
                asset=panel.assets[held], decision_date=str(panel.dates[entry['index'] - 1]),
                entry_date=str(panel.dates[entry['index']]), exit_date=str(panel.dates[i]),
                holding_days=int(i - entry['index']), budget_usd=entry['budget'],
                quantity=quantity, entry_fill_price=entry['price'], exit_fill_price=float(sell_price),
                net_pnl_usd=float(pnl), net_return=float(pnl / entry['budget']),
                fees_usd=float(entry['fee'] + exit_fee), prediction=entry['score'], exit_reason=exit_reason))
            quantity, held, entry = 0., None, None
            earliest_entry = i + cooldown_days
        if held is None and i > 0 and i >= earliest_entry and i + horizon <= indexes[-1] and cash >= minimum_trade:
            candidates = np.where(np.isfinite(scores[i - 1]), scores[i - 1], -np.inf)
            best = int(np.argmax(candidates))  # deterministic asset-name order breaks ties
            if candidates[best] >= threshold:
                budget = min(capital, cash)
                buy_price = panel.opens[i, best] * (1 + slippage)
                quantity = budget / (buy_price * (1 + fee))
                cash -= budget
                held = best
                entry = dict(index=int(i), budget=float(budget), score=float(candidates[best]),
                             price=float(buy_price), fee=float(quantity * buy_price * fee))
                planned_exit, exit_reason = i + horizon, 'maximum_holding_period'
        after = cash + (quantity * panel.opens[i, held] * liquidation_factor if held is not None else 0.)
        position_mark = quantity * panel.closes[i, held] if held is not None else 0.
        equity = cash + position_mark * liquidation_factor
        marks.extend([after, equity])
        adverse_marks.append(after)
        if held is not None:
            adverse_marks.extend([cash + quantity * panel.highs[i, held] * liquidation_factor,
                                  cash + quantity * panel.lows[i, held] * liquidation_factor])
            liquidated_return = quantity * panel.closes[i, held] * (1 - slippage) * (1 - fee) / entry['budget'] - 1
            if exit_signals is not None and exit_signals[i, held]:
                planned_exit, exit_reason = i + 1, 'close_signal_next_open'
            elif close_stop is not None and liquidated_return <= -close_stop:
                planned_exit, exit_reason = i + 1, 'close_stop_next_open'
            elif close_take is not None and liquidated_return >= close_take:
                planned_exit, exit_reason = i + 1, 'close_take_next_open'
        adverse_marks.append(equity)
        if not np.isfinite(equity) or cash < -1e-8 or equity <= 0:
            raise AssertionError('Spot accounting became nonfinite or insolvent')
        flat_reason = None
        if held is None:
            if cash < minimum_trade:
                flat_reason = 'insufficient_budget'
            elif i < earliest_entry:
                flat_reason = 'cooldown'
            elif i + horizon > indexes[-1]:
                flat_reason = 'terminal_horizon'
            elif i == 0 or not np.isfinite(scores[i - 1]).any():
                flat_reason = 'no_forecast'
            else:
                flat_reason = 'below_threshold'
        daily.append(dict(date=str(panel.dates[i]), equity_usd=float(equity), cash_usd=float(cash),
                          asset=panel.assets[held] if held is not None else None,
                          position_cost_usd=entry['budget'] if entry else 0., flat_reason=flat_reason,
                          position_market_value_usd=float(position_mark),
                          gross_equity_usd=float(cash + position_mark)))
    if held is not None:
        raise AssertionError('Simulation must end flat')
    report, weeks = summarize(daily, trades, marks, adverse_marks, capital, weekly_target, initial_cash)
    return report, weeks, trades, daily


def qualification(report, weekly_target=.02, max_drawdown=.2, minimum_trades=30,
                  minimum_weeks=52, minimum_exposure=0.):
    """Report unmet requirements independently; never disguise low activity as success."""
    failures = []
    if report['completed_trades'] < minimum_trades:
        failures.append('insufficient_trades')
    if report['full_calendar_weeks'] < minimum_weeks:
        failures.append('insufficient_calendar_weeks')
    if report['exposure_fraction'] < minimum_exposure:
        failures.append('insufficient_exposure')
    if report['intraday_drawdown_upper_bound'] > max_drawdown:
        failures.append('drawdown_limit')
    if report['mean_weekly_return'] < weekly_target:
        failures.append('weekly_mean_below_target')
    if any(v <= 0 for v in report['net_pnl_by_year'].values()):
        failures.append('nonpositive_calendar_year')
    return dict(meets_observed_requirements=not failures, failures=failures,
                interpretation='Observed diagnostic requirements only, not proof of future returns')


def block_mean_interval(returns, block_weeks=4, draws=2000, seed=20261028):
    """Descriptive moving-block interval; not adjusted for searching many strategies."""
    values = np.asarray(returns, dtype=float)
    if len(values) < block_weeks or not np.isfinite(values).all():
        return None
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values) - block_weeks + 1,
                          size=(draws, int(np.ceil(len(values) / block_weeks))))
    sampled = values[starts[:, :, None] + np.arange(block_weeks)].reshape(draws, -1)[:, :len(values)]
    return np.quantile(sampled.mean(axis=1), [.025, .975]).tolist()
