"""Bounded funded distinct-asset allocation of already available daily forecasts."""

import numpy as np

from .weekly_portfolio import _calendar_day, simulate_opportunities, summarize


def simulate_multi_ticket(panel, scores, horizon, threshold, start, stop, capital=1500.,
                          minimum_trade=1000., fee=.009, slippage=.0002, weekly_target=.02,
                          close_stop=None, close_take=None, cooldown_days=0, exit_signals=None,
                          initial_cash=None, max_positions=3):
    """Use prior-close scores at next opens, with per-asset cooldown and no leverage.

    initial_cash defaults to capital, exactly as simulate_opportunities; pass 5000
    for the funded account experiment. max_positions=1 explicitly delegates to
    the original simulator, preserving its GLOBAL cooldown and exact accounting.
    weekly_target retains the ticket denominator (default 1500 * .02 = $30).
    """
    initial_cash = capital if initial_cash is None else initial_cash
    numeric = [capital, minimum_trade, fee, slippage, weekly_target, threshold,
               initial_cash, horizon, cooldown_days, max_positions]
    numeric += [v for v in (close_stop, close_take) if v is not None]
    if (not np.isfinite(numeric).all() or isinstance(max_positions, bool)
            or max_positions not in (1, 2, 3) or int(horizon) != horizon or horizon < 1
            or int(cooldown_days) != cooldown_days or cooldown_days < 0
            or initial_cash <= 0 or not 0 < minimum_trade <= capital
            or not 0 <= fee < 1 or not 0 <= slippage < 1
            or (close_stop is not None and not 0 < close_stop < 1)
            or (close_take is not None and close_take <= 0)):
        raise ValueError('Invalid finite budget, costs, exit rules or max_positions (1-3)')
    scores = np.asarray(scores, dtype=float)
    first, last = _calendar_day(start), _calendar_day(stop)
    indexes = np.flatnonzero((panel.dates >= first) & (panel.dates < last))
    if (scores.shape != panel.opens.shape or not len(indexes) or first < panel.dates[0]
            or last > panel.dates[-1] + np.timedelta64(1, 'D')
            or len(set(panel.assets)) != len(panel.assets)):
        raise ValueError('Invalid scores, window or duplicate assets')
    if exit_signals is not None:
        exit_signals = np.asarray(exit_signals)
        if exit_signals.shape != scores.shape or exit_signals.dtype != np.dtype(bool):
            raise ValueError('Close exit signals must be a boolean matrix matching scores')
    if max_positions == 1:
        report, weeks, trades, daily = simulate_opportunities(
            panel, scores, horizon, threshold, start, stop, capital, minimum_trade, fee,
            slippage, weekly_target, close_stop, close_take, cooldown_days, exit_signals, initial_cash)
        for row in daily:
            row['positions'] = [dict(asset=t['asset'], cost_usd=t['budget_usd'], quantity=t['quantity'],
                                     entry_date=t['entry_date'], gross_mark_usd=row['position_market_value_usd'])
                                for t in trades if t['entry_date'] <= row['date'] < t['exit_date']]
    else:
        cash, held, earliest = initial_cash, {}, {}
        daily, trades, marks, adverse = [], [], [initial_cash], [initial_cash]
        factor = (1 - slippage) * (1 - fee)

        def mark(prices):
            return sum(p['quantity'] * prices[a] for a, p in held.items())

        for i in indexes:
            before = cash + mark(panel.opens[i]) * factor
            marks.append(before)
            adverse.append(before)
            for a, p in list(held.items()):
                if i != p['exit']:
                    continue
                sell = panel.opens[i, a] * (1 - slippage)
                exit_fee = p['quantity'] * sell * fee
                proceeds = p['quantity'] * sell - exit_fee
                cash += proceeds
                pnl = proceeds - p['budget']
                trades.append(dict(
                    asset=panel.assets[a], decision_date=str(panel.dates[p['index'] - 1]),
                    entry_date=str(panel.dates[p['index']]), exit_date=str(panel.dates[i]),
                    holding_days=int(i - p['index']), budget_usd=p['budget'], quantity=p['quantity'],
                    entry_fill_price=p['price'], exit_fill_price=float(sell), net_pnl_usd=float(pnl),
                    net_return=float(pnl / p['budget']), fees_usd=float(p['fee'] + exit_fee),
                    prediction=p['score'], exit_reason=p['reason']))
                del held[a]
                earliest[a] = i + cooldown_days
            if i > 0 and i + horizon <= indexes[-1]:
                candidates = sorted((a for a in range(len(panel.assets)) if a not in held
                                     and i >= earliest.get(a, indexes[0])
                                     and np.isfinite(scores[i - 1, a]) and scores[i - 1, a] >= threshold),
                                    key=lambda a: (-scores[i - 1, a], panel.assets[a]))
                for a in candidates:
                    if len(held) >= max_positions or cash < minimum_trade:
                        break
                    budget = min(capital, cash)
                    price = panel.opens[i, a] * (1 + slippage)
                    quantity = budget / (price * (1 + fee))
                    cash -= budget
                    held[a] = dict(index=int(i), budget=float(budget), score=float(scores[i - 1, a]),
                                   price=float(price), fee=float(quantity * price * fee), quantity=quantity,
                                   exit=i + horizon, reason='maximum_holding_period')
            after = cash + mark(panel.opens[i]) * factor
            gross = mark(panel.closes[i])
            equity = cash + gross * factor
            marks.extend([after, equity])
            adverse.append(after)
            if held:
                adverse.extend([cash + mark(panel.highs[i]) * factor, cash + mark(panel.lows[i]) * factor])
            adverse.append(equity)
            for a, p in held.items():
                net_return = p['quantity'] * panel.closes[i, a] * factor / p['budget'] - 1
                reason = None
                if exit_signals is not None and exit_signals[i, a]:
                    reason = 'close_signal_next_open'
                elif close_stop is not None and net_return <= -close_stop:
                    reason = 'close_stop_next_open'
                elif close_take is not None and net_return >= close_take:
                    reason = 'close_take_next_open'
                if reason:
                    p['exit'], p['reason'] = i + 1, reason
            if not np.isfinite(equity) or cash < -1e-8 or equity <= 0:
                raise AssertionError('Spot accounting became nonfinite or insolvent')
            flat_reason = None
            if not held:
                if cash < minimum_trade:
                    flat_reason = 'insufficient_budget'
                elif all(i < earliest.get(a, indexes[0]) for a in range(len(panel.assets))):
                    flat_reason = 'cooldown'
                elif i + horizon > indexes[-1]:
                    flat_reason = 'terminal_horizon'
                elif i == 0 or not np.isfinite(scores[i - 1]).any():
                    flat_reason = 'no_forecast'
                else:
                    flat_reason = 'below_threshold'
            positions = [dict(asset=panel.assets[a], cost_usd=p['budget'], quantity=float(p['quantity']),
                              entry_date=str(panel.dates[p['index']]),
                              gross_mark_usd=float(p['quantity'] * panel.closes[i, a]))
                         for a, p in sorted(held.items(), key=lambda item: panel.assets[item[0]])]
            daily.append(dict(date=str(panel.dates[i]), equity_usd=float(equity), cash_usd=float(cash),
                              asset=','.join(p['asset'] for p in positions) if positions else None,
                              position_cost_usd=sum(p['cost_usd'] for p in positions), flat_reason=flat_reason,
                              position_market_value_usd=float(gross), gross_equity_usd=float(cash + gross),
                              positions=positions))
        if held:
            raise AssertionError('Simulation must end flat')
        report, weeks = summarize(daily, trades, marks, adverse, capital, weekly_target, initial_cash)
    report.update(max_positions=int(max_positions),
                  maximum_capital_used_usd=max(r['position_cost_usd'] for r in daily),
                  ticket_return_denominator_usd=capital, account_return_denominator_usd=initial_cash,
                  absolute_weekly_target_usd=capital * weekly_target,
                  mean_weekly_account_return=report['mean_weekly_return'] * capital / initial_cash,
                  exposure_warning='More concurrent capital is different exposure, not improved prediction.',
                  intraday_bound_note=('Sum of all highs then all lows is a conservative bound, '
                                       'not an achievable joint path.'))
    if max_positions > 1:
        report['drawdown_note'] = ('Net liquidation marks sum held assets at open and close; '
                                   'intraday bound sums highs then lows, not an achievable joint path.')
        for week in weeks:
            week.update(return_on_account=week['net_pnl_usd'] / initial_cash,
                        meets_absolute_target=week['net_pnl_usd'] >= capital * weekly_target)
    return report, weeks, trades, daily
