# Swing research delivery plan

The initial workflow is implemented. See the [operating guide](SWING_RESEARCH.md), [first results](../research/findings/pullback.md) and [next steps](ROADMAP.md).

The first study asks whether buying oversold pullbacks in an uptrend improves risk-adjusted performance over holding the same assets. Use a daily close for decisions and the following open for execution. Previously examined history is exploratory. Reserve unseen observations for confirmation.

1. Track reusable code, YAML hypotheses and reviewed findings in Git. Keep market data, generated outputs and the run index in the user archive. Validate archive inputs and keep all new workflows independent of private reports and services.
2. Build four independent components under `fast_trade/research`. Test each on deterministic synthetic prices.
   - Signals and event studies measure conditional returns over 3, 5, 7 and 14 days against comparable unconditional observations. Check prefix invariance and uncertainty with overlapping observations.
   - A funded long-only simulation compares equal-weight holding and random entries after costs. Use chronological folds and record the number of alternatives tried.
   - SQLite indexes immutable experiment artifacts. Preserve failures, data and source fingerprints, configuration, trials, trades and equity in local storage.
   - Discovery generates bounded, seeded candidate searches. A daily scanner ranks signals from a fixed rule and can return no opportunities.
3. Join the components in a YAML runner. Provide CLI and MCP access to run, study, discover, compare, reproduce, search, inspect failures and scan. Provide repeatable local invocation for recurring evaluations.
4. Validate end to end on synthetic data and qualified local candles. Check package contents, lint, tests and coverage. Document known limitations and a runnable example. Report negative findings as well as positive ones.

## Shared interfaces

Daily panels are dictionaries mapping sorted asset names to equal-length, aligned Polars frames with UTC-naive midnight date, open, high, low, close, volume. A candidate is a JSON-compatible dictionary with family, lookback, trend, threshold and horizon. Signals are dictionaries of one-dimensional NumPy boolean arrays indexed by decision date. Costs are fractional per side. Evaluation intervals use integer row indices with an exclusive stop. Avoid external state in numerical functions.
