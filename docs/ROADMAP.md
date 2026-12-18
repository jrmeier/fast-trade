# Roadmap

## Research goal

Start with the [swing research workflow](SWING_RESEARCH.md), its [delivery plan](SWING_RESEARCH_PLAN.md) and the [first pullback findings](../research/findings/pullback.md).

Help traders discover and test long and swing trading ideas, identify when they work, and judge whether the evidence warrants paper trading. Fast backtests let us explore more hypotheses. The more ideas we try, the more important it becomes to check whether the best results hold up on unseen data.

Use these questions to guide development and evaluate experiments.

- **Discovery** — Which signals, assets, and holding periods are worth testing? Record the hypothesis and how many alternatives we tried.
- **Forecasting and regimes** — Can a rule or model estimate forward returns or downside risk using only information available at the decision time? Where does it fail?
- **Validation** — Does the idea beat buy-and-hold or a simple rule after fees and slippage? Check multiple market conditions with walk-forward tests and reserve a final period for independent evaluation.
- **Portfolio construction** — When signals overlap, which trades get funded? Measure drawdowns and returns on the whole account, including idle cash.
- **Reproducibility** — Can someone rerun the experiment from the data version, configuration, and code? Keep negative results alongside promising ones.

## Available in this checkout

| Goal | Starting point |
|---|---|
| Measure forward returns after a signal | `ft research study swing_example.yml` |
| Compare a funded rule with holding and randomized entries | `ft research run swing_example.yml` |
| Select daily rules in rolling training windows | `ft discover swing_example.yml` |
| Rank signals at the latest common close | `ft scan swing_example.yml` |
| Review and replay a study | `ft research list`, `ft research compare`, `ft research reproduce` |
| Optimize a backtest strategy with PyGAD | [`ft evolve`](../README.md#genetic-algorithm-evolver) |
| Inspect saved strategy backtests | `ft backtests list` and `ft backtests show` |
| Follow a strategy on paper | `ft portfolio` |

The [CLI and MCP tools](FEATURES.md) use the same [user archive](../README.md#local-storage). Commit hypotheses and reviewed findings alongside the code. Keep generated tables, logs, models and market data local.

## Proposed next steps

### Improve search and validation

- Add checkpoint and resume support to PyGAD runs. Verify the configuration, data and source hashes before continuing a search.
- Compare PyGAD with random search on the same strategy space, trial budget and held-out windows. [Daily discovery](SWING_RESEARCH.md#choosing-a-search-method) already supports separate genetic and random searches.
- Test a five-day breakout against holding after costs. Reserve an unseen period for confirmation and publish negative results alongside positive ones.
- Compare forward-return models with a simple momentum ranking. Measure whether a forward-only regime filter improves results over the same rule without a filter.

### Make repeated studies easier

- Queue multiple hypotheses with explicit compute limits and a combined report. Today an external scheduler can invoke [refresh](SWING_RESEARCH.md#storage-and-recurring-jobs) for one specification at a time.
- Add a CLI for ranking batches of strategy backtests. The [batch benchmark](PERFORMANCE.md#batch-of-100-strategies-on-downloaded-daily-archives) measures throughput on a fixed workload.
- Extend comparisons to ordinary saved backtests. The current research comparison operates on research run IDs.

### Validate the paper workflow

Connect completed-bar updates, research scans and the paper portfolio. Compare decisions and simulated fills with the backtest under matching timing, capital and cost assumptions. Keep live order routing outside the current scope.

## Related work

- [Action engine](ACTION_ENGINE_PLAN.md) and [simulation loop](RUN_ANALYSIS_PLAN.md) optimization notes
- [Strategy search discussion](https://github.com/jrmeier/fast-trade/issues/20)
