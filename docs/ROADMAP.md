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

## Where We Are Today

Three layers that mostly work well together:

| Layer | What exists | Maturity |
|---|---|---|
| **Core engine** | YAML strategies → Polars indicators → enter/exit logic → rich summary metrics | Strong; Polars-native in `3.0.0` |
| **Data + CLI** | Archive download (Binance/Coinbase), `ft backtest`, saved runs, logs | Solid |
| **Research tooling** | Evolver (GA), regime models, HMM screener, FXMacroData, MCP server | Growing, uneven |

Recent history reinforces a specific bias:

- **3.0.0** migrated the library from pandas to Polars-native dataframes (breaking) — ~0.43s for a year of 1m BTC backtests.
- **2.1.0** added agent-facing tools (MCP, HMM screen, macro context).
- **Terminal UI was removed** — a deliberate simplification toward headless CLI + agents.
- **`Live.plan.md` exists but `fast_trade/live/` does not** — live execution is planned, not shipped.
- **Issue #20 (AutoML)** is still open and aligns with community interest in mass strategy search.

The CLI and MCP server let researchers and agents repeat the same experiments programmatically.

## Recommended Direction

### 1. Double down on the core loop (highest ROI)

Make this the product:

```text
download data → define strategy in YAML → backtest fast → filter with rules → iterate / evolve → save & compare runs
```

That loop is already differentiated by:

- Low ceremony (YAML datapoints + logic, no Python boilerplate)
- Speed (recent action-engine and simulation work)
- Rich built-in metrics and rules filtering
- Tight archive integration

**Next investments here:**

- Batch / parallel backtest runner (`run_parallel_example.py` suggests this was started)
- Better “strategy search” UX on top of the evolver — grid search, walk-forward, out-of-sample splits
- Stronger saved-run comparison (`ft backtests list/show` is a start; diffing summaries across runs would help a lot)

Use the same execution and cost assumptions for rule-based strategies and model predictions so their results are comparable.

### 2. Lean into the agent/MCP angle (differentiator)

The README already positions MCP as a first-class surface. That’s a smart niche: most backtest libraries are library-only; few expose **`ft backtest`**, **`hmm_screen`**, and **`fxmacrodata_macro_context`** to agents.

**Worth expanding:**

- MCP tools for `evolve`, `backtests list/show`, and batch parameter sweeps
- Structured JSON outputs (not just CLI stdout parsing)
- Example agent workflows: “screen universe → backtest top N → evolve best → report”

This fits the post-terminal direction and matches how the project is already used (closed-source live data + MCP).

### 3. Complete the research → paper path before live trading

`Live.plan.md` describes a full WebSocket live stack (aggregator, DuckDB, executor). That’s a large jump in scope and operational risk.

A more coherent sequence:

```text
Fast backtest → Walk-forward / evolve → Paper portfolio on candle close → Live WS execution
```

`ft portfolio` already exists (paper, stateful, JSONL logs). The gap is connecting it cleanly to:

- Archive or REST candle updates (not full tick streaming yet)
- The same compiled action logic used in backtests
- Scheduled re-evaluation on new bars

That gives **backtest ↔ paper parity** without building the entire live stack at once. Live WebSocket execution should be phase 2+, probably Binance US or Coinbase first, paper-only initially — exactly as `Live.plan.md` suggests.

### 4. Test whether ML improves trading decisions

Compare each model with a simple baseline using the same assets, dates, and capital limits. Keep experiments and their results in this repository so later work can build on them.

| Research question | Experiment |
|---|---|
| Can search find better entry and exit rules? | Compare the evolver with random search using equal trial budgets. |
| Which assets look strongest over the next week? | Compare a forward-return model with a simple momentum ranking. |
| When should a strategy stay in cash? | Compare a forward-only regime filter with the same strategy running unfiltered. |
| Does extra market data improve forecasts? | Compare price-only forecasts with models that add market or macroeconomic context. |

### 5. Deprioritize or avoid (for now)

- **Rebuilding the interactive terminal** — removed for good reasons (complexity, CI pain, limited value)
- **Competing with full bots** (Freqtrade, Jesse, etc.) on live order management
- **Broad exchange support** before one exchange’s paper path is rock-solid

## Concrete Roadmap

### Near term (stabilize 3.0, sharpen the loop)

1. Publish a reproducible swing-trade example comparing a five-day breakout trade with buy-and-hold after costs
2. Document an end-to-end “research workflow” (screen → backtest → evolve → compare)
3. Add batch backtest + summary ranking CLI
4. Extend MCP with comparisons of saved runs against benchmarks

### Medium term (close remaining bottlenecks)

5. Candle-close paper runner wired to archive updates + portfolio
6. Walk-forward / train-test split in evolver config
7. Re-profile summary / trade-log builders now that simulation is Numba-accelerated
8. Optional Rust/Cython only if Numba stops being enough for a measured hotspot

### Long term (only if paper path is solid)

9. Implement `fast_trade/live/` per `Live.plan.md`, paper first
10. Hyperliquid integration (already referenced in HMM screen)

## Related Docs

- `Live.plan.md` (repo root) — live WebSocket execution plan
- `ACTION_ENGINE_PLAN.md` — action-path optimization notes
- `RUN_ANALYSIS_PLAN.md` — simulation-loop optimization notes
- Issue [#20](https://github.com/jrmeier/fast-trade/issues/20) — AutoML / strategy search discussion
