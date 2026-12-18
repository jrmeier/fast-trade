# Oversold pullbacks in an uptrend

**The rule failed its risk-adjusted benchmark.** Across 19 evaluation periods, the seven-day rule averaged a Sharpe ratio of −0.25 versus +0.31 for buying and holding equal weights. Searching 12 combinations in each training window improved the mean to −0.10. Neither approach warrants promotion on this evidence.

## Study design

The [YAML](../hypotheses/pullback.yml) uses BCH, BTC, ETC, ETH, LINK, LTC and XLM from the archived Coinbase daily study. The common calendar runs from 2020-01-01 through 2026-10-23. The seven input checksums matched the saved monthly returns manifest. [Input and runtime fingerprints](pullback_inputs.yml) identify the specific files and implementation. Market data stays local.

This was **exploratory**. The history had already been examined. The original research notes describe [memory errors on the research host](../../docs/DAILY_FORECAST_RESEARCH.md). Hash matches and replay demonstrate consistency with the archived files. They cannot establish that upstream data collection or earlier processing was error-free.

At each close, require 14-day Cutler RSI below 30 and price above its 100-day simple average. Enter the following open with at most one funded position. Charge 0.60% fees and 0.02% slippage per side as a scenario. Use $5,000 per fold, including cash between trades. The tie break is alphabetical.

## Signal evidence

These are net open-to-open returns for every complete event across the full common calendar. The baseline takes all complete asset-days at the same horizon. The interval estimates the difference in percentage points with a paired circular block bootstrap.

| Days | Events | Mean | Baseline | Win rate | 95% interval for excess |
|---:|---:|---:|---:|---:|---:|
| 3 | 298 | 0.71% | −0.74% | 49.0% | 0.16 to 2.80 |
| 5 | 290 | 2.06% | −0.40% | 48.6% | −0.25 to 5.82 |
| 7 | 284 | 2.98% | −0.06% | 50.4% | −0.56 to 7.98 |
| 14 | 263 | 5.01% | 1.16% | 49.8% | −0.93 to 9.16 |

Events overlap and assets can signal together. These intervals have no correction for searching multiple horizons. Seven-day events had a fifth percentile of −15.78%. The positive mean alone says little about whether the opportunity can be captured.

## Funded portfolio

The first 730 days supply training history. Each subsequent fold uses 91 opens spanning 90 days. The 19 complete folds run from 2021-12-31 through 2026-09-06, with 47 trailing days excluded. Each fold starts with fresh capital. The numbers below are arithmetic means over folds, with idle periods included.

| Rule | Funded trades | Mean 90-day return | Mean annualized Sharpe |
|---|---:|---:|---:|
| Fixed 3 days | 61 | −4.10% | −0.38 |
| Fixed 5 days | 46 | −1.88% | −0.11 |
| Fixed 7 days | 42 | −2.57% | −0.25 |
| Fixed 14 days | 29 | −3.90% | −0.23 |
| Rolling search | 33 | −1.37% | −0.10 |
| Equal-weight holding | — | 4.72% | 0.31 |

Discovery selected by training Sharpe among RSI thresholds 25, 30 and 35 crossed with the four holding periods, requiring five training trades. This produced 228 trial records. Both the seven-day rule and rolling search beat holding in 9 of 19 folds.

The seven-day account was invested for only 15.9% of the evaluation intervals. It took 42 funded trades, while the event study measured 284 overlapping observations over a longer sample. Different dates, simultaneous signals, time in cash and forced fold exits all separate those two measurements. A useful follow-up would isolate these effects on matched dates before testing another rule on fresh data.

## Reproduce locally

Place the matching daily snapshots in `daily/` under the directory printed by `ft archive-path` and run these commands from the repository root. For the other fixed horizons, change only `rule.horizon` in a copy beside the original YAML.

```bash
ft research study research/hypotheses/pullback.yml
ft research run research/hypotheses/pullback.yml
ft discover research/hypotheses/pullback.yml
```

Use the returned IDs with `ft research show` and `ft research reproduce`. See the [workflow guide](../../docs/SWING_RESEARCH.md) for execution and benchmark assumptions.
