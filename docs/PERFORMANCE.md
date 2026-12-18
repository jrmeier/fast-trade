# Performance

`fast-trade` `3.0.0` is Polars-native so you can iterate on strategies without waiting on backtests.

## Headline numbers

Measured on Binance.US `BTCUSDT` 1m archive data (**525,058** bars, `2025-09-12` → `2026-09-12`):

| Workload | Result |
|---|---|
| Full-year EMA-cross + RSI backtest | **~0.43s** end-to-end |
| 2-month 1m backtest (~89k bars) | **~0.17s** end-to-end |
| FinTA indicator suite vs pandas FinTA | **~1.9×** faster |
| ATR(14) | **~5×** faster |
| WMA(20) | **~100×** faster |
| OBV | **~3×** faster |

### Multi-year 1m throughput (EMA-cross + RSI)

Local archive holds ~1y of live 1m bars. Longer windows tile that real series
with date shifts so bar counts match calendar lengths (engine throughput, not
live multi-year PnL).

Same strategy and bars, **pandas `2.1.0` (`origin/master`)** vs **Polars `3.0.0`**
(mean of 3), after Numba sim + FinTA hotpath work:

| Horizon | Bars | pandas 2.1 | Polars 3.0 | Speedup |
|---|---:|---:|---:|---:|
| 1 year | ~526k | 0.81s | **0.41s** | **1.99×** |
| 2 years | ~1.05M | 1.65s | **0.74s** | **2.22×** |
| 5 years | ~2.63M | 4.29s | **1.81s** | **2.37×** |
| 10 years | ~5.25M | 9.75s | **3.99s** | **2.45×** |

Polars stays roughly linear; the gap widens with length now that account
simulation is no longer the dominant shared Python loop. Raw JSON:
`docs/bench_pandas_vs_polars_years.json`.

Reproduce:

```bash
python scripts/bench_strategy_backtest.py --start 2025-09-12 --stop 2026-09-12 --freq 1Min --repeat 3
python scripts/bench_multi_year.py --years 2 5 10 --repeat 3
# needs a master worktree, e.g. git worktree add /tmp/ft_pandas origin/master
python scripts/bench_pandas_vs_polars_years.py --years 1 2 5 10 --repeat 3
```

## FinTA indicator table (pandas FinTA snapshot vs Polars)

| Indicator | pandas | Polars | Speedup |
|---|---:|---:|---:|
| SMA(50) | 0.0076s | 0.0041s | **1.83×** |
| EMA(50) | 0.0060s | 0.0036s | **1.67×** |
| RSI(14) | 0.0197s | 0.0164s | **1.20×** |
| ATR(14) | 0.0600s | 0.0118s | **5.08×** |
| MACD | 0.0155s | 0.0095s | **1.64×** |
| BBANDS(20) | 0.0162s | 0.0137s | **1.19×** |
| WMA(20) | 0.5486s | 0.0052s | **105×** |
| STOCH | 0.0176s | 0.0168s | ~1.05× |
| OBV | 0.0296s | 0.0096s | **3.08×** |
| SAR | 0.7663s | 0.7154s | **1.07×** (pre-Numba; now Numba-accelerated) |

**Suite** (SMA+EMA+RSI+ATR+MACD+BBANDS+STOCH+OBV): pandas **0.158s** → Polars **0.082s** (**1.92×**).

## Strategy backtest stages (1 year, 1m)

Post-optimization (mean of 3):

| Stage | ~time | Share |
|---|---:|---:|
| Indicators | ~0.07s | ~17% |
| Summary | ~0.06s | ~13% |
| Load kline | ~0.04s | ~10% |
| Account simulation | ~0.04s | ~10% |
| Action generation | ~0.02s | ~5% |

End-to-end mean **~0.43s** (overhead from frame assembly / validation fills the rest).

## Keeping it fast

Prefer native Polars / NumPy vectorized paths. Avoid `Series.rolling_map` Python
UDFs and per-bar Python loops. Hot stateful paths use Numba (`fast_trade/_accel.py`
+ the simulation kernel in `run_analysis.py`).

| Pattern | Examples | Notes |
|---|---|---|
| `_rolling_mean` / `_ewm_mean` | SMA, EMA, ATR, MACD | Fast path — reuse these |
| Weighted `rolling_mean` / sliding matmul | WMA, HMA | WMA no longer uses `rolling_map` |
| Vectorized NumPy | OBV, RSI, CCI MAD, FVE, LINEAR_REGRESSION | No Python row loops |
| Numba `@njit` | Account sim, SAR, PSAR, KAMA, FRAMA | Required dependency (`numba>=0.60`) |
| Centered Polars rolling | WILLIAMS_FRACTAL | Uses `rolling_max` / `rolling_min` |

### Done (hotpath pass)

1. **Simulation** — float math in-loop; `np.round(..., 8)` once on outputs; Numba kernel with Python fallback (progress callbacks force fallback).
2. **FinTA stateful** — SAR / PSAR / KAMA / FRAMA via Numba kernels in `_accel.py`.
3. **Leftover `rolling_map` / Python loops** — CCI, FVE, WILLIAMS_FRACTAL, LINEAR_REGRESSION vectorized.
4. **Bench scripts** — dropped needless huge-frame `.clone()` in timing loops.

### Remaining FinTA / backtest wins

1. Re-measure SAR/PSAR vs pandas FinTA after Numba (table above still shows pre-Numba SAR).
2. Profile summary / trade-log builders next — they are now competitive with sim.
3. Keep parity tests when rewriting — SMA/EMA/RSI already match pandas FinTA within ~1e-10.

## Benchmarks

### Batch of 100 strategies on downloaded daily archives

Measured on October 24, 2026, using the Ryzen 9 7900X (12 cores / 24 threads).
The input was 15 daily Hyperliquid BTC trade files from the local archive, covering October 5–19. After verifying source SHA-256 markers, 4,001,248 unique trades became
21,600 one-minute OHLCV candles. Exact duplicate trades were removed; nine empty
minutes use the previous close and zero volume. Partial boundary days were
excluded. These are real archive observations, without tiling.

The batch contains 25 EMA crossover, 25 SMA crossover, 25 RSI reversion, and
25 Bollinger reversion configurations. Every run calculates indicators, actions,
account simulation, validation, trade logs, and complete summaries: **2,160,000
input bars per batch**. The engine also appends 37 closing records for
`exit_on_end`. All 100 strategies produce trades, and their summaries match
across execution modes, excluding the elapsed-time field.

| Execution | Polars threads per worker | Median batch time | Backtests / second |
|---|---:|---:|---:|
| Sequential, default thread pool | 24 | 1.457s | 69 |
| Sequential | 1 | 0.897s | 111 |
| 4 Python threads | 1 | 0.619s | 162 |
| 12 spawned processes | 1 | 0.118s | 848 |
| 24 spawned processes | 1 | **0.102s** | **984** |

These are medians of three sequential/thread trials and five process trials,
with candles resident and process pools reused. The fastest repeated batch is
**14.3×** faster than the default sequential configuration. The fastest first
batch used 12 processes: **0.570s**, including pool creation, worker imports,
worker data loads, and worker JIT/cache initialization. Parent interpreter imports,
strategy generation, archive conversion, result verification, and artifact writes
are outside these batch timings. Parent data load and any parent JIT warmup are
reported separately by the script.

The benchmark runner loads candles once per process and sends only summaries
back to the parent, avoiding transfers of all simulation frames. Set
`POLARS_MAX_THREADS=1` before starting Python to avoid nested thread pools.
For a single batch, fewer workers can finish sooner because startup dominates.
This is an engine throughput measurement on one asset and window; it does not
establish strategy performance outside that window.

```bash
source venv/bin/activate
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/bench_backtest_batch.py \
  --data "$(ft archive-path)/benchmarks/batch_100_20261024/BTC-1Min.parquet" \
  --out "$(ft archive-path)/reports/batch_100_20261024/process_24_p1" \
  --strategies generated_strategies/batch_100_20261024 \
  --mode process --workers 24 --repeat 5
```

The runner also accepts `--mode sequential` or `--mode thread`. It writes 100
YAML strategies, complete summaries, CSV/Parquet rankings, and timing JSON.
Local evidence is in `reports/batch_100_20261024/sweep.json`; source manifests,
data preparation details, and candles are in
`ft_archive/benchmarks/batch_100_20261024/`. Both artifact directories are ignored
by Git.

### Batch of 1,000 backtests across ten assets

The same 100 configurations were run on each of BTC, ETH, SOL, HYPE, XRP,
DOGE, SUI, LINK, AVAX, and BNB, using the same October 5–19 daily SSD archives.
Checksum-verified source files contain **13,539,472 unique trades**, producing
21,600 one-minute candles per asset and **21.6 million input bar evaluations**
per batch. Empty minutes use the same previous-close/zero-volume policy; the
longest empty run is four minutes.

| Execution | Polars threads per worker | Median batch time | Backtests / second |
|---|---:|---:|---:|
| Sequential, default thread pool | 24 | 15.333s | 65 |
| 12 spawned processes | 1 | 1.155s | 865 |
| 16 spawned processes | 1 | 1.032s | 969 |
| 20 spawned processes | 1 | 1.001s | 999 |
| 24 spawned processes | 1 | **0.924s** | **1,082** |

The 24-process pool is **16.6×** faster than the default sequential baseline.
The fastest first batch takes **1.566s** with 16 processes, including worker
startup. Timing boundaries and repetition counts are the same as above: three
sequential trials and five trials per reused process pool. Every complete summary
matches across all five configurations; the BTC subset also matches the earlier
independent single-asset run, excluding elapsed time and asset name prefixes.

Pass a directory of `SYMBOL.parquet` files to generate 100 configurations for
each asset, with unique names and summaries tied to that asset's candles:

```bash
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/bench_backtest_batch.py \
  --data "$(ft archive-path)/benchmarks/batch_1000_multi_asset_20261024/candles" \
  --out "$(ft archive-path)/reports/batch_1000_multi_asset_20261024/process_24_p1" \
  --strategies generated_strategies/batch_1000_multi_asset_20261024 \
  --mode process --workers 24 --repeat 5
```

Local evidence, asset counts, full summaries, rankings, and the preparation script
are in `reports/batch_1000_multi_asset_20261024/`. The archive manifests and candle
files are in `ft_archive/benchmarks/batch_1000_multi_asset_20261024/`.

### Compact million-rule research screens

`fast_trade.ml.parameter_sweep` and `scripts/run_million_search.py` cache
indicators and evaluate parameter arrays through a native financial ledger.
These screens return compact statistics, rather than a complete engine frame,
trade log, and summary for each configuration. Their throughput is not directly
comparable to the full backtest batches above.

The first screen evaluated one million asset/frequency/parameter combinations
across ten assets and five indicator families. Training took 2.17 seconds with
cached markets. All 20 candidates frozen after training/validation lost money on
the subsequent 12-day test; their mean return was -10.38%. This was a short-window
research result, not evidence that no strategy can work. Frozen specifications,
source audits and results are under `reports/million_search_20261024/`.

### Two million composite rules over several market cycles

`fast_trade.ml.exotic_search` expands the rule language to 43 actual TA
transformers represented by 95 fixed daily/weekly feature series. Rules combine
two to four category-distinct entry conditions, independent exit conditions,
voting, optional trend/volatility gates, stops, targets, holding limits and
cooldowns. Exact parameter tuples are deduplicated; related rules are not
independent statistical hypotheses. This is a spot long/cash experiment.

Features use past-only normalization. Only complete Monday–Sunday weekly bars
become available, at Sunday close. Decisions execute at the next observed daily
open with adverse slippage; stops are daily-close triggers, not guaranteed
intraday fills. Entry fees are reserved within available spot cash. Independent
cash/coin accounting verifies finalist equity against the native ledger.

The source audit found 2,476 complete minute-archive days over July 2015–October
2024, with partial/conflicting records on the other dates. The experiment uses
one coherent official Coinbase BTC-USD daily snapshot after comparison with the
archive, without splicing or inventing bars. Raw responses, source differences,
hashes and audit notebooks remain in the local artifact directories.

The frozen experiment contains **2,000,000 unique rules**, evaluated separately
on calendar years 2017, 2018 and 2019: six million annual ledger simulations.
Twelve workers completed evaluation in 6.5 seconds; training, scoring, selection
and artifact writes took **8.21 seconds**, excluding data acquisition, feature
building, rule generation and initial native warmup. Of 103,842 training
survivors, a diverse shortlist of 5,000 advanced to 2020/2021 validation; 855
passed both years and 20 were frozen before testing 2022–October 2024.

Costs are an explicit conservative scenario: **0.6% fee per side plus 0.02%
slippage per fill**, based on the documented current Coinbase Exchange base
taker tier, not historical/account-specific fees. Stress and lower-fee
sensitivity results are retained separately. No historical futures availability,
funding or shorting is assumed.

The first held-out period produced nine profitable finalists; five beat BTC
buy-and-hold. The equally funded 20-rule basket returned -7.95%, versus +28.70%
for BTC. A subsequent plan locked those rules before downloading October
2024–October 2026 daily candles. None of the five first-period winners beat BTC
again. The candidate ranked first by **validation**, before either test, remained
profitable in both periods: +41.81% then +22.82%, versus BTC +28.70% then +28.91%.
Its continuous January 2022–October 2026 diagnostic returned +74.17% with 42.12%
maximum daily-close drawdown, versus +67.76% and 67.19% for BTC. It completed
31 round trips and held BTC on 38.53% of daily bars. This is a research candidate,
not established statistical alpha; the winning subset's failure to repeat and
strong fee sensitivity are material findings.

An additional plan froze the identical 20 BTC rules before retrieving ETH-USD
and LTC-USD daily data. With no asset-specific tuning, the validation-ranked
first candidate returned +75.49% on ETH (39.62% drawdown), versus buy-and-hold
-37.47%; it lost 81.26% on LTC (82.74% drawdown), versus buy-and-hold -62.52%.
These transfer tests cover the same January 2022–October 2026 window and costs.
The behavior therefore fails to generalize across these three assets. The
executed `research_results.ipynb` includes all outcomes and equity/drawdown curves;
`asset_transfer_plan.json` and `asset_transfer_data_audit.json` preserve the
pre-download commitment and source provenance.

The reference specification is `research/campaigns/exotic_search_example.yml`. To prepare a new
isolated run using an audited, contiguous `BTC-USD_daily.parquet`:

```bash
source venv/bin/activate
mkdir -p "$(ft archive-path)/reports/exotic_new"
cp research/campaigns/exotic_search_example.yml "$(ft archive-path)/reports/exotic_new/search_spec_draft.yml"
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_exotic_search.py \
  --data "$(ft archive-path)/benchmarks/exotic_decade_20261024" \
  --out "$(ft archive-path)/reports/exotic_new" --workers 12
```

The runner freezes the specification, rules, feature catalog and source-code
hashes before training. Separate `--phase prepare`, `train`, `validate`, and
`test` modes verify pinned artifacts and checkpoint hashes. Existing frozen
runs reject changed source bytes. Repeating this historical experiment does
not produce a new untouched test.

Local evidence is under `reports/exotic_decade_20261024/`: `search_spec.yml`,
`training_checkpoint.json`, `frozen_finalists.json`, `summary.json`,
`confirmation_plan.json`, `confirmation_summary.json`, and
`research_findings.json`. `finalist_rules.yml` expands the exact indicator
names, predicates, normalization and risk settings; this composite grammar
uses the research runner and is not a standard `ft backtest` strategy file.

### Local tuning of the frozen candidate

`scripts/tune_exotic_candidate.py` preserves candidate 852774 as variant zero,
then evaluates 1,728 combinations of nearby stops, targets, holding limits and
cooldowns, plus entry-condition removals and threshold checks (1,756 unique
tuples in total). It freezes source hashes and its method before evaluation.
An optional provisional risk variant is selected using only BTC calendar years
2017–2021, ranking the lower quartile of each setting and its adjacent settings.
The original candidate remains the reference throughout.

The first tuning run selected a 1% daily-close stop and zero cooldown. On the
already-seen January 2022–October 2026 history, BTC return increased from 74.17%
to 76.70%, but drawdown increased from 42.12% to 48.69%; ETH return fell from
75.49% to 49.12%. This does not support replacing the original risk settings.
Removing the volatility gate preserved exact daily equity on BTC 2017–2026
and ETH/LTC 2022–2026, identifying a possible simplification. The 3% close-based
stop also merits execution research: 22 of 31 BTC round trips included a stop
trigger; next-open fills and fees allowed losses beyond that threshold.

These are retrospective stability diagnostics. All later prices and asset
results were seen before this local study was designed; they are not a fresh
holdout or independent proof of improvement. Further tuning needs confirmation
on future observations. Allocation scenarios and fee sensitivity are reported
separately from changes to the signal.

```bash
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/tune_exotic_candidate.py --out "$(ft archive-path)/reports/candidate_tuning_new"
```

Output directories are immutable: choose a new directory for each run.
Local results are in `reports/candidate_tuning_20261024/`, including `plan.yml`,
`frozen_selection.json`, `one_parameter_at_a_time.csv`, `baseline_vs_provisional.csv`,
`trade_audit.csv`, and `audit_summary.json`.

### Causal HMM entry-regime hypothesis

`fast_trade.ml.hmm_filter` adds train-only feature scaling, Gaussian HMM fitting,
and forward-only state probabilities. `scripts/run_hmm_hypothesis.py` tests the
frozen composite candidate without changing its exits or risk parameters.
The reference protocol is `research/campaigns/hmm_hypothesis_example.yml`.

The study fits three states on the preceding three calendar years, refitting
quarterly. Features are daily log returns, 20-day return volatility, range/close,
20-day log momentum, and relative log volume. Three fixed seeds compete on
training likelihood. States are sorted by training emission mean volatility;
an entry is vetoed when the highest-volatility state's filtered probability is
at least 70%. Each refit initializes from its own final training filtered
posterior. The next observation receives one transition before its emission.
Positions, cash, queued orders and cooldown persist across quarterly refits.

The simple-volatility comparator matches each model's **training day-veto rate**
using a training-only quantile. This does not match subsequent dollar exposure
or trade counts; those are reported separately. Both filters preserve all exits.
The original, HMM filter, simple filter, buy-and-hold and cash use consistent
execution assumptions. The spot scenario retains 0.6% fees per side and 0.02%
adverse slippage per fill, plus a separate predeclared cost stress.

January 2022–October 2026 net returns were:

| Asset | Original candidate | HMM entry filter | Simple volatility filter |
|---|---:|---:|---:|
| BTC | +74.17% | +85.73% | +80.17% |
| ETH | +75.49% | +24.74% | +3.49% |
| LTC | -81.26% | -78.66% | -82.46% |

BTC drawdown fell from 42.12% to 41.10%, but only three original BTC entries
were classified adverse, below the predeclared five-per-group reporting floor.
All three lost money. ETH's six adverse entries had higher mean log trade
returns and a lower stop rate than its other entries, contradicting the general
hypothesis. Its filtered drawdown increased from 39.62% to 54.68%. The original
remains the reference; BTC HMM filtering is a limited research lead, not a
cross-asset upgrade. No threshold or state was retuned after this result.

All 60 selected quarterly models converged; no quarter needed fallback. Actual
saved models reproduce their training likelihoods and stored probabilities;
prefix/future-perturbation checks and independent account parity pass. Attribution
uses the original entry **signal date**, before the fill day's close. A terminal
force-close retains any pending stop intent separately from its execution reason.

These prices were already examined before this hypothesis was designed. Causal
inference timing does not restore an untouched performance holdout. The default
output is `reports/hmm_hypothesis_20261024/`; it includes the immutable method,
quarterly models, diagnostics, trade attribution, policy outcomes and executed
`hypothesis_results.ipynb`. To reproduce in a fresh output directory:

```bash
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/run_hmm_hypothesis.py \
  --config research/campaigns/hmm_hypothesis_example.yml --out "$(ft archive-path)/reports/hmm_hypothesis_new" --workers 6
```

The existing `regime.py` apply path uses full-sequence decoding/posteriors.
Historical trading decisions should use the forward-only API above; ordinary
full-window smoothing can let later observations change earlier state labels.

### Regime-conditioned strategy selection (2026-10-24)

`scripts/run_regime_router.py` evaluates whether causal market context can select
an expert before a forward 30-, 60-, or 90-day episode. The fixed library has
50 long/cash spot experts: cash, buy-and-hold, and eight families at six lookbacks.
Fourteen predeclared selectors include soft HMM states, forecasts of future state
occupancy, historical analogs, ridge regression, ExtraTrees, and simple controls.
The primary selector is `trees_hybrid3`, compared with otherwise identical
`trees_raw` and trailing unconditional expected utility (`mean`).

Every historical training example retains the HMM probabilities available on its
own prior close. Quarterly fits use only preceding data. Weekly training labels
must complete before each prediction; preprocessing fits only training rows.
The chosen expert remains fixed during the episode, while its daily target can
change. Positions start flat and liquidate at the final close. A separate
continuous buy-and-hold control avoids repeated boundary fees.

Utility is log terminal equity minus half the episode drawdown fraction. The
physical account reserves entry fees; drawdown includes marks before and after
fills. Equal-capital sleeves are pooled before computing portfolio drawdown.
Base costs are 0.6% per side plus 0.02% adverse slippage; lower and stress scenarios
replay the same choices without reselection. Five seeded date offsets are
overlapping sensitivity schedules, not independent samples.

Using 24 workers on the Ryzen 7900X, the BTC/ETH/LTC experiment completed
3,906,000 expert/episode/cost simulations and 21,882 selector forecasts in 69.92s.
An untuned BCH/ETC/XLM/LINK transfer, specified before the first results and
new-asset downloads, added 3,794,400 simulations and 22,904 forecasts in 88.10s.
Together these used 374 quarterly HMMs and 1,122 seed trials. No model fit failed;
one numerically valid selected fit did not converge and is explicitly recorded.
Simulation counts include overlapping daily origins and are not independent
market observations. Preparation, code review, tests and reporting are excluded
from those compute timings.

The frozen primary success criterion failed in both studies. Cumulative base-cost
results for the first seeded 60-day schedule were:

| Asset | Evaluation era | Hybrid net return | Maximum drawdown |
|---|---|---:|---:|
| BTC | 2022–2026 | -29.97% | 55.57% |
| ETH | 2022–2026 | +117.79% | 29.14% |
| LTC | 2022–2026 | -22.05% | 52.78% |
| BCH | 2023–2026 | -51.27% | 65.69% |
| ETC | 2023–2026 | -63.80% | 76.61% |
| XLM | 2023–2026 | +42.29% | 49.82% |
| LINK | 2023–2026 | +51.87% | 42.35% |

These are compounded returns across many 60-day episodes, not returns from one
60-day trade. ETH's five 60-day offsets ranged from -21.30% to +117.79%. LINK was
profitable in 14/15 horizon/offset schedules, but the raw-context tree selector
outperformed the HMM hybrid on all five LINK 90-day schedules. This is an
asset-specific research lead, not evidence of a reliable universal HMM classifier.
The same primary BTC choices returned +7.65% at 0.1% per-side fees, with 49.90%
drawdown; changing cost assumptions does not establish prediction robustness.

Output: `reports/regime_router_20261024/regime_routing_results.ipynb`, frozen plans,
raw predictions, dated HMM contexts/models, episode and daily account paths,
transfer data receipts and independent verification. All primary history was
already seen; asset transfer does not remove shared-market dependence or known-era
bias. `paper_forecasts.json` contains last-close as-of snapshots computed after
their nominal opening time. They are not timely executable calls. The separate
`forward_validation_plan.yml` requires fresh observations and a timestamped
forecast before an eligible future fill; no orders were submitted.

```bash
source venv/bin/activate
POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/run_regime_router.py --config research/campaigns/regime_router_example.yml \
  --out "$(ft archive-path)/reports/regime_router_new" --workers 24
```

The runner refuses to overwrite a frozen experiment. Optional YAML `source_files`
maps declared assets to dense daily Parquet paths for an explicitly scoped transfer.

### Forge resources and genetic-search diagnostic (2026-10-24)

The read-only inventory in `reports/resource_research_20261024/data_inventory.json`
separates the seven pinned Coinbase daily datasets from the much larger,
unqualified raw archives. BTC has 4,114 daily bars beginning in July 2015;
ETH/LTC begin in 2019; BCH/ETC/XLM/LINK begin in 2020. All end on October 23,
2026. Host SSD/HDD trade, funding, context and order-book directories have
different date coverage. Export checkpoint row counts and directory endpoints
do not certify unique observations, regular frequency or continuous history.
The active host research pipeline reports unresolved integrity history; its
state was not changed and it is not used as a newly qualified dataset.

Compute inventory: Ryzen 9 7900X, 12 cores/24 logical CPUs, 122 GiB RAM
(approximately 111 GiB available at inspection), RTX 4070 SUPER with 12 GiB
VRAM. Host archive tiers have roughly 825 GiB free on `fast-a`, 714 GiB on
the active `fast-b` tier, and 2,744 GiB on the 8 TB HDD. These are time-stamped
inventory observations, not reservations for new jobs.

A bounded XGBoost CPU/CUDA benchmark used identical synthetic float32 inputs,
64 features, 256 depth-six histogram trees and two timed fits per case after
warmup. Median times were:

| Synthetic rows | CPU, 12 threads | CUDA | CPU/CUDA ratio |
|---|---:|---:|---:|
| 50,000 | 0.898 s | 0.356 s | 2.52x |
| 250,000 | 1.478 s | 0.574 s | 2.57x |

All GPU boosters reported `cuda:0`; predictions were finite with no fallback
warnings. Sampled process VRAM peaked at 300 MiB. These are fit timings on a
shared machine, with only two repeats, not market-prediction results or a
speedup estimate for trading ledgers. XGBoost 3.4.1 and its CUDA dependency were
installed in the research environment; existing numerical package versions
were preserved. Detailed timings, versions and memory samples are retained in
`reports/resource_research_20261024/gpu_benchmark/`.

`scripts/run_pygad_pilot.py` uses actual PyGAD 3.8.1 with the existing compiled
physical spot ledger. The fixed pilot compares eight paired seeds, each with
96 individuals over 40 generations, against random sampling from the same
28-gene spaces and common initial population. The random control receives
exactly the same number of unique decoded strategy evaluations as its paired
GA run. Disabled-gate duplicates and retained parents do not inflate the count.
Matched evaluation counts do not imply matched runtime.

Fitness uses standard log equity and drawdown from three separate BTC
calendar-year simulations, 2017–2019. Every pair's best training candidate is
frozen before the 2020–2021 evaluation and the 2022–October 2026 BTC/ETH/LINK
diagnostic. The six-round-trip minimum applies only to training; later
no-trade, sparse and losing outcomes remain visible. Base and stress costs
replay the same winners. All these historical eras were already inspected:
this measures optimizer behavior rather than independently establishing alpha.
The existing `ft evolve` implementation and its legacy summary metrics are
unchanged; this experiment bypasses that fitness path.

The completed pilot evaluated 3,776 unique decoded strategies per method per
seed: 60,416 strategy evaluations across both methods and all eight seeds,
or 181,248 training rule/year simulations. GA improved training fitness in
7/8 pairs but won the 2020–2021 comparison in only 4/8. Its mean paired utility
advantage was **−0.03293**; 4/8 GA winners and 7/8 random winners beat the zero
cash-utility reference in that evaluation. Mean 2022–2026 diagnostic utility
was negative for both methods on each of BTC, ETH and LINK. This pilot gives
no evidence to prioritize a larger run of this GA grammar over random search.

Search and later diagnostics took 1.81 seconds with eight workers, excluding
imports, feature preparation and development; feature preparation separately
took 0.23 seconds. Mean per-seed GA search time was 0.464 seconds versus 0.323
for random search. Existing Numba caches may be loaded during worker warmup;
these timings are not a clean-install end-to-end benchmark. Source, inputs,
all training scores and all 16 selected rules are retained in
`reports/resource_research_20261024/pygad_pilot/`.

The frozen run's auxiliary `ga_population_visits` and `ga_total_reuse` fields
omit the last population because PyGAD does not invoke `on_fitness` for it.
The separate `accounting_erratum.json` records the corrected 3,936 population
slots and 160 reused slots per seed, replacing the reported 3,840 and 64.
The 3,776 unique evaluations already include that final population; budgets,
selection and financial results are unaffected. Original frozen files remain
unchanged so the correction is auditable.

```bash
source venv/bin/activate
python scripts/run_pygad_pilot.py --prepare --out "$(ft archive-path)/reports/pygad_reproduction"
python scripts/run_pygad_pilot.py --run --out "$(ft archive-path)/reports/pygad_reproduction"
```

Use a new output directory. Preparation pins the plan, source and data before
scoring; execution refuses changed inputs or an already-started run. The exact
plan is `research/campaigns/pygad_pilot_example.yml`. Resource priorities and falsifiable next
questions are retained in `reports/resource_research_20261024/research_program.yml`.

The separate fixed-cash comparison reproduced all 315 saved continuous-hold
paths and independently checked 1,575 unique controls. On LINK's primary
60-day schedule, a 50% initial LINK/50% cash portfolio returned 36.92% with
60.33% maximum drawdown, versus 49.05%/34.28% for raw-feature routing and
51.87%/42.35% for HMM routing. Both selectors improved return and drawdown
against that control in 10/15 overlapping base-cost schedules. Initial weights
drift with price: this is neither daily rebalancing nor an allocation fitted
to realized drawdown. It remains a retrospective follow-up, with no new
independent financial validation. Source hashes, full sensitivity tables and
the independent cash/coin replay are in the same resource research directory.

### Stronger controls and staggered LINK research

The subsequent frozen studies are in `reports/usable_research_20261024/`.
The primary LINK candidate divides initial capital equally among all 15
existing raw-feature router schedules: five offsets for each of the 30-, 60-
and 90-day horizons. Each sleeve retains its own cash and LINK quantity and
pays for every trade, including vintage-boundary exits. Drawdown is computed
from summed contemporaneous NAV, not from averaged sleeve drawdowns.

On the common March 29, 2023–August 28, 2026 span, this policy returned
62.75% with 27.11% marked maximum drawdown. Monthly 50% LINK/cash rebalancing
returned 60.69% with 47.40% drawdown; holding LINK returned 62.39% with 75.42%
drawdown. Base costs are 0.60% fee and 0.02% slippage per trade leg. The router
returned 51.51% under 0.80% fees and 0.05% slippage. Its calendar-year cold
restarts were positive, but gains were concentrated in 2025. The same router
lost money on five of the other six assets; this is a LINK-specific research
lead, not a general crypto allocator. The 2,736 accounting outcomes took
3.30 seconds after inputs were prepared, excluding model fitting and setup.
An independent physical replay reproduced the complete primary path.

A fixed execution-delay stress moves expert choices, signals and vintage
exits together. On its common April 1, 2023–August 28, 2026 span, zero delay
returned 62.75%, one-day delay 31.50%, and three-day delay 2.38%. The latter
had negative specified utility. These whole-day stresses are not estimates
of five-minute latency, but show why timely paper decisions matter.

These are previously inspected prices and choices. Offsets overlap, sleeves
share one asset, and neither adding sleeves nor restarting by year creates
independent validation. Marks include before/after open trades and before/after
close liquidations, not intraday highs/lows. A real-time paper implementation
must record actual computation and quote receipt times; it cannot backdate
fills to a nominal daily open or close.

Other completed challenges narrowed the research direction:

- Fourteen simple controls generated 4,410 matching paths. Neither original
  primary LINK selector was dominated in both return and drawdown, but each
  was dominated on 5/15 overlapping base-cost schedules. Some controls had
  higher specified utility despite greater drawdown.
- Leave-target-asset-out training produced a tempting 113.42% primary LINK
  return, yet only 5/15 base schedules were profitable (median −5.04%). The
  pooled model was positive on 4/15. This does not justify promotion.
- Portfolio momentum selected on 2021–2022 lost 59.77% in 2023–October 2026.
  The predeclared monthly top-three momentum policy gained only 5.80%, versus
  171.70% for monthly equal-weight allocation. The 752 outcomes took 7.99 seconds.
- A fixed next-hour risk diagnostic used 45 daily fits and 2,871 paired
  asset-hours on BTC/ETH/LINK. Native funding/OI/basis features made primary
  ExtraTrees MSE 0.0308% worse; Ridge's 0.3732% improvement also had a descriptive
  interval crossing zero. Compute took 16.18 seconds. This is retrospective
  mark-risk prediction, with uncertified historical receipt timing, not alpha.

These wall times describe individual runs on the shared research machine;
they are not clean-install or production throughput guarantees. Plans, source
pins, complete results, failures and independent review receipts are preserved.

### Bounded PyGAD research campaigns

`scripts/run_pygad_large.py` extends the prepared daily feature-bank research
path. It uses real PyGAD one-generation transitions with explicit per-generation
seeds. Each worker retains its population, at most 8,192 scalar cache entries,
and 16 best training candidates. Two rotating checkpoints preserve restart
state; losing candidates are not accumulated. This does not change `ft evolve`.

```bash
source venv/bin/activate
python scripts/run_pygad_large.py prepare --config research/campaigns/pygad_large_example.yml --out "$(ft archive-path)/reports/my_large_run"
python scripts/run_pygad_large.py run --out "$(ft archive-path)/reports/my_large_run" --workers 16
```

The example needs the existing pilot's prepared banks at its configured path.
Preparation verifies their hashes and pins the config, sources and dependencies.
Re-running `run` resumes the same campaign at a committed boundary. Source drift,
corrupt checkpoints and failed jobs require review; they are not silently skipped.
Random search shares the initial population and matches each evolution's actual
training evaluator rows. Counts include reevaluations after cache eviction and
disclosed checkpoint rollback work, and are not lifetime unique strategies.

The example searches BTC, ETH and LINK with eight seeds each, population 512,
and 1,024 transitions. Fitness sees only 2021–2023 bars with earlier causal
warmup. All 48 selected winners must be frozen before later diagnostics begin.
The separate evaluation script requires a pre-frozen evaluation plan and source
receipt; it verifies the selection against completed job files and checks the
compiled ledger against physical cash/coin accounting. These historical prices
were previously inspected, so later results are retrospective diagnostics.

The October 25, 2026 campaign completed all 24 pairs with 12,398,591 evaluator
rows per method (24,797,182 total; 74,391,546 annual fold-ledger rows). Search
wall time was 351.72 seconds with 16 workers, including worker setup and warmup;
preparation, testing and later diagnostics are excluded. Sampled process-tree
RSS peaked at 3.67 GiB, with no retries or failed jobs. These are evaluation
counts, not lifetime unique strategies or production throughput guarantees.

Scaling succeeded; the later strategy results remained weak. GA mean 2024
utility exceeded matched random search on BTC and LINK, but trailed buy-and-hold
on all three assets. In the separately reset January 2025–October 23, 2026
period, median GA returns were −14.87% BTC, −40.95% ETH and −55.40% LINK, and
GA mean utility trailed random on every asset. All 48 fixed winners, 864
candidate replays and 72 baseline results remain in
`reports/pygad_large_20261025/`; none was promoted to the frozen paper strategy.

### Other benchmark commands

```bash
# FinTA pandas-snapshot vs current Polars (needs /tmp/ft_bench/finta_pandas.py)
# Strategy backtest stages on archive 1m data:
python scripts/bench_strategy_backtest.py --start 2025-09-12 --stop 2026-09-12 --freq 1Min --repeat 3

# 2y / 5y / 10y 1m throughput (tiled from live 1y archive):
python scripts/bench_multi_year.py --years 2 5 10 --repeat 3

# pandas 2.1.0 (origin/master worktree) vs Polars 3.0.0:
# git worktree add /tmp/ft_pandas origin/master
python scripts/bench_pandas_vs_polars_years.py --years 1 2 5 10 --repeat 3

# Hotspot profiler
python scripts/profile_backtest_hotspots.py --mode simulation --start 2025-09-12 --stop 2025-11-12
```

Raw timings: `docs/bench_multi_year_results.json`, `docs/bench_pandas_vs_polars_years.json`.
