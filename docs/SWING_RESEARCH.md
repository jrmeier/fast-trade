# Testing a swing trading hypothesis

Start with one question. Does buying an oversold pullback in an uptrend improve risk-adjusted performance over an equal-weight portfolio? [The first seven-asset study](../research/findings/pullback.md) found that it did poorly, even though the average seven-day event return was positive.

## Try the workflow offline

From a development checkout with the environment installed, run the following commands. The generator writes **synthetic data** once and refuses to overwrite files. Reuse those files on subsequent runs.

```bash
source venv/bin/activate
python scripts/prepare_swing_data.py --demo
ft research study swing_example.yml
ft research run swing_example.yml
ft discover swing_example.yml --trials 12
ft scan swing_example.yml
ft research list
```

Each result includes an ID. In a new archive the fixed rule is 2 and the discovery run is 3. Substitute the IDs from your own list.

```bash
ft research compare 2 3
ft research show 3 --table folds
ft research show 3 --table trials --limit 10
ft research show 3 --table sensitivity
ft research show 3 --table trades
ft research show 3 --table equity
ft research reproduce 3
ft research search --asset BTC --family pullback
ft research leaderboard --metric excess_return
ft research failures
```

## Use real data

Copy [swing_example.yml](../swing_example.yml), change the name and hypothesis, and map symbols to local Parquet files relative to the YAML. Paths starting with `archive://` are relative to the user archive. The preparation helper writes to `daily/` or `swing-demo/` there unless you pass `--output`. Supply one **completed** UTC day per row with `date`, `open`, `high`, `low`, `close` and `volume`. Prices and daily volume must be finite and positive. The runner checks price bounds and dense calendars and evaluates the common intersection. It never fills gaps. Verify instrument identity, source quality and the last completed date separately. Schema checks cannot detect every synthetic or stale bar.

To aggregate local one-minute data first, use complete UTC days with matching coverage. The helper also accepts daily data.

```bash
python scripts/prepare_swing_data.py \
  BTC="$(ft archive-path)/coinbase/BTC-USD.parquet" ETH="$(ft archive-path)/coinbase/ETH-USD.parquet"
```

## Define an experiment

The fixed `rule` drives run, study and scan. Only discovery varies the keys in `grid`. Periods are days and fractional costs apply on each side. Choose a cash amount with `capital`, a random `seed`, and explicit `fee` and `slippage` scenarios. Example costs are assumptions. Freeze these choices before inspecting evaluation results.

| Family | Decision at the daily close |
|---|---|
| pullback | Cutler RSI over `lookback` below `threshold` and close above the `trend`-day simple average |
| reversion | Same RSI condition without the trend filter |
| breakout | Close above the prior `lookback` highs |
| compression | Breakout after the shorter average fractional range fell below the longer one |
| momentum | Positive trailing return |
| rotation | Strongest positive trailing return across the panel |
| cross_asset | Momentum while the alphabetically first asset is above its trend average |
| ridge | Highest pooled monthly ridge prediction above `threshold` percentage points of net return |

Use `confirm` to require a second technical family on the same close. It shares the primary parameters and defaults to `none`. Ridge uses fixed momentum, volatility and peer features, with training labels that matured before each fit month. Set its threshold deliberately, for example 0.5 for a predicted half percent. Unavailable forecasts produce no signal.

### Choosing a search method

Use `ft discover` for rolling selection of daily rules. Set `method` in the YAML to `grid`, `random`, `genetic` or `bayesian`. To compare genetic and random search, make two copies of [the example](../swing_example.yml) in your user directory. Change only the method and run each with `--trials 8`. Compare the IDs with `ft research compare` and check the trial tables. The example has 12 combinations, so testing all 12 would leave little room to distinguish search methods.

[`ft evolve`](../README.md#genetic-algorithm-evolver) runs PyGAD on a backtest strategy with genes and fitness weights. It uses a different configuration and saves winner YAML separately. It has no built-in checkpoint resume or paired random-search benchmark. The random-entry control in a swing portfolio tests trade timing, a different question from search quality.

### Interpret the reports

- **Study** measures next-open to future-open returns for all events, including simultaneous and overlapping signals. Returns are fractions. Compare the mean against all complete asset-days at that horizon. The paired circular block bootstrap samples whole dates across assets in blocks twice the horizon. Its 95% intervals are descriptive and unadjusted for multiple comparisons. Regimes use trailing 20-day momentum. Event returns ignore portfolio constraints and stops.
- **Run** starts after `training_days` and evaluates a fixed rule. Each fold spans `evaluation_days` opens, so 91 opens give 90 daily returns. Adjacent folds share the boundary price and reset capital. Only complete folds count. Fold means are arithmetic averages. They do not represent a compounded track record.
- **Discovery** chooses the highest training Sharpe among candidates meeting `min_trades`, then evaluates on the next fold. It holds cash if none qualify. The trial budget applies per fold. Genetic and Bayesian searches start with four random candidates and use a bounded candidate pool. The sensitivity table summarizes training results only. Review the number of trials, adjacent parameter values, drawdowns and performance across periods before reserving a fresh sample.
- **Portfolio accounting** funds one long position at a time using available cash. Simultaneous signals resolve alphabetically. Enter at the next open, exit after `horizon` days or on the final fold open. An optional `stop_loss` fraction triggers on a close relative to the slipped entry price and fills at the next open. Gaps can exceed the stop. Sales can fund an immediate new entry. Equity uses opens. Sharpe includes idle days, assumes zero cash yield, annualizes with 365 days and returns zero for effectively constant returns. Metrics ending in `_pct` use percentage points.
- **Benchmarks** buy equal initial dollar allocations and hold through each fold after costs. The seeded random control reshuffles realized instruments, durations and idle gaps. It is a retrospective diagnostic. The leaderboard can mix unrelated experiments, so use compare before drawing conclusions.
- **Scan** ranks qualifying assets at the last common close by trailing return, and shows historical event evidence for each. The rank is separate from the portfolio tie break. An empty list is valid. Check the date before interpreting any scan.

## Storage and recurring jobs

The index lives at `research/runs.sqlite3` with Parquet tables beside it, inside the [user archive](../README.md#local-storage). Print that location with `ft archive-path`. Keep this directory private. Runs include resolved paths, the specification, source and input hashes, Git revision when available, and numerical library versions. Reproduction checks the current files and compares the new summary and tables. Retain the original inputs and environment. The index does not copy market data. Missing configuration or files can fail before a run ID exists. Execution failures after registration appear in `failures`. Negative research outcomes remain completed runs.

For a daily job, update the underlying completed bars first. Invoke `ft research refresh swing_example.yml --mode scan` once per update from an existing scheduler, or use MCP `research_refresh`. Unchanged completed inputs return the existing ID. Avoid simultaneous invocations for the same experiment. The command installs no schedule, contacts no exchange and submits no orders.

MCP exposes each subcommand with a `research_` prefix, including `research_discover` and `research_scan`. The top-level CLI shortcuts `ft discover` and `ft scan` run those same operations.
