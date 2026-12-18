# Getting Started

`fast-trade` is a backtesting and strategy execution toolkit for market data stored in a local archive. In `3.0.0` it is Polars-native: a full-year BTCUSDT 1m EMA-cross + RSI backtest runs in about **0.43s** on commodity hardware (see `docs/PERFORMANCE.md`).

At a high level, it gives you:

- strategy configs in YAML
- local market data management
- fast Polars-backed backtests with summaries and saved runs
- non-interactive backtest browsing via `ft backtests`
- log tailing via `ft logs`
- a paper portfolio runner
- optional ML tooling for optimization, regime analysis, HMM screening, and a classifier → `ml_signal` example

## What It Is

`fast-trade` is designed around a simple workflow:

1. download or update market data into the user archive
2. define a strategy in YAML
3. validate and run backtests
4. review saved runs with `ft backtests`
5. optionally tail logs with `ft logs` or run a paper portfolio with `ft portfolio`

The project uses Polars dataframes (`pl.DataFrame` with a `date` column) end-to-end, parquet storage for archive data, and a CLI-first interface through `ft`.

## Install

Use Python 3.11 or newer; Python 3.11–3.13 are supported and tested. Python 3.14 is experimental because `hmmlearn` requires a source build and the full test matrix has not validated it.

### Local Development Install

From the repo root:

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

### Package Install

```bash
pip install fast-trade
```

## Try swing research offline

From a development checkout, follow the [offline walkthrough](SWING_RESEARCH.md#try-the-workflow-offline). It generates synthetic candles once and uses [swing_example.yml](../swing_example.yml) to study events, simulate a funded rule, search rolling training windows and scan the latest close. Use `ft research list` for these experiments and `ft backtests list` for saved strategy backtests.

## Basic Concepts

### Archive

The archive is the local data store used by the CLI and backtest engine.

Use `ft archive-path` to see the directory. It defaults to the operating system’s user data location, such as `~/.local/share/fast-trade` on Linux. Set `ARCHIVE_PATH` to override it. See [local storage and migration](../README.md#local-storage).

The archive normally contains these paths.

- `archive://binanceus/*.parquet`
- `archive://coinbase/*.parquet`
- `archive://backtests/<RUN_ID>/`
- `archive://strategies/*.yml`

### Strategy

A strategy is a YAML file that defines:

- market symbol and exchange
- timeframe or frequency
- indicators to compute
- entry and exit rules
- position sizing and optional stop behavior

Example files in the repo:

- `strategy.yml`
- `example_backtest.yml`
- `zma1_strat.yml`

### Backtest

A backtest runs a strategy against historical archive data and returns:

- summary metrics
- processed Polars dataframe (`date` column + OHLCV and indicators)
- trade log Polars dataframe

## First Run

### 1. Check the CLI

```bash
ft --help
```

### 2. Download Data

The bundled `strategy.yml` starts on December 1, 2025 and uses BTCUSDT on Binance.US. Include earlier candles for indicator warmup.

```bash
ft download BTCUSDT binanceus --start 2025-11-25 --end 2026-01-01
```

For a separate Coinbase strategy, match its symbol, exchange and dates to the download.

```bash
ft download BTC-USD coinbase --start 2025-01-01 --end 2025-02-01
```

### 3. Validate a Strategy

```bash
ft validate strategy.yml
```

### 4. Run a Backtest

```bash
ft backtest strategy.yml --save
```

Useful flags:

- `--save` saves the run into `archive://backtests/`
- `--plot` generates a plot
- `--mods key --mods value` overrides strategy fields at runtime

Example:

```bash
ft backtest strategy.yml --save --mods freq --mods 1H --mods trailing_stop_loss --mods 0.02
```

### 5. Browse saved runs

```bash
ft backtests list
ft backtests show --index 1
ft logs --name demo --tail 200
```

## Common Commands

### Data

```bash
ft assets --exchange coinbase
ft download BTC-USD coinbase --start 2025-01-01 --end 2025-02-01
ft update_archive
```

### Backtests

```bash
ft validate strategy.yml
ft backtest strategy.yml
ft backtest strategy.yml --save
ft backtests list
```

### Logs

```bash
ft logs --name demo --tail 200
```

### Paper Portfolio

```bash
ft portfolio start strategy.yml --symbol BTCUSDT --name demo
ft portfolio status demo
ft portfolio stop demo
```

### Machine Learning

See [PyGAD setup](../README.md#genetic-algorithm-evolver) for the example’s separate archive dates. The regime commands require your own OHLCV CSV.

```bash
ft evolve evolver_example.yml
ft regime_train regime_example.yml data.csv
ft regime_apply "$(ft archive-path)/regime_model.pkl" data.csv
```

### HMM Screener

Rank symbols with a Gaussian HMM + Monte Carlo forecast screen via `ft screen hmm`.

Archive-first example:

```bash
ft download BTC-USD coinbase --start 2024-01-01
ft download ETH-USD coinbase --start 2024-01-01
ft screen hmm hmm_screen_example.yml
```

Live fetch example:

```bash
ft screen hmm --exchange coinbase --symbol BTC-USD --symbol ETH-USD --live
ft screen hmm --exchange hyperliquid --symbol BTC --live --json-out "$(ft archive-path)/screens/hl.json"
```

See `hmm_screen_example.yml` for filters, horizons, and output paths. Agents can call the MCP tool `hmm_screen`.

### Classifier signal example

Train a simple sklearn classifier on forward returns, attach an `ml_signal` column, and backtest it with the existing enter/exit engine:

```bash
python examples/ml_classifier_backtest.py --synthetic
python examples/ml_classifier_backtest.py --symbol BTCUSDT --exchange binanceus
python examples/ml_classifier_backtest.py --synthetic --signal-threshold 0.55
```

Helpers live in `fast_trade/ml/classifier.py`. The strategy shape is documented in `examples/ml_classifier_strategy.yml` (uses the `column` datapoint transformer for precomputed signals). Training applies a purge gap of `horizon` bars so holdout metrics stay out-of-sample; strategy `freq` must match the dataframe bar size unless you opt into resampling.

Classifier helpers use Polars frames with an explicit `date` column; pandas is not required. `build_classifier_features` returns `date` plus feature columns. `fit_return_classifier` returns the fit result, usable features with their dates, and a Polars label Series aligned by row. `predict_ml_signal` returns a frame containing `date` and `ml_signal`; `attach_ml_signal` aligns those signals to OHLCV rows by date. `run_classifier_backtest` returns Polars frames in `result.df` and `result.trade_df`.

### Walk-forward comparison

Evaluate rolling, chronological classifier fits against buy-and-hold, RSI and
random exposure using `fast_trade.ml.walk_forward.walk_forward_evaluate`:

```bash
python examples/ml_walk_forward.py --synthetic
python examples/ml_walk_forward.py \
  --datafile examples/research/btc_usd_2025_q1/input.parquet \
  --comission 0.1 --out-dir "$(ft archive-path)/research/btc_q1"
```

Training purges the forward-label horizon before every test window. Signals
execute at the following bar close; every strategy shares the same bars, fees,
starting cash and final exit. Test windows cannot overlap, and inputs must have
regular bars without gaps. Missing feature rows stay flat rather than removing
bars from the market history. Custom TA datapoints must be causal and use the
input frequency.

Outputs include `input.parquet`, `settings.yml`, `folds.csv` and `report.yml` with
a dataset hash and environment versions. Returns are conventional changes from
initial cash, and counts represent completed trades; these differ from the
legacy summary definitions in [METRICS.md](METRICS.md). Each fold resets cash, so
aggregate fold statistics are not a stitched portfolio result. Costs include
commission on both sides, but exclude slippage, spreads and financing.

See the [reproducible BTC-USD benchmark](../examples/research/btc_usd_2025_q1/README.md)
for fixed settings and results. Its classifier does not establish a trading edge.

## Important Files

- `README.md`: top-level project overview
- `docs/CHANGELOG.md`: release notes and major changes
- `docs/RELEASE.md`: release checklist
- `docs/METRICS.md`: summary metric definitions used by backtests
- `docs/FEATURES.md`: CLI ↔ MCP feature matrix
- `hmm_screen_example.yml`: example config for `ft screen hmm`
- `examples/ml_classifier_backtest.py`: classifier → `ml_signal` → backtest demo
- `examples/ml_classifier_strategy.yml`: enter/exit pattern for classifier signals
- `examples/ml_walk_forward.py`: purged walk-forward evaluation and report export

## Tips

- Keep strategies in YAML, not JSON.
- Use `archive://strategies/` as the default strategy location.
- Use `ft backtests list` / `ft backtests show` to inspect runs, `ft logs --name <NAME>` to tail portfolio JSONL logs, and `ft portfolio` for paper trading.
- Upgrading to `3.0.0`: public APIs return Polars frames (not pandas). Strategy YAML is unchanged.
- Upgrading from `2.0.0`: `ft terminal` was removed in `2.1.0`; use the CLI commands above instead.
- Use `python -m pytest` instead of bare `pytest` if you want to guarantee the active environment is used.

## Troubleshooting

### No Saved Backtests

Run:

```bash
ft backtest strategy.yml --save --all
```

### Missing Archive Data

Check the local archive and download a range explicitly:

```bash
ft assets --exchange binanceus
ft download BTCUSDT binanceus --start 2025-11-25 --end 2026-01-01
```

### Need More Detail

Use these docs next:

- `docs/CHANGELOG.md`
- `docs/RELEASE.md`
