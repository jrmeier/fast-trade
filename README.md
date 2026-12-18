# Fast Trade

[![License: AGPL v3](https://img.shields.io/github/license/jrmeier/fast-trade)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/fast-trade.svg?style=flat-square)](https://pypi.org/project/fast-trade/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Python application](https://github.com/jrmeier/fast-trade/workflows/Python%20application/badge.svg)](https://github.com/jrmeier/fast-trade/actions)

Fast Trade is a quantitative research platform for testing trading ideas, with a focus on **long positions and swing trades**. Its Polars backtesting engine lets you compare strategies quickly using local market data. The [archive](#archive) downloads candles from Binance, Binance.US, and Coinbase into Parquet files. The engine uses Polars dataframes with a `date` column.

## Research goal

**Which ideas hold up after trading costs, under what market conditions, and how confident can we be in the evidence?**

For example, does buying a breakout and holding for five days beat buy-and-hold after fees and slippage? Would the result hold on other assets or in a period we never used to tune the strategy?

Fast backtests make it cheap to ask those questions. Our [research roadmap](docs/ROADMAP.md) explains how we want to evaluate the answers and decide which ideas merit paper trading.

### Try a swing study

Run the [offline example](docs/SWING_RESEARCH.md) from a development checkout. Generate the synthetic candles once, then compare a fixed rule with a rolling search.

```bash
python scripts/prepare_swing_data.py --demo
ft research study swing_example.yml
ft research run swing_example.yml
ft discover swing_example.yml
ft scan swing_example.yml
ft research list
```

The [seven-asset pullback study](research/findings/pullback.md) shows how a positive average event return can coexist with a losing portfolio.

## Performance

`3.0.0` is Polars-native end-to-end. On BTCUSDT 1m data:

- **~0.43s** for a 1y EMA-cross + RSI backtest (~526k bars)
- vs pandas `2.1.0` on the same 1m strategy: **1.99× / 2.22× / 2.37× / 2.45×** faster at 1y / 2y / 5y / 10y
- **~0.17s** for a 2-month 1m backtest
- FinTA indicator suite **~1.9×** faster than the previous pandas FinTA path
- Standouts: **ATR ~5×**, **WMA ~100×**, **OBV ~3×** vs pandas FinTA; Numba accelerates account sim + SAR/PSAR/KAMA/FRAMA

See `docs/PERFORMANCE.md` for stage breakdowns. Reproduce with
`python scripts/bench_strategy_backtest.py`, `python scripts/bench_multi_year.py`,
and `python scripts/bench_pandas_vs_polars_years.py`.

## MCP Server

I'm using this library and my own closed-source data collection software which has live-streaming data from HyperLiquid, Coinbase, and Binanceus. If you want to try it out with absolutely no garentees, send me an email at fasttrade@jedm.dev or join the Discord [https://discord.gg/Y8ypD3dcgs](https://discord.gg/Y8ypD3dcgs).

Start the local MCP server with `python -m fast_trade.mcp_server`.

Every `ft` CLI command has a dedicated MCP tool (`download`, `assets`, `backtest`, `backtests`, `logs`, `portfolio_*`, `screen_hmm`, etc.). See `docs/FEATURES.md` for the full CLI ↔ MCP matrix. Additional helpers include `list_strategies`, `tail_log`, `fxmacrodata_macro_context`, and structured `hmm_screen` JSON output. Raw passthrough is available via `ft_command` / `ft_command_str`.

## Contributing

If you'd like to add a feature, fix a bug, or something else, please clone the repo and fork it. When you're ready, open a PR into this main repo.

To get started with local dev, clone the repo, set up a virtual env, source it, then install the dev requirements.

```bash
git clone git@github.com:<YOUR GIT USERNAME>/fast-trade.git
cd ./fast-trade
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

To generate testing coverage, install the dev extra first, then run:

```bash
coverage run -m pytest
coverage report -m
```

## Install

Requires Python 3.11 or newer. Python 3.11–3.13 are supported and tested. Python 3.14 is experimental because `hmmlearn` requires a source build; it is not yet part of the supported test matrix.

```bash
pip install fast-trade
```

See `docs/GETTING_STARTED.md` for the fastest end-to-end setup and first-run guide.

## Usage

After [generating the synthetic candles](#try-a-swing-study), run a moving-average strategy directly on a Polars frame. This example uses the backtest engine. The swing study above uses its own portfolio and execution assumptions.

```python
import polars as pl
from fast_trade import run_backtest, validate_backtest
from fast_trade.paths import archive_root

candles = pl.read_parquet(archive_root() / "swing-demo/BTC.parquet")
strategy = {
    "freq": "1D",
    "base_balance": 1000,
    "datapoints": [
        {"name": "fast", "transformer": "sma", "args": [30]},
        {"name": "slow", "transformer": "sma", "args": [90]},
    ],
    "enter": [["fast", ">", "slow"]],
    "exit": [["fast", "<", "slow"]],
    "exit_on_end": True,
}
validation = validate_backtest(strategy)
if validation["has_error"]:
    raise ValueError(validation)
result = run_backtest(strategy, df=candles)
print(result["summary"]["return_perc"])
print(result["trade_df"].head())
```

For an archive-backed strategy, see [strategy.yml](strategy.yml) and the [first-run guide](docs/GETTING_STARTED.md#first-run). Without a supplied dataframe, the engine reads candles for the configured symbol, exchange and date range.

## CLI

You can also use the package from the command line. Each command's specific help feature can be viewed by running `ft <command> --help`.

List the commands and their help.
`ft --help`

### Local storage

Throughout the docs, `archive://` denotes a path inside the user archive. Swing YAML accepts this prefix in asset paths. In a shell, use `"$(ft archive-path)/..."`.

Run `ft archive-path` to print the active data directory. Fast Trade saves downloads, backtests, research tables, models and portfolio logs in your OS user data directory. On Linux the default is `~/.local/share/fast-trade` or `$XDG_DATA_HOME/fast-trade`. Set `ARCHIVE_PATH` before starting the CLI or MCP server to choose another location. Explicit output paths still take precedence.

For an older checkout, stop active writers and copy the contents of `ft_archive/` into an empty user archive before resuming. Keep the originals until you verify the copy. Reproduction checks still require the original input paths, data and source versions. The application never silently merges or deletes old runs.

### Basic usage

This will download the last month of data for BTCUSD from binance.us and store it in your user archive.

`ft download BTCUSD binanceus`

This will backtest a file with a strategy. By default, it will only show a summary of the backtest. Add `--save` to write the run under `backtests/` in the user archive. Use `--all` to also persist the dataframe and trade log as parquet.

`ft backtest ./strategy.yml`

You can validate a backtest before you run it. This doesn't help with the data, but does help with the logic.
`ft validate strategy.yml`

### Backtest Modifiers

Modifying the `freq`

`ft backtest ./strategy.yml --mods freq --mods 1H`

Modifying the `freq` and the `trailing_stop_loss`

`ft backtest ./strategy.yml --mods freq --mods 1H --mods trailing_stop_loss --mods .05`

Saving a test result
`--save` creates a timestamped directory under `backtests/` in the user archive with the strategy summary and a plot. `--all` also writes `dataframe.parquet` and `trade_log.parquet`.
`ft backtest ./strategy.yml --save`

### Archive
You can download data directly from the CoinbaseAPI and BinanceAPI without registering for an API key.

Get a list of assets available for download from the given exchange. Defaults to local archive symbols.

`ft assets --exchange EXCHANGE`

Download a single asset from the given exchange. Defaults to binanceus.
`ft download SYMBOL EXCHANGE`

Download the last 30 days of BTCUSDT from binance.us
`ft download BTCUSDT binanceus`

`ft download SYMBOL EXCHANGE --start START_DATE --end END_DATE`

Update the archive. Brings the archive up to date with the latest data for each symbol.

```ft update_archive```

This updates all the existing items in the archive, downloading the latest data for each symbol.

## Browse saved backtests

```bash
ft backtests list
ft backtests show --index 1
ft logs --name demo --tail 200
```

### Persistent logs

Portfolio activity is persisted as JSONL so it can be tailed with `ft logs` or consumed by external tools.

- Portfolio: `archive://portfolio/<NAME>/portfolio.jsonl`

## Changelog

See `docs/CHANGELOG.md`.

## Release Notes

Version `3.0.0` is a **breaking** release: the library requires Python 3.11+ and is Polars-native end-to-end. `run_backtest`, archive loaders, FinTA, and summaries accept/return `polars.DataFrame` with an explicit `date` column. pandas is no longer a dependency. Strategy YAML/dict inputs are unchanged.

Prior `2.1.0` work (FXMacroData, HMM screener, MCP coverage, terminal UI removal) remains. See `docs/CHANGELOG.md` for the full change list and `docs/RELEASE.md` for the release checklist.

## Machine Learning

Fast Trade includes optional ML utilities for optimization and regime detection.

### Genetic Algorithm (Evolver)

Use PyGAD to optimize the parameters of a backtest strategy. The example needs BTCUSDT candles from Binance.US for November and December 2024, including warmup data. Winners are saved under `archive://ml/`. Evaluate the chosen parameters on separate data before drawing conclusions.

For rolling selection across daily swing rules, use [`ft discover`](docs/SWING_RESEARCH.md#choosing-a-search-method). Its genetic search uses a separate implementation.

```bash
ft download BTCUSDT binanceus --start 2024-10-25 --end 2025-01-02
ft evolve evolver_example.yml
```

Key fields in `evolver_example.yml`:
- `strategy` or `strategy_path` — base strategy
- `genes` — list of tunable parameters
- `settings` — population size, generations, mutation rates, etc.
- `fitness` — metrics to optimize

### Regime Model

Train a regime model:

```bash
ft regime_train regime_example.yml data.csv
```

Apply a trained model:

```bash
ft regime_apply "$(ft archive-path)/regime_model.pkl" data.csv
```

See `regime_example.yml` for expected config structure.

### HMM Screener

Rank symbols with a Gaussian HMM + Monte Carlo forecast screen via `ft screen hmm`.

```bash
# Archive-first (download candles first)
ft download BTC-USD coinbase --start 2024-01-01
ft download ETH-USD coinbase --start 2024-01-01
ft screen hmm hmm_screen_example.yml

# Or live Coinbase / Hyperliquid fetch
ft screen hmm --exchange coinbase --symbol BTC-USD --symbol ETH-USD --live
ft screen hmm --exchange hyperliquid --symbol BTC --live --json-out "$(ft archive-path)/screens/hl.json"
```

See `hmm_screen_example.yml` for filters, horizons, and output paths. Agents can call the MCP tool `hmm_screen`.


## Testing

Install dev dependencies first:

```bash
pip install -e ".[dev]"
python -m pytest
flake8
```

## Coverage

```bash
coverage run -m pytest
coverage report -m
```

## FXMacroData macro context

`FXMacroDataClient` uses the canonical `https://api.fxmacrodata.com/v1/` API host.
Set `FXMACRODATA_API_KEY` (or `FXMD_API_KEY`) to access protected data, or pass
`api_key` directly when creating the client. `build_macro_context("EUR", "USD")`
returns the pair's catalogue, filtered release calendars and announcements, and FX data.
The same helper is available to agents as the MCP tool `fxmacrodata_macro_context`.

## Output

`run_backtest` returns a dictionary. See [metric definitions](docs/METRICS.md) for formulas and units.

| Key | Contents |
|---|---|
| `summary` | Performance metrics such as `return_perc` and `sharpe_ratio` |
| `df` | Polars frame with dates, prices, indicators and simulation state |
| `trade_df` | Polars frame of trading events |
| `backtest` | Strategy configuration used for the run |

## Backtest

Define indicators in `datapoints` and refer to them by name in the entry and exit conditions. See the [Python example](#usage) for a complete strategy.

### Backtest Requirements

- name:
  - string, optional
  - default: `None`
  - description: a string for quick reference of the backtest
- freq:
  - string, optional
  - default: `"1Min"`
  - description: a charting period string. allowed values are "Min" (minute), "T" (minute), "D" (day),"H" (hour)
  - Ex.
    - "1Min" is 1 minute
    - "2H" is 2 hours
    - "5D" is 5 days
- `start` and `stop` are optional. Use ISO dates, timestamps such as `2020-06-01 12:30:00`, or Unix timestamps in seconds or milliseconds. A date-only stop includes the entire day.

- base_balance: float or int
  - optional
  - default: 1000
  - description: The starting balance of trade account. Usually $ or "base" coins for cryptocurrencies.

- comission: float
  - optional
  - default: 0.0
  - description: The "trading fee" per trade. This is subtracted per trade.

- enter: list,
  - required
  - default: `None`
  - description: a list of [Logic](#logic-conditions)'s with instructions to compare the data on each tick. EVERY logic item must return True to ENTER the  trade.

- any_enter: list,
  - optional
  - default: `None`
  - description: a list of [Logic](#logic-conditions)'s with instructions to compare the data on each tick. ANY LOGIC ITEM can return True to ENTER the trade.

- exit: list
  - required
  - default: `None`
  - description: a list of [Logic](#logic-conditions)'s with instructions to compare the data on each tick. EVERY LOGIC ITEM must return True to EXIT the trade.

- any_exit: list
  - optional
  - default: `None`
  - description: a list of [Logic](#logic-conditions)'s with instructions to compare the data on each tick. ANY LOGIC ITEM can return True to EXIT the trade.

- datapoints: list
  - optional
  - default: `None`
  - description: This describes how to create the datapoints. Each individual transformer has name that can be referenced in either the `enter` or `exit` logizs. For more information, see ([Datapoints](#datapoints))

- trailing_stop_loss: float
  - optional
  - default `0`
  - description: This sets a trailing stop loss, so the trade will exit immediately, without considering any other action. It is the percentage ot follow for example, to set a stop loss of 5%, set `0.05`

- rules: list
  - optional
  - default: `None`
  - description: This is a list of rules to filter out backtests that didnt perform well. See [Rules](#rules) for more information.

### Logic conditions

Each `logic` is contains a single `if` statement. The two variables are the first and last item in the list, with the operator to compare them `>`, `<`, `=`, `>=`, or `<=`.

To think of this easily, just say it out loud.
Ex.

If the close (closing price) at X time is greater than the "short_sma" (custom datapoint), then return True, else return False.

```python
[
  "close", # datapoint or column in provided data
  ">", # operator for comparisson
  "sma_short" # datapoint or column in provided data
]
```
If true, thats an enter signal, if false, thats an exit signal.

Valid datapoints:

- open
- high
- low
- close
- volume
- any [datapoint](#datapoints) (see [LogicExample1](#logicexample1))
- any additional columns in your data file or your dataframe (see [LogicExample2](#logicexample2))

#### LogicExample1

```python
    [
      "close", # valid datapoint, always provided
      ">", # logic to use to compare
      "short" # valid custom datapoint, defined in datapoints
    ]
```

#### LogicExample2

```python
    [
      "rsi", # valid custom datapoint, should be defined in datapoints
      "<", # logic to use to compare
      70 # integer, float, or string 
    ]
```

#### Logic Lookbacks

Logic lookbacks allow you to confirm a signal by checking the last N periods.

```python
    [
      "rsi", # valid custom datapoint, should be defined in datapoints
      ">", # logic to use to compare
      30, # integer, float, or string
      2 # optional, default 0, LogicalLookback number of periods to confirm this signal
    ]
```

### Datapoints

Datapoints are user defined technical indicators. You can select a defined [transformer](#transformers-technical-indicators) function to apply the technical analysis. They can reference data and calculate the new values to be referenced inside of any of the logics.

- name:
  - string, required
  - description: a string for quick reference of the datapoint
- transformer:
  - string, required
  - description: a string of the transformer function to use
- args:
  - list, required
  - description: a list of arguments to pass to the transformer function
- freq:
  - string, optional
  - description: a string of the frequency to sample the data at, default is the freq in the backtest

Simple SMA example

```python
      {
         "name": "sma_short", # transformer name
         "transformer": "sma", # technical analysis function to be used
         "args": [20], # arguments to pass to the function, for multiple args, add a "," behind each
         "freq": "1Min" # optional, default is the freq in the backtest
      }
```

## Transformers (Technical Indicators)

See [docs/TRANSFORMER_README.md](docs/TRANSFORMER_README.md) for a list of supported indicators. For the most details, see the actual implementation in [fast_trade/finta.py](fast_trade/finta.py).

Note:
  
If a transfomer function returns multiple series, fast-trade will name concate the name of the series with the name of the transfomer function and whatever the returned name is It will be lowercased and maybe not what you expect. See the specific transformer for more details in[./fast_trade/finta.py](fast_trade/finta.py).

Example:

The `bbands` function returns three series, one for the upper band and one for the lower band. The name of the series will be `bbands_bb_upper`,`bbands_bb_middle`, and `bbands_bb_lower`.

`bbands` returns 3 columns `bb_upper`, `bb_middle`, and `bb_lower` so the series to reference in the logic will be `{transformer_name}_bbands_bb_upper`, `{transformer_name}_bbands_bb_middle`, and `{transformer_name}_bbands_bb_lower`.

## Rules

Rules filter backtests using metrics from the [summary](docs/METRICS.md).

Rules can use dotted notation to access nested dictionaries.

Example:

```python
[
  ["sharpe_ratio", ">", 0.5],
  ["win_perc", ">", 0.5],
  ["loss_perc", "<", 0.5],
  ["trade_streaks.avg_win_streak", ">", 2]
]
```

## Supported Indicators

See [finta/README.md](docs/FINTA_README.md) for a list of supported indicators.
