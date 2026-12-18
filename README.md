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
```

The [historical campaigns](research/campaigns/README.md) preserve earlier protocols and require separate inputs. The [seven-asset pullback study](research/findings/pullback.md) shows how a positive average event return can coexist with a losing portfolio.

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

[strategy.yml](./strategy.yml) for an example strategy. The basic idea is you describe the "datapoints" then compare them in the "logics". The "datapoints" describe the technical analysis functions to run, and the "logics" describe the logic to use to determine when to enter and exit trades.

Example backtest script

```python
from fast_trade import run_backtest, validate_backtest

backtest = {
    "base_balance": 1000, # start with a balance of 1000
    "freq": "5Min", # time period selected on the chard
    "chart_start": "2021-08-30 18:00:00", # when to start the chart
    "chart_stop": "2021-09-06 16:39:00", # when to stop the chart
    "comission": 0.01, # a comission to pay per transaction 
    "datapoints": [ # describes the data to use in the logic
        {
            "args": [ # args are passed to the transformer function
                30
            ],
            "transformer": "sma", # technical analysis function to run
            "name": "sma_short" # reference point for use in logic
        },
        {
            "args": [
                90
            ],
            "transformer": "sma",
            "name": "sma_long"
        },
    ],
    "enter": [
      [
        "close", # field to reference, by default this is any column in the data file. Could also be a float or int
        ">", # operator to compare these to
        "sma_long" # name of datapoint that was prevously defined
      ],
      [
        "close",
        ">",
        "sma_short"
      ]
    ],
    "exit": [
      [
        "close",
        "<",
        "sma_short"
      ]
    ],
    "rules": [["sharpe_ratio", ">", 0.5]], # use rules to filter out backtests that didnt perform well
    "trailing_stop_loss": 0.05, # optional trailing stop loss 
    "exit_on_end": False, # at then end of the backtest, if true, the trade will exit
}
# backtests can also come from urls
# backtest = "https://raw.githubusercontent.com/jrmeier/fast-trade/master/sma_strategy.yml"

# returns a mirror of the object, with errors if any
print(validate_backtest(backtest))

# returns the summary object and the dataframe
result = run_backtest(backtest)

summary = result["summary"]
df = result["df"]
trade_log_df = result["trade_df"]

print(summary)
print(df.head())
```


## CLI

You can also use the package from the command line. Each command's specific help feature can be viewed by running `ft <command> --help`.

List the commands and their help.
`ft --help`

### Local storage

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

`ft backtest ./strategy.yml --mods freq 1H`

Modifying the `freq` and the `trailing_stop_loss`

`ft backtest ./strategy.yml --mods freq 1H trailing_stop_loss .05`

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

Run a GA optimization using a YAML config:

```bash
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

The output is a dictionary. The summary covers the inputs and performance of the model. The `df` is a Polars DataFrame with all simulation data (including a `date` column). The `trade_df` is a subset of `df` with only rows where an event occurred. The `backtest` object is also returned with details of how the backtest was run.

Example output:

```python
{
  "return_perc": 10.093,
  "sharpe_ratio": 0.893,
  "buy_and_hold_perc": 2.086,
  "median_trade_len": 4200.0,
  "mean_trade_len": 7341.7,
  "max_trade_held": 54300.0,
  "min_trade_len": 300.0,
  "total_num_winning_trades": 136.0,
  "total_num_losing_trades": 371.0,
  "avg_win_perc": 0.142,
  "avg_loss_perc": -0.021,
  "best_trade_perc": 0.012,
  "min_trade_perc": -0.0025,
  "median_trade_perc": -0.0001,
  "mean_trade_perc": 0.0002,
  "num_trades": 507,
  "win_perc": 26.824,
  "loss_perc": 73.176,
  "equity_peak": 1127.147,
  "equity_final": 1112.254,
  "max_drawdown": 985.676,
  "total_fees": 26.662,
  "first_tic": "2024-11-27 01:15:00",
  "last_tic": "2025-01-09 03:10:00",
  "total_tics": 12408,
  "perc_missing": 0.0,
  "total_missing": 0,
  "test_duration": 0.302,
  "num_of_enter_signals": 718,
  "num_of_exit_signals": 5564,
  "num_of_hold_signals": 6126,
  "market_adjusted_return": 8.007,
  "position_metrics": {
    "avg_position_size": 0.011,
    "max_position_size": 0.012,
    "avg_position_duration": 18.327,
    "total_commission_impact": 2.397
  },
  "trade_quality": {
    "profit_factor": 2.522,
    "avg_win_loss_ratio": 6.881,
    "largest_winning_trade": 0.012,
    "largest_losing_trade": -0.003
  },
  "market_exposure": {
    "time_in_market_pct": 37.516,
    "avg_trade_duration": 18.327
  },
  "effective_trades": {
    "num_profitable_after_commission": 0,
    "num_unprofitable_after_commission": 507,
    "commission_drag_pct": 2.397
  },
  "drawdown_metrics": {
    "max_drawdown_pct": -11.578,
    "avg_drawdown_pct": -3.07,
    "max_drawdown_duration": 6178.0,
    "avg_drawdown_duration": 137.977,
    "current_drawdown": -1.457
  },
  "risk_metrics": {
    "sortino_ratio": 0.006,
    "calmar_ratio": 0.0,
    "value_at_risk_95": -0.002,
    "annualized_volatility": 0.018,
    "downside_deviation": 0.001
  },
  "trade_streaks": {
    "current_streak": 371,
    "max_win_streak": 1,
    "max_loss_streak": 19,
    "avg_win_streak": 1.0,
    "avg_loss_streak": 2.708
  },
  "time_analysis": {
    "best_day": 0.0,
    "worst_day": 0.0,
    "avg_daily_return": 0.0,
    "daily_return_std": 0.0,
    "profitable_days_pct": 0.0,
    "best_month": 0.0,
    "worst_month": 0.0,
    "avg_monthly_return": 0.0,
    "monthly_return_std": 0.0,
    "profitable_months_pct": 0.0
  },
  "rules": {
    "all": true,
    "any": true,
    "results": [
      true
    ]
  },
  "strategy": {
    "any_enter": [],
    "any_exit": [],
    "freq": "5Min",
    "comission": 0.01,
    "symbol": "BTCUSDT",
    "exchange": "binanceus",
    "datapoints": [
      {
        "args": [
          9
        ],
        "name": "zlema",
        "transformer": "zlema"
      },
      {
        "args": [
          99
        ],
        "name": "zlema_1",
        "transformer": "zlema"
      }
    ],
    "enter": [
      [
        "zlema",
        ">",
        "close",
        4
      ]
    ],
    "exit": [
      [
        "zlema_1",
        "<",
        "close",
        2
      ]
    ],
    "start_date": "2024-11-01",
    "exit_on_end": false,
    "trailing_stop_loss": null,
    "rules": [
      [
        "return_perc",
        ">",
        0.05
      ]
    ],
    "base_balance": 1000,
    "lot_size_perc": 1.0,
    "max_lot_size": 0
  }
}
```

## Backtest

The real goal of this project is to get to the point where these strategies can be generated and tested quickly and then be easily iterated on.

Below is an example of a very simple strategey. Basically, datapoints are used to build a list of datapoints to look at which must all be true to produce an enter or exit status for that tick.

Backtests include all the instructions needed to run the backtest minus the data.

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
- start: string or timestamp
  - optional,
  - default: `""`
  - description: The time string of when to start the backtest with `%Y-%m-%d %H:%M:%S` date format or a timestamp. It will be tested
  - Ex.
    - `"2018-05-01 00:00:00"` May 1st, 2018 at midnight

- stop: sting or timestamp
  - optional
  - default: `""`
  - description: The time string of when to stop the backtest with `%Y-%m-%d %H:%M:%S` date format or a timestamp
  - Ex.
    - `"2020-12-28 00:08:00"` December 28th, 2020 at 8am.
    - `"2020-06-01"`June 6th, 2020
    - `1590969600` (seconds) June 6th, 2020
    - `1590969600000` (milliseconds) June 6th, 2020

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
  - description: a list of [Logic](#LogicDetail)'s with instructions to compare the data on each tick. EVERY logic item must return True to ENTER the  trade.

- any_enter: list,
  - optional
  - default: `None`
  - description: a list of [Logic](#LogicDetail)'s with instructions to compare the data on each tick. ANY LOGIC ITEM can return True to ENTER the trade.

- exit: list
  - required
  - default: `None`
  - description: a list of [Logic](#LogicDetail)'s with instructions to compare the data on each tick. EVERY LOGIC ITEM must return True to EXIT the trade.

- any_exit: list
  - optional
  - default: `None`
  - description: a list of [Logic](#LogicDetail)'s with instructions to compare the data on each tick. ANY LOGIC ITEM can return True to EXIT the trade.

- datapoints: list
  - optional
  - default: `None`
  - description: This describes how to create the datapoints. Each individual transformer has name that can be referenced in either the `enter` or `exit` logizs. For more information, see ([Datapoints](#Datapoints))

- trailing_stop_loss: float
  - optional
  - default `0`
  - description: This sets a trailing stop loss, so the trade will exit immediately, without considering any other action. It is the percentage ot follow for example, to set a stop loss of 5%, set `0.05`

- rules: list
  - optional
  - default: `None`
  - description: This is a list of rules to filter out backtests that didnt perform well. See [Rules](#Rules) for more information.

## Simple Moving Average Cross example

This is an example of a simple moving average cross backtest.

```python
{
    "base_balance": 1000,
    "freq": "5T",
    "chart_start": "2020-08-30 18:00:00",
    "chart_stop": "2020-09-06 16:39:00",
    "comission": 0.01,
    "datapoints": [
        {
            "args": [
                30
            ],
            "transformer": "sma",
            "name": "sma_short"
        },
        {
            "args": [
                90
            ],
            "transformer": "sma",
            "name": "sma_long"
        },
    ],
    "enter": [
      ["close", ">", "sma_long"],
      ["close", ">", "sma_short"]
    ],
    "exit": [["close", "<", "sma_short"]],
    "trailing_stop_loss": 0.05,
    "exit_on_end": False,
}
```

### LogicDetail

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
- any [datapoint](#Datapoints) (see [LogicExample1](#LogicExample1))
- any additional columns in your data file or your dataframe (see [LogicExample2](#LogicExample2))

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

Datapoints are user defined technical indicators. You can select a defined [transformer](##Transformer) function to apply the technical analysis. They can reference data and calculate the new values to be referenced inside of any of the logics.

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

## Transfomers (Technical Indicators)

See [docs/TRANSFORMER_README.md](docs/TRANSFORMER_README.md) for a list of supported indicators. For the most details, see the actual implementation in [fast_trade/finta.py](fast_trade/finta.py).

Note:
  
If a transfomer function returns multiple series, fast-trade will name concate the name of the series with the name of the transfomer function and whatever the returned name is It will be lowercased and maybe not what you expect. See the specific transformer for more details in[./fast_trade/finta.py](fast_trade/finta.py).

Example:

The `bbands` function returns three series, one for the upper band and one for the lower band. The name of the series will be `bbands_bb_upper`,`bbands_bb_middle`, and `bbands_bb_lower`.

`bbands` returns 3 columns `bb_upper`, `bb_middle`, and `bb_lower` so the series to reference in the logic will be `{transformer_name}_bbands_bb_upper`, `{transformer_name}_bbands_bb_middle`, and `{transformer_name}_bbands_bb_lower`.

## Rules

Rules are used to filter out backtests that didnt perform well. They are based on the summary object keys. This is usefuly for quickly filtering out backtests that didnt perform well.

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
