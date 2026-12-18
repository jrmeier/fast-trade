# Documentation

Project documentation lives in this directory.

Library dataframes are Polars (`pl.DataFrame` with a `date` column) as of `3.0.0`. Headline speed: ~0.43s for a full-year 1m backtest — see `PERFORMANCE.md`.

## Long and swing research

- [Run the offline study](SWING_RESEARCH.md) with [synthetic candles](../swing_example.yml).
- [Read the seven-asset findings](../research/findings/pullback.md) and inspect the [hypothesis](../research/hypotheses/pullback.yml).
- [Choose a search method](SWING_RESEARCH.md#choosing-a-search-method) or [optimize a strategy with PyGAD](../README.md#genetic-algorithm-evolver).
- [Locate or migrate local data](../README.md#local-storage).
- [Review the original plan](SWING_RESEARCH_PLAN.md) and [roadmap](ROADMAP.md).

## Core Docs

- `GETTING_STARTED.md` — install, first run, and common CLI workflows
- `PERFORMANCE.md` — speed headlines, FinTA table, strategy stage breakdown
- `ROADMAP.md` — strategic direction and near/medium/long-term priorities
- `CHANGELOG.md` — release history and migration notes
- `RELEASE.md` — release checklist and publish steps
- `CONTRIBUTING.md` — local dev setup and PR expectations
- `METRICS.md` — backtest summary metric definitions
- `FEATURES.md` — CLI ↔ MCP feature matrix

## Reference Docs

- `FINTA_README.md` — Polars-native FinTA indicator fork
- `TRANSFORMER_README.md`
