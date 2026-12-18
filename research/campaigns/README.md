# Historical campaign configurations

These files preserve earlier experiments, including the original search budgets, observation windows and deadlines. Start with the [offline swing workflow](../../docs/SWING_RESEARCH.md) for an example that works on a fresh checkout.

Run historical scripts from the repository root. Relative paths in these configurations refer to that directory. Historical protocols may reference earlier inputs under `reports/` and `ft_archive/`. Update those input paths in a copy when using a different archive. Default script outputs now go under the directory printed by `ft archive-path`. Only load pickle files you created or independently trust. Some campaigns specify expired deadlines or large compute budgets. For a new experiment, copy the protocol, review its inputs and limits, and choose a new output directory.

| Protocol | Additional inputs |
|---|---|
| Daily forecasts, flow events, weekly campaigns and ticket capacity | Archived caches, dated snapshots and prior run outputs described in the [daily research notes](../../docs/DAILY_FORECAST_RESEARCH.md) |
| Exotic search, HMM hypothesis, regime router and PyGAD | Earlier price banks, candidate sets or prior results described in the [benchmarks](../../docs/PERFORMANCE.md) |
| EvolverMax | [Legacy optimizer](../../fast_trade/ml/legacy_evolution/README.md) and a compatible candle archive. The original JSON format is retained for this runner. |
| Adaptive overnight | Seven daily Parquet files matching the [input hashes](../findings/pullback_inputs.yml). Preparation and evaluation write local artifacts only. |

Use `pip install -e ".[dev]"` for these runners and their tests. The frozen genetic searches check for PyGAD 3.8.1 to preserve their search and checkpoint behavior. Ordinary library installs retain the broader PyGAD version range.

## Local data preparation

With matching snapshots available, prepare the adaptive inputs and freeze the plan without starting the search.

```bash
python scripts/run_adaptive_campaign.py prepare-data --out "$(ft archive-path)/reports/adaptive_new" \
  --inputs "$(ft archive-path)/daily" --fingerprints research/findings/pullback_inputs.yml
python scripts/run_adaptive_campaign.py freeze --out "$(ft archive-path)/reports/adaptive_new" \
  --config research/campaigns/adaptive_overnight_example.yml
```

For native context qualification, pass the historical export directory with `--exports`, the plan with `--plan`, and a new directory with `--out`. Supply `--native PATH` to include local October 12–20, 2026 packs under `market_context/` and `instrument_metadata/`. Each daily partition must have a matching `_DONE.json`. Repeat `--writer-file PATH` to pin additional producer sources. The qualifier performs no remote fetch. Use the resulting directory as `--qualification PATH` when freezing the native risk forecast.
