This is the recovered FT backend evolution engine from
`ft/apps/backend/ftc/fast_trade/ml/evolution`, adapted to Polars. It preserves
EvolverMax's categorical and structural genes, selection, population refresh,
local search, and chronological 70/30 evaluation. Its scores are legacy research
scores; the 30% segment participates in selection through the original penalty.

`compat.py` maps legacy dates, ATR stop lines, arithmetic take-profit rules, and
inequality comparisons to the current backtester. It uses this repository's
indicator and summary implementations. No pandas or backend service is required.

Run from the repository root:

    venv/bin/python scripts/run_evolver_max.py --output "$(ft archive-path)/reports/evolvermax/RUN_NAME"

The recovered `research/campaigns/EvolverMax.json` config uses a persistent pool of 16 spawned worker
processes. Numerical libraries use one internal thread each. Each worker reads
the local candle file once and caches frames by frequency. Population evaluations
retain the original scoring, chronological split, penalty, and diversity bonus.

Local refinement uses parallel batches of coordinate proposals instead of serial
Nelder–Mead, with a budget of 128 evaluations per improvement. Refined candidates
use the population objective and their measured scores are saved with their
genomes. Generation history records population and local-search durations.

Outputs include the frozen config, generation
winners, progress payload, and final result. Saved winners are not restart
checkpoints. `--smoke` runs one small generation. `--workers N` overrides the
process count. `--seed-winner PATH/best.json` seeds a new run from a previous
winner and records its provenance; this starts a new population rather than
resuming the old one.
