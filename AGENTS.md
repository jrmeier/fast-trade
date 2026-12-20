# Repository Guidelines

## Project Structure & Module Organization
- fast_trade/: core library (backtesting engine, indicators, CLI)
  - run_backtest.py, build_data_frame.py, build_summary.py, finta.py
  - cli.py (entrypoint `ft`), archive/ (data download/update helpers)
- test/: pytest suite (`test_*.py`)
- ft_archive/backtests/: optional output when using `ft backtest --save`
- example_backtest.yml, strategy.yml: reference strategies
- pyproject.toml: packaging, deps, and console script
- the virtual env is literally `venv/` use `source venv/bin/activate`

## Build, Test, and Development Commands
- Setup (editable): `python -m venv venv && source venv/bin/activate && pip install -e ".[dev]"`
- Run tests: `pytest` (or `python -m pytest`)
- Coverage: `coverage run -m pytest && coverage report -m`
- Lint: `flake8` (configured via `.flake8`, max line length 122)
- CLI help: `ft -h`
- Quick run: `ft backtest ./strategy.yml [--save] [--plot]`
- Download data: `ft download BTCUSDT binanceus --start 2024-12-01 --end 2025-01-01`
- HMM screen: `ft screen hmm hmm_screen_example.yml` (see `docs/RELEASE.md` before tagging)

## Agent Usage Notes
- Dataframes are Polars (`pl.DataFrame` with a `date` column); do not introduce pandas.
- Prefer YAML for strategies and configs (`.yml/.yaml`). JSON is deprecated in examples.
- Use `ft backtests list` / `ft backtests show --index N` for browsing saved runs.
- Use `ft evolve evolver_example.yml` for GA runs (config is YAML).
- Use `ft screen hmm` for multi-asset HMM forecast screening (archive-first or `--live`).
- MCP server (`python -m fast_trade.mcp_server`) exposes a dedicated tool for every `ft` CLI command; see `docs/FEATURES.md`.

## Coding Style & Naming Conventions
- Python 3.11+; supported and tested on 3.11–3.13. Python 3.14 is experimental (`hmmlearn` requires a source build).
- 4‑space indentation; prefer type hints where practical.
- Use snake_case for modules/functions/variables; CapWords for classes.
- Keep functions small and fast; avoid unnecessary allocations in hot paths.
- Lint with `flake8` (line length 122; excludes build/dist/test per `.flake8`).
- Public API lives under `fast_trade/`; avoid breaking changes without discussion.

## Testing Guidelines
- Framework: `pytest`; place unit tests in `test/` as `test_*.py`.
- Aim for focused, deterministic tests (no network calls). Use small CSV/fixtures.
- Cover new logic in `run_backtest.py`, `build_summary.py`, and helpers.
- Validate strategies with `validate_backtest` where relevant.
- Measure coverage with `coverage`; source is configured to `./fast_trade` in `.coveragerc`.

## Commit & Pull Request Guidelines
- Commits: short, imperative summaries (e.g., "fix archive update"); keep changes scoped.
- Reference issues (e.g., `#123`) when applicable; include rationale in the body.
- PRs must include: clear description, before/after behavior, test coverage, and docs/README updates when user‑facing.
- Ensure `pytest`, `flake8`, and coverage run clean locally before requesting review.

## Security & Configuration Tips
- Do not commit real secrets; use a local `.env` only for development. No API keys are required for archive downloads.
- Archive path defaults to `./ft_archive` when using the CLI; prefer this in examples.

## Offline Evals, Verification Harness & Agent Guardrails
- **Offline Eval Suite (`evals/`):** Run `./scripts/eval-offline.sh` or `make eval` (or `pytest evals/`).
  - Covers golden strategy backtest fixtures (`evals/golden_expected.json`), multi-indicator causality/lookahead checks, repeated-run and Numba-vs-Python callback determinism, edge-case stress tests (empty, short, constant, zero-trade, nulls/NaNs, high volatility + trailing stop), Polars-only invariant, and a 10k-bar performance gate.
  - Emits machine-readable scorecard to `.cache/evals/offline-scorecard.json`.
- **Closed-Loop Verification Harness:** Run `./scripts/verify.sh` or `make verify` before opening any PR or handing off work.
  - Runs hygiene/secret scan + Polars-only check, `flake8`, `pytest test/`, `python -m evals.runner`, and `pytest evals/`, writing `.cache/verify/report.json`.
  - **Hard rule:** Do not open a PR or claim completion until `./scripts/verify.sh` is 100% green.
- **Role Separation & Governance Rules:**
  - `.cursor/rules/three-role-workflow.mdc` — Spec/Eval Writer -> Builder -> Adversarial Reviewer (bar alignment, lookahead leakage, Polars null/NaN gotchas, Numba/Python parity, metric drift).
  - `.cursor/rules/agent-governance.mdc` — Deterministic seeded fixtures, zero network calls or live credentials in tests/evals, worktree isolation, and human approval gates for breaking API, metric, or golden-baseline changes.
