# Repository Guidelines

## Orca agents

- **Prefer Orca-managed agents whenever delegation is useful or a skill calls
  for another agent.** Use Orca for research, implementation, independent
  critique, review, testing, and handoffs when available.
- Read [the repository Orca guide](.agents/skills/orca-agents/SKILL.md) before
  launching agents or creating worktrees. It covers CLI discovery, managed
  workspaces, supervised work, and explicit fallbacks.
- Keep routine work with the current agent. Additional agents must have bounded
  responsibilities and must preserve the task's authority and safety limits.
- Do not silently substitute native subagents, raw agent CLI processes, or
  unmanaged worktrees when Orca can do the job.

## Project Structure & Module Organization
- fast_trade/: core library (backtesting engine, indicators, CLI)
  - run_backtest.py, build_data_frame.py, build_summary.py, finta.py
  - research/ (daily swing studies, discovery, scans and local run history)
  - cli.py (entrypoint `ft`), archive/ (data download/update helpers)
- test/: pytest suite (`test_*.py`)
- archive://backtests/: optional output when using `ft backtest --save`
- example_backtest.yml, strategy.yml: reference strategies
- pyproject.toml: packaging, deps, and console script
- the virtual env is literally `venv/` use `source venv/bin/activate`

## Build, Test, and Development Commands
- Setup (editable): `python -m venv venv && source venv/bin/activate && pip install -e ".[dev]"`
- Run tests: `pytest` (or `python -m pytest`)
- Coverage: `coverage run -m pytest && coverage report -m`
- Lint: `flake8` (configured via `.flake8`, max line length 122)
- CLI help: `ft --help`
- Quick run: `ft backtest ./strategy.yml [--save] [--plot]`
- Download data: `ft download BTCUSDT binanceus --start 2025-11-25 --end 2026-01-01`
- HMM screen: `ft screen hmm hmm_screen_example.yml` (see `docs/RELEASE.md` before tagging)

## Agent Usage Notes
- Dataframes are Polars (`pl.DataFrame` with a `date` column); do not introduce pandas.
- Prefer YAML for strategies and configs (`.yml/.yaml`). JSON is deprecated in examples.
- Use `ft backtests list` / `ft backtests show --index N` for browsing saved runs.
- Use `ft evolve evolver_example.yml` for PyGAD runs. For daily walk-forward searches use `ft discover swing_example.yml` after [offline setup](docs/SWING_RESEARCH.md).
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
- Use `ft archive-path` to locate the user archive. Keep generated outputs outside the checkout.
