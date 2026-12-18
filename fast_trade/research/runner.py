"""Archive-only research. Every selection sees only the preceding training window."""

from datetime import datetime, timezone
from functools import lru_cache
from statistics import mean

import polars as pl

from .config import fingerprints, read_panel
from .discovery import scan, search
from .forecast import ranked_signals
from .portfolio import simulate
from .signals import signals, study


def _flags(panel, rule, cfg):
    flags = ranked_signals(panel, rule, cfg) if rule["family"] == "ridge" else signals(panel, rule)
    if rule["confirm"] != "none":
        extra = signals(panel, dict(rule, family=rule["confirm"]))
        return {a: flags[a] & extra[a] for a in panel}
    return flags


def _evaluate(cfg, panel, discover):
    days = next(iter(panel.values()))["date"]
    train, test = cfg["training_days"], cfg["evaluation_days"]
    if len(days) < train + test:
        raise ValueError(f"Need at least {train + test} aligned daily candles")
    grid = {k: cfg["grid"].get(k, [v]) for k, v in cfg["rule"].items()}
    trials, folds, trades, equity = [], [], [], []
    warnings = ["Exploratory history. Repeated searches can overfit. No independent holdout is assumed."]
    if cfg["fee"] == 0 or cfg["slippage"] == 0:
        warnings.append("Zero execution costs may overstate performance.")

    @lru_cache(maxsize=128)
    def cached(key):
        return _flags(panel, dict(key), cfg)

    def backtest(rule, first, last):
        return simulate(panel, cached(tuple(sorted(rule.items()))), rule, first, last,
                        cfg["fee"], cfg["slippage"], cfg["capital"], cfg["seed"] + first)

    # Contiguous open-to-open periods share a boundary price. Close and reset at each boundary.
    for i, start in enumerate(range(train, len(days) - test + 1, test - 1)):
        end = start + test

        def objective(candidate):
            result, _, _ = backtest(candidate, start - train, start)
            eligible = result["trades"] >= cfg["min_trades"]
            trials.append(dict(fold=i, **candidate, **result, eligible=eligible))
            return result["sharpe"] if eligible else -1e9

        rule = dict(sorted(cfg["rule"].items()))
        abstain = False
        if discover:
            ranked = search(grid, cfg["method"], cfg["trials"], cfg["seed"] + i, objective)
            rule, score = max(ranked, key=lambda pair: pair[1])
            abstain = score == -1e9
        if abstain:
            empty = {a: pl.Series([False] * len(days)).to_numpy() for a in panel}
            metrics, fills, marks = simulate(panel, empty, rule, start, end, cfg["fee"], cfg["slippage"],
                                             cfg["capital"], cfg["seed"] + start)
            warnings.append(f"Fold {i} held cash because no rule met the training trade minimum.")
        else:
            metrics, fills, marks = backtest(rule, start, end)
        folds.append(dict(fold=i, start=str(days[start].date()), end=str(days[end - 1].date()),
                          abstain=abstain, **rule, **metrics))
        trades.extend(dict(fold=i, **row) for row in fills)
        equity.extend(dict(fold=i, **row) for row in marks)

    if len(trades) < 30:
        warnings.append("Fewer than 30 evaluated trades.")
    if end < len(days):
        warnings.append(f"Excluded {len(days) - end} trailing days outside complete folds.")
    summary = {f"mean_{k}": mean(f[k] for f in folds) for k in metrics if k != "trades"}
    summary.update(folds=len(folds), trades=len(trades), trials=len(trials), warnings=warnings,
                   start=folds[0]["start"], end=folds[-1]["end"], wins_vs_hold=sum(f["excess_pct"] > 0 for f in folds))
    summary["conclusion"] = ("No trades" if not trades else
                             "Higher mean fold Sharpe than holding" if summary["mean_sharpe"] >
                             summary["mean_buy_hold_sharpe"] else "No mean fold Sharpe improvement over holding")
    tables = {"folds": folds, "trades": trades, "equity": equity, "trials": trials}
    frames = {k: pl.DataFrame(v, infer_schema_length=None) for k, v in tables.items() if v}
    if trials:
        frames["sensitivity"] = frames["trials"].group_by(sorted(grid), maintain_order=True).agg(
            pl.len().alias("training_windows"),
            pl.col("eligible").sum().alias("eligible_windows"),
            pl.col("sharpe").median().alias("median_training_sharpe"),
            pl.col("excess_pct").mean().alias("mean_training_excess_pct"),
        )
    return summary, frames


def execute(store, cfg, mode, parent=None):
    pins = fingerprints(cfg)
    if parent is not None:
        old = store.show(parent)
        if any(pins[k] != old["fingerprints"][k] for k in pins if k != "revision"):
            raise ValueError("Cannot reproduce with changed data, source or runtime")
    record = dict(cfg, mode=mode, parent=parent, created=datetime.now(timezone.utc).isoformat())
    run_id = store.start(record, pins)
    try:
        panel = read_panel(cfg)
        dates = next(iter(panel.values()))["date"]
        tables = {}
        if mode in ("run", "discover"):
            summary, tables = _evaluate(cfg, panel, mode == "discover")
        elif mode == "study":
            flags = _flags(panel, cfg["rule"], cfg)
            rows = study(panel, flags, cfg["horizons"], cfg["fee"], cfg["slippage"], cfg["seed"])
            summary = dict(events=rows)
        elif mode == "scan":
            flags = _flags(panel, cfg["rule"], cfg)
            ideas = scan(panel, flags, cfg["rule"])
            for idea in ideas:
                a = idea["asset"]
                idea["history"] = study({a: panel[a]}, {a: flags[a]}, [cfg["rule"]["horizon"]],
                                        cfg["fee"], cfg["slippage"], cfg["seed"])[0]
            summary = dict(opportunities=ideas, ranking="Trailing close return, not a forecast")
        else:
            raise ValueError(f"Unknown mode {mode}")
        summary.update(first_bar=str(dates[0].date()), last_bar=str(dates[-1].date()), assets=list(panel))
        if pins != fingerprints(cfg):
            raise ValueError("Inputs changed during experiment")
        if parent is not None:
            if old["summary"] != summary or set(old["artifacts"]) != set(tables) or any(
                    not store.table(parent, k).equals(v) for k, v in tables.items()):
                raise ValueError("Reproduction differs from saved results")
        store.finish(run_id, summary, tables)
        return dict(id=run_id, name=cfg["name"], mode=mode, **summary)
    except Exception as exc:
        store.fail(run_id, str(exc))
        raise


def reproduce(store, run_id):
    old = store.show(run_id)
    if old["status"] != "completed":
        raise ValueError("Reproduction requires a completed experiment")
    cfg = {k: v for k, v in old["config"].items() if k not in ("mode", "parent", "created")}
    return execute(store, cfg, old["config"]["mode"], parent=run_id)


def refresh(store, cfg, mode):
    """One scheduled invocation. Skip an unchanged, previously completed experiment."""
    if mode not in ("study", "run", "discover", "scan"):
        raise ValueError("Choose study, run, discover or scan")
    pins = fingerprints(cfg)
    for row in store.list(status="completed"):
        previous = row["config"]
        if previous["mode"] != mode or any(previous.get(k) != v for k, v in cfg.items()):
            continue
        if all(row["fingerprints"].get(k) == v for k, v in pins.items() if k != "revision"):
            return dict(id=row["id"], mode=mode, skipped=True, reason="Unchanged inputs")
    return dict(execute(store, cfg, mode), skipped=False)
