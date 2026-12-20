#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -x "$ROOT_DIR/venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/venv/bin/python"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p .cache/verify

"$PYTHON_BIN" - "$ROOT_DIR" "$PYTHON_BIN" <<'PY'
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

root = Path(sys.argv[1]).resolve()
python_bin = sys.argv[2]
report_path = root / ".cache" / "verify" / "report.json"
scorecard_path = root / ".cache" / "evals" / "offline-scorecard.json"

SECRET_PATTERNS = [
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9_]{36,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
]
SCAN_EXTS = {".py", ".yml", ".yaml", ".sh", ".toml", ".md", ".mdc", ".json"}
SKIP_DIRS = {".git", ".cache", "venv", ".venv", "__pycache__", "build", "dist", "ft_archive"}


def run_hygiene() -> tuple[int, str]:
    findings: list[str] = []
    if importlib.util.find_spec("pandas") is not None:
        findings.append("pandas is unexpectedly installed in the verification environment")

    pandas_re = re.compile(r"^\s*(?:import\s+pandas\b|from\s+pandas\b)", re.MULTILINE)
    for folder in (root / "fast_trade", root / "evals"):
        if not folder.exists():
            continue
        for p in folder.rglob("*.py"):
            text = p.read_text(encoding="utf-8", errors="ignore")
            if pandas_re.search(text):
                findings.append(f"pandas import found in {p.relative_to(root)}")

    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file() or p.suffix.lower() not in SCAN_EXTS:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append(f"Potential secret ({label}) in {p.relative_to(root)}")

    if findings:
        return 1, "\n".join(findings)
    return 0, "hygiene clean: no secrets detected, pandas absent, Polars-only invariant holds"


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc.returncode, proc.stdout


gates: list[tuple[str, Any]] = [
    ("hygiene", run_hygiene),
    ("lint_flake8", lambda: run_cmd([python_bin, "-m", "flake8"])),
    ("unit_tests", lambda: run_cmd([python_bin, "-m", "pytest", "test/", "-q"])),
    ("eval_offline", lambda: run_cmd([python_bin, "-m", "evals.runner"])),
    ("eval_pytest", lambda: run_cmd([python_bin, "-m", "pytest", "evals/", "-q"])),
]

suite_t0 = time.perf_counter()
results: list[dict[str, Any]] = []
all_passed = True

print("=" * 72)
print("fast-trade Closed-Loop Verification Harness")
print("=" * 72)

for name, fn in gates:
    t0 = time.perf_counter()
    rc, out = fn()
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = rc == 0
    if not passed:
        all_passed = False
    tail_lines = [ln for ln in out.strip().splitlines()[-8:]] if out.strip() else []
    results.append(
        {
            "gate": name,
            "passed": passed,
            "exit_code": rc,
            "duration_ms": dur_ms,
            "summary_tail": tail_lines,
        }
    )
    mark = "PASS" if passed else "FAIL"
    print(f"  [{mark}] {name:<16} {dur_ms:>9.2f} ms (exit={rc})")
    if not passed:
        print("--- failure output ---")
        print(out)
        print("----------------------")

total_ms = round((time.perf_counter() - suite_t0) * 1000.0, 2)
passed_count = sum(1 for r in results if r["passed"])

eval_summary = None
if scorecard_path.exists():
    try:
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        eval_summary = {
            "status": sc.get("status"),
            "passed": sc.get("passed"),
            "total": sc.get("total"),
            "pass_rate": sc.get("pass_rate"),
            "duration_ms": sc.get("duration_ms"),
        }
    except Exception:
        eval_summary = None

report = {
    "harness": "fast-trade-verify",
    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "status": "PASS" if all_passed else "FAIL",
    "passed_gates": passed_count,
    "total_gates": len(results),
    "duration_ms": total_ms,
    "eval_scorecard_path": str(scorecard_path.relative_to(root)),
    "eval_summary": eval_summary,
    "gates": results,
}

report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

print("-" * 72)
print(f"Overall: {report['status']} ({passed_count}/{len(results)} gates) in {total_ms:.2f} ms")
print(f"Report:  {report_path}")
if eval_summary:
    print(
        f"Evals:   {eval_summary['status']} ({eval_summary['passed']}/{eval_summary['total']} "
        f"in {eval_summary['duration_ms']} ms) -> {scorecard_path}"
    )
print("=" * 72)

raise SystemExit(0 if all_passed else 1)
PY
