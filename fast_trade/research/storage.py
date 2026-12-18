"""Local experiment index with immutable terminal records and verified Parquet tables."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

import polars as pl


def _encode(value: dict) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _record(row: sqlite3.Row) -> dict:
    result = dict(row)
    for key in ("config", "fingerprints", "summary", "artifacts"):
        if result[key] is not None:
            result[key] = json.loads(result[key])
    return result


def _validate_name(name: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,127}", name):
        raise ValueError(f"Invalid table name {name!r}")


class Store:
    """Store JSON metadata in SQLite and publish a run's tables in one transaction.

    Each operation owns its connection. Interrupted writers may leave unindexed
    files, but readers only see tables referenced by a committed manifest.
    """

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._db = self.root / "runs.sqlite3"
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'running',
                    config TEXT NOT NULL,
                    fingerprints TEXT NOT NULL,
                    summary TEXT,
                    error TEXT,
                    artifacts TEXT NOT NULL DEFAULT '{}'
                )
            """)

    @contextmanager
    def _connect(self):
        if self._db.is_symlink():
            raise ValueError("Unsafe database path")
        with closing(sqlite3.connect(self._db, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def start(self, config: dict, fingerprints: dict) -> int:
        with self._connect() as db:
            return db.execute(
                "INSERT INTO runs(config, fingerprints) VALUES (?, ?)",
                (_encode(config), _encode(fingerprints)),
            ).lastrowid

    def show(self, run_id: int) -> dict:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run {run_id}")
        return _record(row)

    def list(self, query: str = "", status: str = "") -> list[dict]:
        """Match a literal substring in the serialized configuration, newest first."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT * FROM runs
                WHERE instr(lower(config), lower(?)) AND (? = '' OR status = ?)
                ORDER BY id DESC
            """, (query, status, status)).fetchall()
        return [_record(row) for row in rows]

    def _terminate(self, run_id: int, status: str, summary: str | None, error: str | None, artifacts: dict):
        with self._connect() as db:
            updated = db.execute("""
                UPDATE runs SET status = ?, summary = ?, error = ?, artifacts = ?
                WHERE id = ? AND status = 'running'
            """, (status, summary, error, _encode(artifacts), run_id))
            if not updated.rowcount:
                if db.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                    raise KeyError(f"Unknown run {run_id}")
                raise ValueError(f"Run {run_id} is already terminal")

    def fail(self, run_id: int, error: str) -> None:
        self._terminate(run_id, "failed", None, error, {})

    def finish(self, run_id: int, summary: dict, tables: dict[str, pl.DataFrame]) -> None:
        """Write private files before competing for the terminal state."""
        encoded = _encode(summary)
        artifacts = {}
        created = []
        try:
            for name, frame in tables.items():
                _validate_name(name)
                path = self.root / f"{uuid4().hex}.parquet"
                with path.open("x+b") as stream:
                    created.append(path)
                    frame.write_parquet(stream)
                    stream.seek(0)
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                artifacts[name] = {"file": path.name, "sha256": digest}
            self._terminate(run_id, "completed", encoded, None, artifacts)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise

    def table(self, run_id: int, name: str) -> pl.DataFrame:
        _validate_name(name)
        artifact = self.show(run_id)["artifacts"][name]
        filename = artifact["file"]
        if not re.fullmatch(r"[0-9a-f]{32}\.parquet", filename):
            raise ValueError("Unsafe artifact filename")
        path = self.root / filename
        if path.is_symlink():
            raise ValueError("Unsafe artifact path")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
            raise ValueError(f"SHA-256 mismatch for run {run_id} table {name}")
        return pl.read_parquet(data)
