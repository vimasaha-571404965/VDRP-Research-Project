"""SQLite persistence layer for VDRP (VDRP_BUILD_SPEC.md section 7.1)."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vdrp.models import EventType, PaperSpec, RunMode

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    paper_hash TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('interactive', 'unattended')),
    status TEXT NOT NULL,
    verdict TEXT,
    human_assisted INTEGER NOT NULL DEFAULT 0 CHECK (human_assisted IN (0, 1)),
    started TEXT NOT NULL,
    finished TEXT
);

CREATE TABLE IF NOT EXISTS specs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    spec_json TEXT NOT NULL,
    version INTEGER NOT NULL,
    UNIQUE(run_id, version)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    cached INTEGER NOT NULL DEFAULT 0 CHECK (cached IN (0, 1)),
    time TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    n INTEGER NOT NULL,
    code TEXT NOT NULL,
    diff TEXT NOT NULL DEFAULT '',
    exit_code INTEGER,
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    metrics_json TEXT,
    duration REAL,
    UNIQUE(run_id, n)
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    type TEXT NOT NULL CHECK (type IN ('rule_fired', 'human_edit', 'warning')),
    payload TEXT NOT NULL,
    time TEXT NOT NULL
);
"""


def _utc_now() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row access enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str) -> Path:
    """Create parent directories and initialize all VDRP SQLite tables."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _connect(path) as conn:
            conn.executescript(SCHEMA_SQL)
    except sqlite3.Error:
        logger.exception("Failed to initialize SQLite database at %s", path)
        raise
    return path


def create_run(
    db_path: Path | str,
    run_id: str,
    paper_hash: str,
    mode: RunMode,
    status: str = "started",
) -> dict[str, Any]:
    """Insert a new run row and return it as a dict."""
    started = _utc_now()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (id, paper_hash, mode, status, verdict, human_assisted, started, finished)
            VALUES (?, ?, ?, ?, NULL, 0, ?, NULL)
            """,
            (run_id, paper_hash, mode, status, started),
        )
    row = get_run(db_path, run_id)
    if row is None:
        raise RuntimeError(f"Inserted run '{run_id}' could not be read back")
    return row


def update_run(
    db_path: Path | str,
    run_id: str,
    *,
    status: str | None = None,
    verdict: str | None = None,
    human_assisted: bool | None = None,
    finished: str | None = None,
) -> None:
    """Update mutable columns on an existing run row."""
    updates: list[str] = []
    params: list[Any] = []
    if status is not None:
        updates.append("status = ?")
        params.append(status)
    if verdict is not None:
        updates.append("verdict = ?")
        params.append(verdict)
    if human_assisted is not None:
        updates.append("human_assisted = ?")
        params.append(1 if human_assisted else 0)
    if finished is not None:
        updates.append("finished = ?")
        params.append(finished)

    if not updates:
        return

    params.append(run_id)
    sql = f"UPDATE runs SET {', '.join(updates)} WHERE id = ?"
    with _connect(db_path) as conn:
        cursor = conn.execute(sql, params)
        if cursor.rowcount == 0:
            raise KeyError(f"Run not found: {run_id}")


def get_run(db_path: Path | str, run_id: str) -> dict[str, Any] | None:
    """Return a single run row as a dict, or None if not found."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row is not None else None


def list_runs(db_path: Path | str) -> list[dict[str, Any]]:
    """Return all runs ordered from newest to oldest."""
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY started DESC").fetchall()
    return [dict(r) for r in rows]


def save_spec(
    db_path: Path | str,
    run_id: str,
    spec: PaperSpec,
) -> int:
    """Save a new versioned PaperSpec for a run and return its version number."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS max_ver FROM specs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        version = int(row["max_ver"]) + 1
        conn.execute(
            "INSERT INTO specs (run_id, spec_json, version) VALUES (?, ?, ?)",
            (run_id, spec.model_dump_json(), version),
        )
    return version


def get_latest_spec(db_path: Path | str, run_id: str) -> tuple[int, PaperSpec] | None:
    """Return (version, PaperSpec) for the latest saved spec of a run."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT version, spec_json FROM specs WHERE run_id = ? ORDER BY version DESC LIMIT 1",
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    return int(row["version"]), PaperSpec.model_validate_json(row["spec_json"])


def log_llm_call(
    db_path: Path | str,
    run_id: str,
    stage: str,
    provider: str,
    model: str,
    prompt: str,
    response: str,
    tokens_in: int,
    tokens_out: int,
    cached: bool = False,
) -> None:
    """Record one LLM call (cached or live) in llm_calls."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_calls
                (run_id, stage, provider, model, prompt, response, tokens_in, tokens_out, cached, time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                stage,
                provider,
                model,
                prompt,
                response,
                tokens_in,
                tokens_out,
                1 if cached else 0,
                _utc_now(),
            ),
        )


def get_llm_calls(db_path: Path | str, run_id: str) -> list[dict[str, Any]]:
    """Return all logged LLM calls for a run in chronological order."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_run_token_total(db_path: Path | str, run_id: str, *, include_cached: bool = False) -> int:
    """Return total tokens (in + out) used for a run."""
    clause = "" if include_cached else "AND cached = 0"
    with _connect(db_path) as conn:
        row = conn.execute(
            f"SELECT COALESCE(SUM(tokens_in + tokens_out), 0) AS total FROM llm_calls WHERE run_id = ? {clause}",
            (run_id,),
        ).fetchone()
    return int(row["total"])


def log_attempt(
    db_path: Path | str,
    run_id: str,
    n: int,
    code: str,
    *,
    diff: str = "",
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
    metrics: dict[str, Any] | None = None,
    duration: float | None = None,
) -> None:
    """Record one sandbox execution attempt."""
    metrics_json = json.dumps(metrics) if metrics is not None else None
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO attempts
                (run_id, n, code, diff, exit_code, stdout, stderr, metrics_json, duration)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, n, code, diff, exit_code, stdout, stderr, metrics_json, duration),
        )


def get_attempts(db_path: Path | str, run_id: str) -> list[dict[str, Any]]:
    """Return all execution attempts for a run ordered by attempt number."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM attempts WHERE run_id = ? ORDER BY n ASC",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def log_event(
    db_path: Path | str,
    run_id: str,
    event_type: EventType,
    payload: dict[str, Any] | str,
) -> None:
    """Record a rule_fired, human_edit, or warning event."""
    payload_text = payload if isinstance(payload, str) else json.dumps(payload)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO events (run_id, type, payload, time) VALUES (?, ?, ?, ?)",
            (run_id, event_type, payload_text, _utc_now()),
        )


def get_events(db_path: Path | str, run_id: str) -> list[dict[str, Any]]:
    """Return all logged events for a run in chronological order."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]
