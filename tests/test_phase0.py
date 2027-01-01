"""Phase 0 tests: config, Pydantic schemas, SQLite database, CLI help, repo hygiene."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from vdrp.config import VdrpConfig, load_config
from vdrp.db import (
    create_run,
    get_attempts,
    get_events,
    get_latest_spec,
    get_llm_calls,
    get_run,
    get_run_token_total,
    init_db,
    list_runs,
    log_attempt,
    log_event,
    log_llm_call,
    save_spec,
    update_run,
)
from vdrp.models import Claim, Evidence, Field, PaperSpec

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_spec() -> PaperSpec:
    return PaperSpec(
        title="Iris Classification Study",
        in_scope=True,
        scope_reason="Tabular binary/multi-class classification on CPU",
        dataset_name=Field(
            value="iris",
            status="CONFIRMED",
            evidence=[Evidence(page=2, quote="We evaluate on the Iris dataset.")],
        ),
        dataset_link=Field(value="https://scikit-learn.org", status="HUMAN_PROVIDED"),
        n_samples=Field(value=150, status="CONFIRMED"),
        target=Field(value="species", status="CONFIRMED"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        hyperparameters={"C": Field(value=1.0, status="UNCERTAIN")},
        preprocessing=[Field(value="StandardScaler", status="CONFIRMED")],
        split=Field(value="stratified 80/20", status="CONFLICTING", candidates=["80/20", "70/30"]),
        seed=Field(value=None, status="MISSING"),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(
                    value=96.5,
                    status="CONFIRMED",
                    evidence=[Evidence(page=4, quote="Accuracy reached 96.5%.")],
                ),
                averaging=Field(value=None, status="MISSING"),
            )
        ],
    )


def test_load_config_from_repo_yaml():
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert isinstance(cfg, VdrpConfig)
    assert cfg.evidence_check is True
    assert cfg.completeness_gate is True
    assert cfg.repair_attempts == 2
    assert cfg.audit_enabled is True
    assert cfg.section_selection is True
    assert cfg.repair_on_mismatch is False
    assert cfg.tolerance_pp == 2.0
    assert cfg.report_tolerances_pp == [1.0, 2.0, 5.0]
    assert cfg.token_budget_per_paper == 30_000
    assert cfg.sandbox_image == "vdrp-sandbox"
    assert cfg.sandbox_timeout_s == 300


def test_load_config_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_paperspec_pydantic_and_claim_free_dict():
    spec = _sample_spec()
    assert spec.dataset_link.status == "HUMAN_PROVIDED"
    assert spec.split.candidates == ["80/20", "70/30"]
    assert spec.claims[0].metric == "accuracy"

    claim_free = spec.to_claim_free_dict()
    assert "claims" not in claim_free
    assert "96.5" not in str(claim_free)


def test_pydantic_rejects_invalid_status_and_metric():
    with pytest.raises(ValidationError):
        Field(value="x", status="INVALID_STATUS")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Claim(metric="rmse", value=Field(value=0.1, status="CONFIRMED"))  # type: ignore[arg-type]


def test_db_tables_and_roundtrip(tmp_path: Path):
    db_path = init_db(tmp_path / "test.db")

    # Verify all 5 required tables exist
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {"runs", "specs", "llm_calls", "attempts", "events"}.issubset(tables)

    run = create_run(db_path, "run-1", "abc123", "interactive")
    assert run["status"] == "started"
    assert run["human_assisted"] == 0

    update_run(db_path, "run-1", status="done", verdict="CONSISTENT", human_assisted=True, finished="2026-12-28T00:00:00Z")
    fetched = get_run(db_path, "run-1")
    assert fetched is not None
    assert fetched["verdict"] == "CONSISTENT"
    assert fetched["human_assisted"] == 1
    assert len(list_runs(db_path)) == 1

    spec = _sample_spec()
    v1 = save_spec(db_path, "run-1", spec)
    v2 = save_spec(db_path, "run-1", spec)
    assert (v1, v2) == (1, 2)
    latest = get_latest_spec(db_path, "run-1")
    assert latest is not None
    assert latest[0] == 2
    assert latest[1].title == "Iris Classification Study"

    log_llm_call(db_path, "run-1", "extract", "gemini", "test-model", "p1", "r1", 100, 50, cached=False)
    log_llm_call(db_path, "run-1", "extract", "gemini", "test-model", "p1", "r1", 100, 50, cached=True)
    assert len(get_llm_calls(db_path, "run-1")) == 2
    assert get_run_token_total(db_path, "run-1", include_cached=False) == 150
    assert get_run_token_total(db_path, "run-1", include_cached=True) == 300

    log_attempt(db_path, "run-1", 1, "def build_pipeline(seed): ...", exit_code=0, metrics={"mean": 96.0}, duration=1.2)
    attempts = get_attempts(db_path, "run-1")
    assert len(attempts) == 1
    assert attempts[0]["n"] == 1

    log_event(db_path, "run-1", "rule_fired", {"rule": "R5", "verdict": "CONSISTENT"})
    events = get_events(db_path, "run-1")
    assert len(events) == 1
    assert events[0]["type"] == "rule_fired"


def test_db_rejects_invalid_event_type_and_bad_fk(tmp_path: Path):
    db_path = init_db(tmp_path / "test.db")
    create_run(db_path, "run-1", "abc123", "unattended")

    with pytest.raises(sqlite3.IntegrityError):
        log_event(db_path, "run-1", "bad_type", {})  # type: ignore[arg-type]

    with pytest.raises(sqlite3.IntegrityError):
        log_event(db_path, "missing-run", "warning", {"msg": "nope"})


def test_cli_help_lists_all_commands():
    done = subprocess.run(
        [sys.executable, "-m", "vdrp", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0
    for cmd in ("check-llm", "check-docker", "run", "audit", "experiment", "export"):
        assert cmd in done.stdout


def test_cli_invalid_subcommand_exits_nonzero():
    done = subprocess.run(
        [sys.executable, "-m", "vdrp", "does-not-exist"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2


def test_repo_hygiene_files():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()

    claude_md = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip()
    assert claude_md == "@AGENTS.md"

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in env_example.splitlines():
        if line.startswith("GEMINI_API_KEY=") or line.startswith("GROQ_API_KEY="):
            assert line.split("=", 1)[1].strip() == ""
