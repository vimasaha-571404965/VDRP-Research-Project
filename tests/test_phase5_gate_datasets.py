"""Phase 5 tests: completeness gate, Stage 4 plan, human edits, and real dataset resolver."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import pytest

from vdrp.completeness import apply_human_edit, evaluate_completeness
from vdrp.config import VdrpConfig
from vdrp.datasets import resolve_dataset
from vdrp.db import create_run, get_events, get_latest_spec, init_db
from vdrp.models import Claim, Field, PaperSpec


def _spec_missing_target_and_claim() -> PaperSpec:
    return PaperSpec(
        title="Incomplete Paper",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED"),
        target=Field(value=None, status="MISSING"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        claims=[Claim(metric="f1", value=Field(value=94.0, status="UNCERTAIN"))],
    )


def _complete_spec() -> PaperSpec:
    return PaperSpec(
        title="Complete Paper",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED"),
        target=Field(value="species", status="CONFIRMED"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        claims=[Claim(metric="f1", value=Field(value=94.0, status="CONFIRMED"))],
    )


def test_completeness_gate_blocks_when_blocking_field_missing():
    gate = evaluate_completeness(_spec_missing_target_and_claim())
    assert gate.blocked is True
    assert gate.plan is None
    assert "target" in gate.unresolved_blocking
    assert "claimed_value" in gate.unresolved_blocking


def test_completeness_gate_builds_plan_and_documents_defaults():
    gate = evaluate_completeness(_complete_spec())
    assert gate.blocked is False
    assert gate.plan is not None
    assert gate.plan.dataset_name == "iris"
    assert gate.plan.target == "species"
    assert gate.plan.seeds == [0, 1, 2, 3, 4]
    assert gate.plan.test_size == 0.2
    assert "hyperparameters" in gate.defaults_applied
    assert "split" in gate.defaults_applied
    assert "seeds" in gate.defaults_applied
    assert "preprocessing" in gate.defaults_applied
    assert "f1_averaging" in gate.defaults_applied
    assert len(gate.assumptions) >= 5


def test_human_edit_tags_human_provided_unblocks_and_logs_sqlite(tmp_path: Path):
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-edit", "hash", "interactive")

    spec = _spec_missing_target_and_claim()
    spec = apply_human_edit(spec, "target", "species", db_path=db_path, run_id="run-edit")
    spec = apply_human_edit(spec, "primary_claim.value", 94.0, db_path=db_path, run_id="run-edit")

    assert spec.target.status == "HUMAN_PROVIDED"
    assert spec.claims[0].value.status == "HUMAN_PROVIDED"
    gate = evaluate_completeness(spec)
    assert gate.blocked is False
    assert gate.plan is not None

    latest = get_latest_spec(db_path, "run-edit")
    assert latest is not None and latest[0] == 2
    events = get_events(db_path, "run-edit")
    assert len(events) == 2
    assert all(ev["type"] == "human_edit" for ev in events)


def test_completeness_gate_ablation_switch_allows_proceeding():
    cfg = VdrpConfig(completeness_gate=False)
    gate = evaluate_completeness(_spec_missing_target_and_claim(), config=cfg)
    assert gate.blocked is False
    assert gate.plan is not None
    assert any("disabled" in a.lower() for a in gate.assumptions)


def test_resolve_dataset_sklearn_real_and_schema(tmp_path: Path):
    info = resolve_dataset("Fisher Iris", "species", dest_dir=tmp_path)
    assert info.available is True
    assert info.is_synthetic is False
    assert info.n_rows == 150
    assert info.n_classes == 3
    assert info.target == "species"
    assert info.path is not None and Path(info.path).exists()
    assert "species" in info.schema_text
    assert "features:" in info.schema_text


def test_resolve_dataset_local_csv_and_missing_target(tmp_path: Path):
    csv = tmp_path / "custom.csv"
    csv.write_text("x1,x2,label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")

    ok = resolve_dataset("custom", "label", local_path=csv, dest_dir=tmp_path)
    assert ok.available is True
    assert ok.n_rows == 2
    assert ok.n_classes == 2

    bad = resolve_dataset("custom", "wrong_col", local_path=csv, dest_dir=tmp_path)
    assert bad.available is False
    assert bad.is_synthetic is False
    assert "wrong_col" in (bad.error or "")


def test_resolve_dataset_url_download_mocked_and_unavailable_no_synthetic(tmp_path: Path):
    body = b"f1,f2,y\n1.0,2.0,0\n3.0,4.0,1\n"

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("vdrp.datasets.urllib.request.urlopen", return_value=FakeResp(body)):
        dl = resolve_dataset(
            "mystery_paper_data",
            "y",
            dataset_link="https://example.org/data.csv",
            dest_dir=tmp_path,
        )
    assert dl.available is True
    assert dl.is_synthetic is False
    assert dl.n_rows == 2

    # Unknown dataset with no file and no URL -> NOT available, NEVER synthetic
    missing = resolve_dataset("private_hospital_records", "diagnosis", dest_dir=tmp_path)
    assert missing.available is False
    assert missing.is_synthetic is False
    assert "no synthetic fallback" in (missing.error or "").lower()
