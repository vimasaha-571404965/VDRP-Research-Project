"""Tests for milestone 2: Extraction and gap check."""

import tempfile
import os

from vdrp.schemas import Field, FieldStatus, PaperSpec, RunState
from vdrp.stages.extraction import extract_spec, check_completeness


def test_extract_spec_basic():
    """Basic extraction of PaperSpec from fields."""
    # Create fields with some values
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="iris", status=FieldStatus.CONFIRMED, page=1, quote="dataset: iris"),
        Field(value="accuracy", status=FieldStatus.CONFIRMED, page=1, quote="metric: accuracy"),
        Field(value="logistic regression", status=FieldStatus.CONFIRMED, page=1, quote="model: logistic regression"),
        Field(value="42", status=FieldStatus.CONFIRMED, page=1, quote="seed: 42"),
    ]

    state = RunState(paper={"fields": fields})
    spec = extract_spec(state)

    assert spec.task == "classification"
    assert spec.dataset == "iris"
    assert spec.metric == "accuracy"
    assert spec.model == "logistic regression"
    assert spec.seed == 42


def test_extract_spec_missing_fields():
    """Extraction handles missing fields with assumptions."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        # Missing dataset, metric, model, seed
    ]

    state = RunState(paper={"fields": fields})
    spec = extract_spec(state)

    # Should have assumptions about missing fields
    assert len(spec.assumptions) > 0
    # Task should default
    assert spec.task == "classification"


def test_extract_spec_uncertain_fields():
    """Extraction marks uncertain fields."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="uncertain dataset", status=FieldStatus.UNCERTAIN, page=1, quote="dataset (uncertain)"),
        Field(value="accuracy", status=FieldStatus.CONFIRMED, page=1, quote="metric: accuracy"),
    ]

    state = RunState(paper={"fields": fields})
    spec = extract_spec(state)

    assert spec.task == "classification"
    assert spec.metric == "accuracy"
    # Should have assumptions about uncertain fields
    assert len(spec.assumptions) > 0


def test_check_completeness_all_present():
    """Completeness check passes when all required fields present."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="iris", status=FieldStatus.CONFIRMED, page=1, quote="dataset: iris"),
        Field(value="accuracy", status=FieldStatus.CONFIRMED, page=1, quote="metric: accuracy"),
        Field(value="logistic regression", status=FieldStatus.CONFIRMED, page=1, quote="model: logistic regression"),
        Field(value="42", status=FieldStatus.CONFIRMED, page=1, quote="seed: 42"),
        Field(value="train/test", status=FieldStatus.CONFIRMED, page=1, quote="split: train/test"),
    ]

    state = RunState(
        paper={"fields": fields},
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=42,
            split="train/test",
        ),
    )

    audit = check_completeness(state)
    assert audit.clean is True
    assert len(audit.findings) == 0


def test_check_completeness_missing_metric():
    """Completeness flagging missing metric."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="iris", status=FieldStatus.CONFIRMED, page=1, quote="dataset: iris"),
        # No metric field
    ]

    state = RunState(
        paper={"fields": fields},
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="",  # empty metric
            model="logistic regression",
            seed=42,
        ),
    )

    audit = check_completeness(state)
    assert audit.clean is False
    metric_findings = [f for f in audit.findings if f.rule == "missing_metric"]
    assert len(metric_findings) == 1


def test_check_completeness_invalid_split():
    """Completeness flagging invalid split."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="iris", status=FieldStatus.CONFIRMED, page=1, quote="dataset: iris"),
        Field(value="accuracy", status=FieldStatus.CONFIRMED, page=1, quote="metric: accuracy"),
        Field(value="logistic regression", status=FieldStatus.CONFIRMED, page=1, quote="model: logistic regression"),
        Field(value="999", status=FieldStatus.CONFIRMED, page=1, quote="seed: 999"),
        # Invalid split
    ]

    state = RunState(
        paper={"fields": fields},
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=999,
            split="invalid_split",
        ),
    )

    audit = check_completeness(state)
    assert audit.clean is False
    split_findings = [f for f in audit.findings if f.rule == "invalid_split"]
    assert len(split_findings) == 1


def test_check_completeness_missing_seed():
    """Completeness: seed and split fields in paper make audit clean."""
    fields = [
        Field(value="classification", status=FieldStatus.CONFIRMED, page=1, quote="task: classification"),
        Field(value="iris", status=FieldStatus.CONFIRMED, page=1, quote="dataset: iris"),
        Field(value="accuracy", status=FieldStatus.CONFIRMED, page=1, quote="metric: accuracy"),
        Field(value="logistic regression", status=FieldStatus.CONFIRMED, page=1, quote="model: logistic regression"),
        Field(value="42", status=FieldStatus.CONFIRMED, page=1, quote="seed: 42"),  # seed present
        Field(value="train/test", status=FieldStatus.CONFIRMED, page=1, quote="split: train/test"),  # split present
    ]

    state = RunState(
        paper={"fields": fields},
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=42,
        ),
    )

    audit = check_completeness(state)
    # seed and split fields present in paper, so should be clean
    assert audit.clean is True


def test_full_pipeline_integration():
    """Integration: parser → extraction → completeness."""
    import fitz
    import tempfile

    # Create a test PDF
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "task: classification")
    page.insert_text((72, 100), "dataset: iris")
    page.insert_text((72, 130), "metric: accuracy")
    page.insert_text((72, 160), "model: logistic regression")
    page.insert_text((72, 190), "seed: 42")
    page.insert_text((72, 220), "split: train/test")

    tmpfile = tempfile.mktemp(suffix=".pdf")
    doc.save(tmpfile)
    doc.close()

    try:
        from vdrp.stages.parser import run as parser_run
        from vdrp.stages.extraction import run as extraction_run

        # Parser stage
        state = RunState()
        state = parser_run(state, tmpfile)

        # Extraction stage
        state = extraction_run(state)

        # Verify spec was extracted
        assert state.spec is not None
        assert state.spec.task == "classification"
        assert state.spec.dataset == "iris"
        assert state.spec.metric == "accuracy"

        # Verify audit report
        assert state.audit_report is not None
        assert state.audit_report.clean is True

    finally:
        if os.path.exists(tmpfile):
            os.unlink(tmpfile)