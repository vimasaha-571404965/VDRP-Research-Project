"""Tests for milestone 6: Verdict stage."""

import pytest

from vdrp.schemas import ExecResult, PaperSpec, RunState, AuditReport, Verdict
from vdrp.stages.verdict import compare_metrics, generate_verdict, run


def test_compare_metrics_within_tolerance():
    """Compare metrics within tolerance returns CONSISTENT."""
    result = compare_metrics(reproduced=0.93, claimed=0.95)
    assert result["label"] == "CONSISTENT"
    assert result["within_tolerance"] is True


def test_compare_metrics_out_of_tolerance():
    """Compare metrics out of tolerance returns INCONSISTENT."""
    result = compare_metrics(reproduced=0.85, claimed=0.95)
    assert result["label"] == "INCONSISTENT"
    assert result["within_tolerance"] is False


def test_compare_metrics_partial():
    """Compare metrics partially within tolerance returns PARTIALLY_CONSISTENT."""
    result = compare_metrics(reproduced=0.91, claimed=0.95)
    assert result["label"] == "PARTIALLY_CONSISTENT"
    assert result["within_tolerance"] is False


def test_generate_verdict_basic():
    """Generate verdict from exec result and spec."""
    exec_result = ExecResult(
        exit_code=0,
        logs="",
        runtime=1.5,
        metrics={"accuracy": 0.93, "mean": 0.93, "spread": 0.02},
    )
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    verdict = generate_verdict(exec_result, spec, audit_report=AuditReport(findings=[], clean=True))
    assert verdict is not None
    assert verdict.label in ("CONSISTENT", "PARTIALLY_CONSISTENT", "INCONSISTENT")
    assert verdict.claimed == 0.93


def test_generate_verdict_no_metrics():
    """Generate verdict when no metrics available."""
    exec_result = ExecResult(
        exit_code=0,
        logs="",
        runtime=1.5,
        metrics={},
    )
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    verdict = generate_verdict(exec_result, spec)
    assert verdict is not None
    # Should be INSUFFICIENT_SPECIFICATION when no claimed value
    assert verdict.label == "INSUFFICIENT_SPECIFICATION"


def test_run_verdict_basic():
    """Run verdict stage with RunState."""
    state = RunState(
        exec_result=ExecResult(
            exit_code=0,
            logs="",
            runtime=1.5,
            metrics={"accuracy": 0.93, "mean": 0.93, "spread": 0.02},
        ),
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=42,
        ),
    )

    result = run(state)
    assert result.verdict is not None
    assert result.verdict.label in ("CONSISTENT", "PARTIALLY_CONSISTENT", "INCONSISTENT")
    assert result.error is None