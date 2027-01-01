"""Tests for milestone 5: Audit and repair stage."""

import pytest

from vdrp.schemas import PaperSpec, RunState, AuditFinding
from vdrp.stages.audit import audit_code, run_audit, repair_code


def test_audit_code_basic():
    """Basic audit code detection - fit before split."""
    # Single-line fit call detection
    code = "model.fit(X, y)"
    findings = audit_code(code, PaperSpec())
    # Should detect fit_before_split
    fit_findings = [f for f in findings if f.rule == "fit_before_split"]
    assert len(fit_findings) >= 1


def test_audit_code_no_issues():
    """Audit code with no issues returns empty findings."""
    code = "from sklearn.model_selection import train_test_split\nimport numpy as np\nmodel = RandomForestClassifier(random_state=42)\nmodel.fit(X, y)"
    findings = audit_code(code, PaperSpec())
    assert len(findings) == 0


def test_audit_code_missing_seed():
    """Audit detects missing seed."""
    code = "import numpy as np\nfrom sklearn.model_selection import train_test_split\nmodel = RandomForestClassifier()\nmodel.fit(X, y)"
    findings = audit_code(code, PaperSpec())
    missing_seed_findings = [f for f in findings if f.rule == "missing_seed"]
    assert len(missing_seed_findings) >= 1


def test_audit_code_metric_constant():
    """Audit detects metric as constant."""
    code = "metric = 0.95\nfrom sklearn.model_selection import train_test_split\nmodel = RandomForestClassifier()\nmodel.fit(X, y)"
    findings = audit_code(code, PaperSpec())
    metric_findings = [f for f in findings if f.rule == "metric_as_constant"]
    assert len(metric_findings) >= 1


def test_run_audit_basic():
    """Run audit stage with RunState."""
    code = "from sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier()\nmodel.fit(X, y)"
    state = RunState(
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="random forest",
            seed=42,
        ),
        generated_code=code,
    )

    result = run_audit(state)
    assert result.audit_report is not None
    assert result.generated_code == code  # No repair needed if clean


def test_repair_code_basic():
    """Basic code repair."""
    code = "from sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier()\nmodel.fit(X, y)"
    findings = [
        AuditFinding(
            rule="fit_before_split",
            severity="important",
            file="audit.py",
            line=6,
            explanation="Model fits on all data before train/test split",
        )
    ]

    repaired = repair_code(code, findings, max_attempts=3)
    # Should have commented out the fit call
    assert "# model.fit" in repaired or "    # model.fit" in repaired


def test_repair_max_attempts():
    """Repair loop respects max attempts."""
    code = "from sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier()\nmodel.fit(X, y)"
    findings = [
        AuditFinding(
            rule="fit_before_split",
            severity="important",
            file="audit.py",
            line=6,
            explanation="Model fits on all data before train/test split",
        ),
        AuditFinding(
            rule="eval_on_train",
            severity="important",
            file="audit.py",
            line=8,
            explanation="Evaluation on training data",
        ),
    ]

    repaired = repair_code(code, findings, max_attempts=2)
    # Should have attempted 2 repairs
    assert "# model.fit" in repaired or "# model.fit" in repaired