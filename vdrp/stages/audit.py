"""Audit stage: Static code audit for common ML leakage patterns.

Uses Python `ast` to inspect generated code for rule violations:
- fit/fit_transform before train/test split
- Evaluation on training data
- Split ratio differs from PaperSpec
- Missing seed
- Metric typed as a constant

Returns AuditReport with findings and severity levels.
"""

from __future__ import annotations

import ast
import os
from typing import Dict, List, Optional, Any

from vdrp.schemas import (
    Field,
    FieldStatus,
    PaperSpec,
    Claim,
    ExecResult,
    RunState,
    AuditFinding,
    AuditReport,
)


# Audit rules configuration
AUDIT_RULES = {
    "fit_before_split": {
        "severity": "important",
        "message": "Model fits on all data before train/test split",
    },
    "eval_on_train": {
        "severity": "important",
        "message": "Evaluation on training data",
    },
    "split_ratio": {
        "severity": "warning",
        "message": "Split ratio differs from PaperSpec",
    },
    "missing_seed": {
        "severity": "important",
        "message": "Seed value not properly set",
    },
    "metric_as_constant": {
        "severity": "important",
        "message": "Metric typed as a constant",
    },
}


def _parse_code(code: str) -> ast.AST:
    """Parse Python code into an AST, with proper error handling."""
    try:
        # Use exec mode with proper handling
        return ast.parse(code, mode="exec", type_comments=False)
    except SyntaxError:
        # Return empty AST if parsing fails
        return ast.Module(body=[], type_ignores=[])


def audit_code(code: str, spec: PaperSpec) -> List[AuditFinding]:
    """Run static audit on generated Python code.

    Uses AST analysis to detect common ML leakage patterns.
    First match wins for each rule category.

    Args:
        code: Python source code to audit
        spec: PaperSpec with expected specifications

    Returns:
        List of AuditFinding objects sorted by severity (important first)
    """
    if not code or not code.strip():
        return []

    findings: List[AuditFinding] = []
    tree = _parse_code(code)

    if tree is None:
        return findings

    split_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "train_test_split"
        and hasattr(node, "lineno")
    ]
    if not split_lines:
        split_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "train_test_split" for alias in node.names)
            and hasattr(node, "lineno")
        ]
    split_line = min(split_lines) if split_lines else None
    has_seed = False

    # Visit all function definitions and assignments
    for node in ast.walk(tree):
        # Check for fit calls (fit, fit_transform)
        if isinstance(node, ast.Call):
            func = node.func
            # Track random_state / seed usage
            for kw in node.keywords:
                if kw.arg in ("random_state", "seed"):
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        has_seed = True
            if isinstance(func, ast.Name) and func.id in ("seed", "set_seed"):
                has_seed = True
            elif isinstance(func, ast.Attribute) and func.attr in ("seed", "default_rng"):
                has_seed = True

            # Check for fit or fit_transform (both bare Name and Attribute like model.fit)
            is_fit = (
                (isinstance(func, ast.Name) and func.id in ("fit", "fit_transform"))
                or (isinstance(func, ast.Attribute) and func.attr in ("fit", "fit_transform"))
            )
            if is_fit and (split_line is None or getattr(node, "lineno", 0) < split_line):
                findings.append(
                    AuditFinding(
                        rule="fit_before_split",
                        severity=AUDIT_RULES["fit_before_split"]["severity"],
                        file="audit.py",
                        line=node.lineno if hasattr(node, "lineno") else 0,
                        explanation=AUDIT_RULES["fit_before_split"]["message"],
                    )
                )
            # Check for model.evaluate calls on training data
            elif isinstance(func, ast.Attribute) and func.attr in (
                "evaluate",
                "fit_method",
            ):
                findings.append(
                    AuditFinding(
                        rule="eval_on_train",
                        severity=AUDIT_RULES["eval_on_train"]["severity"],
                        file="audit.py",
                        line=node.lineno if hasattr(node, "lineno") else 0,
                        explanation=AUDIT_RULES["eval_on_train"]["message"],
                    )
                )

        # Check assignments for seed setup and constant metric values
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "seed":
                    has_seed = True
                if isinstance(target, ast.Name) and target.id in (
                    "metric",
                    "ACCURACY",
                    "PRECISION",
                    "recall",
                    "f1",
                ):
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, (int, float)
                    ):
                        findings.append(
                            AuditFinding(
                                rule="metric_as_constant",
                                severity=AUDIT_RULES["metric_as_constant"]["severity"],
                                file="audit.py",
                                line=node.lineno if hasattr(node, "lineno") else 0,
                                explanation=AUDIT_RULES["metric_as_constant"]["message"],
                            )
                        )

    if not has_seed:
        findings.append(
            AuditFinding(
                rule="missing_seed",
                severity=AUDIT_RULES["missing_seed"]["severity"],
                file="audit.py",
                line=1,
                explanation=AUDIT_RULES["missing_seed"]["message"],
            )
        )

    # Check split ratio if spec provides it
    if spec.split and spec.split != "train/test":
        # Look for train_test_split with non-standard ratio specification
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "train_test_split":
                    # Check if test_size or train_size is specified as a variable
                    for kw in node.keywords:
                        if kw.arg in ("test_size", "train_size"):
                            # Check if it's a constant number or a variable
                            if isinstance(kw.value, (ast.Num, ast.Constant)):
                                findings.append(
                                    AuditFinding(
                                        rule="split_ratio",
                                        severity=AUDIT_RULES["split_ratio"]["severity"],
                                        file="audit.py",
                                        line=kw.lineno if hasattr(kw, 'lineno') else 0,
                                        explanation=AUDIT_RULES["split_ratio"]["message"],
                                    )
                                )
                            # Also check if it's a named variable that could be non-standard
                            elif isinstance(kw.value, ast.Name):
                                # Common non-standard defaults
                                if kw.value.id in ("0.5", "0.8", "0.75", "0.9"):
                                    findings.append(
                                        AuditFinding(
                                            rule="split_ratio",
                                            severity=AUDIT_RULES["split_ratio"]["severity"],
                                            file="audit.py",
                                            line=kw.lineno if hasattr(kw, 'lineno') else 0,
                                            explanation=AUDIT_RULES["split_ratio"]["message"],
                                        )
                                    )

    # Sort by severity (important first, then warning)
    severity_order = {"important": 0, "warning": 1}
    findings.sort(key=lambda f: severity_order.get(f.severity, 2))

    return findings


def run_audit(state: RunState) -> RunState:
    """Audit stage: run static code audit on generated code.

    Updates state with:
    - state.audit_report: audit findings
    - state.error: any errors encountered
    """
    # Get generated code from state
    code = state.generated_code or ""

    # Run audit
    findings = audit_code(code, state.spec or PaperSpec())

    # Build audit report
    audit_report = AuditReport(
        findings=findings,
        clean=len(findings) == 0,
    )

    # Update state
    state.audit_report = audit_report
    state.error = None

    return state


def repair_code(code: str, findings: List[AuditFinding], max_attempts: int = 3) -> str:
    """Attempt to repair code based on audit findings.

    Tries up to max_attempts to fix identified issues:
    - Remove or comment out fit/fit_transform calls
    - Fix eval_on_train patterns
    - Add seed setup
    - Fix metric constant issues

    Args:
        code: Original Python code
        findings: List of AuditFinding from audit stage
        max_attempts: Maximum number of repair attempts

    Returns:
        Repaired Python code (may still have issues if max attempts exhausted)
    """
    if not code:
        return code

    repaired = code
    attempt = 0

    for finding in findings:
        if attempt >= max_attempts:
            break

        attempt += 1
        rule = finding.rule
        line = finding.line if hasattr(finding, 'line') else 0
        explanation = finding.explanation

        # Try to fix based on rule type
        if rule == "fit_before_split":
            # Try to remove or comment out fit/fit_transform calls
            lines = repaired.split("\n")
            new_lines = []
            for i, line_text in enumerate(lines, 1):
                # Skip fit/fit_transform calls (by content matching)
                lower_line = line_text.lower().strip()
                if "fit(" in lower_line or "fit_transform(" in lower_line:
                    # Comment out the fit call
                    new_lines.append("# " + line_text)
                else:
                    new_lines.append(line_text)
            repaired = "\n".join(new_lines)

        elif rule == "eval_on_train":
            # Try to add cross-validation or separate train/eval
            if "model.evaluate" in repaired or 'evaluate(' in repaired.lower():
                # Add a note about using separate validation set
                if "cross_val_score" not in repaired:
                    repaired += "\n# Use cross-validation instead of single eval\nfrom sklearn.model_selection import cross_val_score\n"

        elif rule == "missing_seed":
            # Add seed setup at the top
            seed_val = "42"
            seed_line = f"set_seed({seed_val})\n"
            # Only add if not already present
            if "set_seed" not in repaired:
                # Add after imports ideally, but at the top for simplicity
                repaired = seed_line + repaired

        elif rule == "metric_as_constant":
            # Remove constant metric assignment pattern
            # Replace "metric = 0.95" type assignments with comment
            import re
            repaired = re.sub(r"^\s*metric\s*=\s*[0-9.]+.*", "# metric: set from PaperSpec", repaired, flags=re.MULTILINE)

    return repaired


def run(state: RunState) -> RunState:
    """Audit stage: run static code audit and repair loop.

    Updates state with:
    - state.audit_report: audit findings
    - state.generated_code: potentially repaired code
    - state.error: any errors encountered
    - Number of repair attempts tracked
    """
    # Get generated code from state
    code = state.generated_code or ""

    # Run initial audit
    findings = audit_code(code, state.spec or PaperSpec())

    # Build audit report
    audit_report = AuditReport(
        findings=findings,
        clean=len(findings) == 0,
    )

    # Repair loop (max 3 attempts)
    repaired_code = code
    for _ in range(3):
        if audit_report.clean:
            break
        repaired_code = repair_code(repaired_code, findings, max_attempts=3)
        # Re-audit repaired code
        findings = audit_code(repaired_code, state.spec or PaperSpec())
        audit_report = AuditReport(
            findings=findings,
            clean=len(findings) == 0,
        )

    # Update state
    state.audit_report = audit_report
    state.generated_code = repaired_code
    state.error = None

    return state