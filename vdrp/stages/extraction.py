"""Extraction stage: Extract structured specifications from parsed paper with evidence tags.

 Takes the output from the Parser stage (ParsedPaper with Fields) and produces a PaperSpec
 with confirmed values, uncertainties, and gaps. Also runs completeness checks.
"""

from __future__ import annotations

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


# Fixed sets of required fields per task type
REQUIRED_FIELDS: Dict[str, List[str]] = {
    "classification": [
        "task",
        "dataset",
        "metric",
        "model",
        "seed",
        "split",
    ],
    "regression": [
        "task",
        "dataset",
        "metric",
        "model",
        "seed",
        "split",
    ],
    "clustering": [
        "task",
        "dataset",
        "metric",
        "model",
        "seed",
        "split",
    ],
}


def _classify_task(spec: PaperSpec) -> str:
    """Simple task classification based on task string."""
    task_lower = spec.task.lower()
    if any(kw in task_lower for kw in ["classif", "supervised", "label"]):
        return "classification"
    if any(kw in task_lower for kw in ["regress", "predict continuous"]):
        return "regression"
    return "clustering"


def _extract_field_value(fields: List[Field], field_name: str) -> Optional[Any]:
    """Try to extract a value from a list of Fields by name matching.

    Checks both the field's value and its quote for the field name.
    If quote matches but value is None, extracts key-value from the quote text.
    """
    for f in fields:
        # Check value first
        if f.value is not None and isinstance(f.value, str):
            if field_name.lower() in f.value.lower():
                return f.value
        # Then check quote - extract value from quote if field value is None
        if f.quote and field_name.lower() in f.quote.lower():
            # Try to extract a value from the quote text
            if ": " in f.quote:
                parts = f.quote.split(": ", 1)
                # Check if the first part matches our field name
                if parts[0].strip().lower() == field_name.lower() and len(parts) > 1:
                    try:
                        return parts[1].strip()
                    except (IndexError, ValueError):
                        pass
            # If no colon-value pattern, return the full quote as a last resort
            return f.quote
    return None


def _check_field_status(fields: List[Field], field_names: List[str]) -> Dict[str, str]:
    """Check the status of required fields.

    Returns dict mapping field_name -> status (CONFIRMED/UNCERTAIN/MISSING).
    This checks if the field quote mentions the name and its status.
    """
    statuses: Dict[str, str] = {}
    for name in field_names:
        found = False
        for f in fields:
            if f.quote and name.lower() in f.quote.lower():
                if f.status == FieldStatus.CONFIRMED:
                    statuses[name] = "CONFIRMED"
                elif f.status == FieldStatus.UNCERTAIN:
                    statuses[name] = "UNCERTAIN"
                else:
                    statuses[name] = "MISSING"
                found = True
                break
        if not found:
            statuses[name] = "MISSING"
    return statuses


def extract_spec(state: RunState) -> PaperSpec:
    """Extract PaperSpec from the parser stage's state.

    Creates a PaperSpec with values from confirmed fields,
    marks uncertainties, and identifies gaps.

    Returns a PaperSpec with the extracted specifications.
    """
    fields: List[Field] = []
    if state.paper and "fields" in state.paper:
        fields = state.paper["fields"]

    spec = PaperSpec(
        task="classification",
        dataset="",
        preprocessing="",
        split="train/test",
        model="",
        hyperparameters={},
        seed=42,
        metric="",
        claim=None,
        assumptions=[],
    )

    # Classify task
    task_type = _classify_task(spec)

    # Check required field statuses
    required = REQUIRED_FIELDS.get(task_type, [])
    field_statuses = _check_field_status(fields, required)

    # Extract values from confirmed fields
    for name in required:
        value = _extract_field_value(fields, name)
        if name == "task" and value is None:
            spec.task = "classification"  # default
        elif name == "dataset":
            spec.dataset = value or ""
        elif name == "metric":
            spec.metric = value or "accuracy"
        elif name == "model":
            spec.model = value or ""
        elif name == "seed":
            if value is not None:
                try:
                    spec.seed = int(value)
                except (ValueError, TypeError):
                    pass
            # If value is None, seed keeps its default (42)
        elif name == "split":
            spec.split = value or "train/test"

    # Set task from field status (if not already set)
    if field_statuses.get("task", "MISSING") == "CONFIRMED" and not spec.task:
        spec.task = "classification"  # default

    # Determine overall spec status based on extracted values
    # A field is "present" if its value was extracted (not None), regardless of status
    present_fields = sum(
        1 for name in required
        if _extract_field_value(fields, name) is not None
    )
    total_required = len(required)
    missing_count = total_required - present_fields

    # Also count fields with MISSING status
    uncertain_count = sum(1 for s in field_statuses.values() if s == "UNCERTAIN")

    # Build assumptions from missing fields
    assumptions: List[str] = []
    if missing_count > 0:
        assumptions.append(
            f"{missing_count} required field(s) missing, using defaults"
        )
    if uncertain_count > 0:
        assumptions.append(
            f"{uncertain_count} field(s) uncertain, values may vary"
        )

    spec.assumptions = assumptions

    # Store gap info - audit findings are handled by check_completeness
    # (which uses value extraction, not field status)
    # Just track assumptions based on missing/uncertain counts

    # Update state
    state.spec = spec
    state.error = None

    return spec


def check_completeness(state: RunState) -> AuditReport:
    """Run completeness gap check on the current state.

    Evaluates whether the extracted PaperSpec has all required information
    for downstream code generation and sandbox execution.

    Returns an AuditReport with findings and a 'clean' flag.
    The check uses state.spec values directly, not re-extraction from fields.
    """
    spec: PaperSpec = state.spec

    findings: List[AuditFinding] = []

    # Check required spec fields are populated (non-empty strings, non-zero seed)
    if not spec.task:
        findings.append(
            AuditFinding(
                rule="missing_required_field",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'task' is missing from the specification",
            )
        )
    if not spec.dataset:
        findings.append(
            AuditFinding(
                rule="missing_required_field",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'dataset' is missing from the specification",
            )
        )
    if not spec.metric:
        findings.append(
            AuditFinding(
                rule="missing_metric",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'metric' is missing from the specification",
            )
        )
    if not spec.model:
        findings.append(
            AuditFinding(
                rule="missing_required_field",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'model' is missing from the specification",
            )
        )
    if spec.seed <= 0:
        findings.append(
            AuditFinding(
                rule="missing_seed",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'seed' is missing or invalid from the specification",
            )
        )
    if not spec.split:
        findings.append(
            AuditFinding(
                rule="missing_required_field",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Required field 'split' is missing from the specification",
            )
        )

    # Check for split consistency
    if spec.split and spec.split.lower() not in {"train", "test", "train/test", "trainval"}:
        findings.append(
            AuditFinding(
                rule="invalid_split",
                severity="warning",
                file="extraction.py",
                line=0,
                explanation=f"Split '{spec.split}' is not a recognized format",
            )
        )

    # Check seed is set
    if spec.seed <= 0:
        findings.append(
            AuditFinding(
                rule="missing_seed",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Seed value not properly set",
            )
        )

    clean = len(findings) == 0

    audit_report = AuditReport(
        findings=findings,
        clean=clean,
    )

    # Update state
    state.audit_report = audit_report
    state.error = None

    return audit_report


def run(state: RunState) -> RunState:
    """Extraction stage: extract PaperSpec and check completeness.

    Updates state with:
    - state.spec: the extracted PaperSpec
    - state.audit_report: completeness audit results
    - state.error: any errors encountered
    """
    # Extract the specification
    spec = extract_spec(state)

    # Run completeness checks
    audit = check_completeness(state)

    return state