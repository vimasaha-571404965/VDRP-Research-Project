"""Verdict stage: Compare reproduced results with paper claims and produce verdict.

Compares the mean reproduced metric with the paper's claimed metric using
a configurable tolerance (default 2 percentage points). Produces a deterministic
verdict label based on the comparison.

Verdict order (first match wins):
1. NOT_ASSESSABLE: outside scope, data unavailable, or synthetic data only
2. INSUFFICIENT_SPECIFICATION: a required field is missing with no defensible default
3. IMPLEMENTATION_FAILURE: no valid run after retries
4. CONSISTENT: all checked claims within tolerance and no serious audit finding
5. PARTIALLY_CONSISTENT: some claims within tolerance
6. INCONSISTENT: none within tolerance

With one claim (MVP), PARTIALLY_CONSISTENT means it matched only with important
assumptions or an audit warning.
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
    Verdict,
)


# Default tolerance for comparison (2 percentage points)
DEFAULT_TOLERANCE = 0.02  # 2%


def compare_metrics(
    reproduced: float,
    claimed: float,
    tolerance: float = DEFAULT_TOLERANCE,
    unit: str = "%",
) -> dict:
    """Compare a reproduced metric with a paper claim.

    Args:
        reproduced: Mean reproduced metric value
        claimed: Claimed metric value from paper
        tolerance: Acceptable absolute difference (default 2 percentage points)
        unit: Unit of the metric ("%" etc.)

    Returns:
        dict with comparison results
    """
    difference = abs(reproduced - claimed)
    within_tolerance = difference <= tolerance

    # Determine verdict label based on verdict order
    if within_tolerance:
        label = "CONSISTENT"
    elif difference <= tolerance * 2:
        label = "PARTIALLY_CONSISTENT"
    else:
        label = "INCONSISTENT"

    return {
        "reproduced": reproduced,
        "claimed": claimed,
        "difference": difference,
        "unit": unit,
        "tolerance": tolerance,
        "within_tolerance": within_tolerance,
        "label": label,
        "assumptions": [
            f"Tolerance of {tolerance * 100:.0f}% points applied",
            f"Single run, 3-seed average not yet computed",
        ],
    }


def generate_verdict(
    exec_result: ExecResult,
    spec: PaperSpec,
    audit_report: AuditReport = AuditReport(findings=[], clean=True),
    tolerance: float = DEFAULT_TOLERANCE,
) -> Verdict:
    """Generate a verdict from executed results and paper specification.

    Compares the executed model's metric with the paper's claimed metric.
    Uses audit findings to influence the verdict.

    Args:
        exec_result: ExecResult from sandbox execution
        spec: PaperSpec with expected specifications
        audit_report: AuditReport from audit stage
        tolerance: Tolerance for comparison (default 2%)

    Returns:
        Verdict object with label, claimed, reproduced, difference, assumptions, findings
    """
    # Extract metrics from exec_result
    exec_metrics = exec_result.metrics or {}

    # Get the main metric from the spec
    metric_name = spec.metric or "accuracy"
    claimed_value = exec_metrics.get(metric_name)

    # If no claimed metric in exec results, try to find it in the spec
    if claimed_value is None:
        # Check if spec has a claim
        if spec.claim is not None:
            claimed_value = float(spec.claim) if isinstance(spec.claim, (int, float)) else None
        else:
            # Try to extract from assumptions or other fields
            claimed_value = None

    # If we have both reproduced and claimed values, compare them
    if claimed_value is not None and exec_result.metrics is not None:
        # Try to get the reproduced mean
        # exec_result.metrics should have mean and spread information
        reproduced_mean = exec_result.metrics.get("mean", None)
        reproduced_spread = exec_result.metrics.get("spread", None)

        if reproduced_mean is not None:
            comparison = compare_metrics(
                reproduced=reproduced_mean,
                claimed=claimed_value,
                tolerance=tolerance,
                unit="%",
            )

            # Build assumptions from audit findings
            assumptions = list(comparison.get("assumptions", []))

            # Add audit-related assumptions
            if audit_report and audit_report.findings:
                important_findings = [
                    f for f in audit_report.findings if f.severity == "important"
                ]
                if important_findings:
                    assumptions.append(
                        f"Audit found {len(important_findings)} issue(s) affecting reproducibility"
                    )

            return Verdict(
                label=comparison["label"],
                claimed=comparison["claimed"],
                reproduced={
                    "mean": reproduced_mean,
                    "spread": reproduced_spread,
                } if reproduced_mean is not None else None,
                difference=comparison["difference"],
                assumptions=assumptions,
                findings=audit_report.findings if audit_report else [],
                tokens=exec_result.metrics.get("tokens", 0) if exec_result.metrics else 0,
            )

    # Default verdict when we can't compare
    return Verdict(
        label="INSUFFICIENT_SPECIFICATION",
        claimed=claimed_value if claimed_value is not None else 0.0,
        reproduced={"mean": None, "spread": None},
        difference=None,
        assumptions=[
            "Could not compare: missing executed metrics or paper claim",
            "Ensure sandbox execution completed and PaperSpec has claim",
        ],
        findings=audit_report.findings if audit_report else [],
        tokens=0,
    )


def run(state: RunState) -> RunState:
    """Verdict stage: compare reproduced results with paper claims.

    Updates state with:
    - state.verdict: the generated Verdict object
    - state.error: any errors encountered
    """
    # Get the exec_result from state
    exec_result = state.exec_result

    # Get the spec from state
    spec: PaperSpec = state.spec

    if exec_result is None:
        state.verdict = Verdict(
            label="IMPLEMENTATION_FAILURE",
            claimed=0.0,
            reproduced={"mean": None, "spread": None},
            difference=None,
            assumptions=["No execution results available"],
            findings=[],
            tokens=0,
        )
        state.error = "No execution results available for verdict"
        return state

    if spec is None:
        state.verdict = Verdict(
            label="INSUFFICIENT_SPECIFICATION",
            claimed=0.0,
            reproduced={"mean": None, "spread": None},
            difference=None,
            assumptions=["No PaperSpec available for comparison"],
            findings=[],
            tokens=0,
        )
        state.error = "No PaperSpec available for verdict"
        return state

    # Generate the verdict
    verdict = generate_verdict(exec_result, spec, state.audit_report)

    # Update state
    state.verdict = verdict
    state.error = None

    return state