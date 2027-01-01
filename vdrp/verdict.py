"""Stage 9: deterministic rule-based verdict engine (R1-R7, first match wins).

Non-Negotiable Rules enforced here:
- Rule 4: never give a performance verdict from synthetic data.
- Rule 5: no LLM ever decides the verdict; every verdict records which rule fired.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vdrp.compare import ClaimComparison, compare_spec_claims
from vdrp.db import log_event
from vdrp.models import Field as SpecField
from vdrp.models import PaperSpec

VerdictLabel = Literal[
    "CONSISTENT",
    "PARTIALLY_CONSISTENT",
    "INCONSISTENT",
    "IMPLEMENTATION_FAILURE",
    "INSUFFICIENT_SPECIFICATION",
    "NOT_ASSESSABLE",
]

RuleId = Literal["R1", "R2", "R3", "R4", "R5", "R6", "R7"]

REQUIRED_DISCLAIMERS: list[str] = [
    "Consistent is evidence of agreement, not proof of correct reproduction.",
    "Inconsistent does not by itself mean the paper is wrong.",
]

ALLOWED_BLOCKING_STATUSES = {"CONFIRMED", "HUMAN_PROVIDED"}


class VerdictReport(BaseModel):
    """Structured verdict with full reasoning trace for the UI and report."""

    verdict: VerdictLabel
    rule_fired: RuleId
    reason: str
    rule_inputs: dict[str, Any] = Field(default_factory=dict)
    human_assisted: bool = False
    assumptions: list[str] = Field(default_factory=list)
    comparisons: list[ClaimComparison] = Field(default_factory=list)
    tokens_used: int = 0
    disclaimers: list[str] = Field(default_factory=lambda: list(REQUIRED_DISCLAIMERS))


def _is_resolved(field: SpecField) -> bool:
    return field.status in ALLOWED_BLOCKING_STATUSES and field.value is not None


def find_unresolved_blocking_fields(spec: PaperSpec) -> list[str]:
    """Return names of blocking fields that are not CONFIRMED or HUMAN_PROVIDED."""
    unresolved: list[str] = []
    if not _is_resolved(spec.dataset_name):
        unresolved.append("dataset_name")
    if not _is_resolved(spec.target):
        unresolved.append("target")
    if not _is_resolved(spec.model_family):
        unresolved.append("model_family")
    if not spec.claims:
        unresolved.append("primary_metric")
        unresolved.append("claimed_value")
    else:
        primary = spec.claims[0]
        if not primary.metric:
            unresolved.append("primary_metric")
        if not _is_resolved(primary.value):
            unresolved.append("claimed_value")
    return unresolved


def _detect_human_assisted(spec: PaperSpec, explicit_flag: bool) -> bool:
    if explicit_flag:
        return True
    fields: list[SpecField] = [
        spec.dataset_name,
        spec.dataset_link,
        spec.n_samples,
        spec.target,
        spec.model_family,
        spec.split,
        spec.seed,
        *spec.hyperparameters.values(),
        *spec.preprocessing,
    ]
    for claim in spec.claims:
        fields.append(claim.value)
        fields.append(claim.averaging)
    return any(f.status == "HUMAN_PROVIDED" for f in fields)


def _finalize(
    *,
    verdict: VerdictLabel,
    rule_fired: RuleId,
    reason: str,
    rule_inputs: dict[str, Any],
    human_assisted: bool,
    assumptions: list[str],
    comparisons: list[ClaimComparison],
    tokens_used: int,
    db_path: Path | str | None,
    run_id: str | None,
) -> VerdictReport:
    report = VerdictReport(
        verdict=verdict,
        rule_fired=rule_fired,
        reason=reason,
        rule_inputs=rule_inputs,
        human_assisted=human_assisted,
        assumptions=list(assumptions),
        comparisons=comparisons,
        tokens_used=tokens_used,
    )
    if db_path is not None and run_id is not None:
        log_event(
            db_path,
            run_id,
            "rule_fired",
            {
                "rule": rule_fired,
                "verdict": verdict,
                "reason": reason,
                "rule_inputs": rule_inputs,
                "human_assisted": human_assisted,
            },
        )
    return report


def decide_verdict(
    spec: PaperSpec,
    *,
    real_dataset_available: bool,
    is_synthetic_data: bool = False,
    executed_ok: bool = False,
    harness_metrics: dict[str, Any] | None = None,
    comparisons: list[ClaimComparison] | None = None,
    tolerance_pp: float = 2.0,
    report_tolerances_pp: list[float] | None = None,
    assumptions: list[str] | None = None,
    human_assisted: bool = False,
    tokens_used: int = 0,
    failure_reason: str = "",
    db_path: Path | str | None = None,
    run_id: str | None = None,
) -> VerdictReport:
    """Apply ordered verdict rules R1-R7 (first match wins)."""
    eff_human = _detect_human_assisted(spec, human_assisted)
    eff_assumptions = list(assumptions or [])

    # R1: Outside MVP scope
    if not spec.in_scope:
        return _finalize(
            verdict="NOT_ASSESSABLE",
            rule_fired="R1",
            reason=f"Outside MVP scope: {spec.scope_reason or 'unsupported paper type'}.",
            rule_inputs={"in_scope": False, "scope_reason": spec.scope_reason},
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=[],
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    # R2: Blocking field unresolved
    unresolved = find_unresolved_blocking_fields(spec)
    if unresolved:
        return _finalize(
            verdict="INSUFFICIENT_SPECIFICATION",
            rule_fired="R2",
            reason=f"Blocking field(s) unresolved: {', '.join(unresolved)}.",
            rule_inputs={"unresolved_blocking_fields": unresolved},
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=[],
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    # R3: Real dataset unavailable (or synthetic data only — Rule 4)
    if not real_dataset_available or is_synthetic_data:
        why = (
            "Synthetic data cannot be used to give a performance verdict."
            if is_synthetic_data
            else "Real dataset is unavailable."
        )
        return _finalize(
            verdict="NOT_ASSESSABLE",
            rule_fired="R3",
            reason=why,
            rule_inputs={
                "real_dataset_available": real_dataset_available,
                "is_synthetic_data": is_synthetic_data,
            },
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=[],
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    # R4: No valid execution after allowed repairs
    if not executed_ok:
        return _finalize(
            verdict="IMPLEMENTATION_FAILURE",
            rule_fired="R4",
            reason=failure_reason or "No valid execution after allowed repair attempts.",
            rule_inputs={"executed_ok": False, "failure_reason": failure_reason},
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=[],
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    eff_comparisons = (
        list(comparisons)
        if comparisons is not None
        else (
            compare_spec_claims(
                spec,
                harness_metrics,
                tolerance_pp=tolerance_pp,
                report_tolerances_pp=report_tolerances_pp,
            )
            if harness_metrics is not None
            else []
        )
    )
    if not eff_comparisons:
        return _finalize(
            verdict="IMPLEMENTATION_FAILURE",
            rule_fired="R4",
            reason="Execution finished, but no claimed metric could be evaluated from harness output.",
            rule_inputs={"executed_ok": True, "evaluated_claims": 0},
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=[],
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    matched = [c for c in eff_comparisons if c.within_tolerance]
    total = len(eff_comparisons)
    inputs = {
        "tolerance_pp": tolerance_pp,
        "evaluated_claims": total,
        "matched_claims": len(matched),
        "metrics": [
            {
                "metric": c.metric,
                "claimed_pct": c.claimed_pct,
                "reproduced_mean_pct": c.reproduced_mean_pct,
                "abs_diff_pct": c.abs_diff_pct,
                "within_tolerance": c.within_tolerance,
            }
            for c in eff_comparisons
        ],
    }

    # R5: All evaluated claims within tolerance
    if len(matched) == total:
        return _finalize(
            verdict="CONSISTENT",
            rule_fired="R5",
            reason=f"All {total} evaluated claim(s) are within {tolerance_pp} percentage points.",
            rule_inputs=inputs,
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=eff_comparisons,
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    # R6: Some claims within tolerance
    if len(matched) > 0:
        return _finalize(
            verdict="PARTIALLY_CONSISTENT",
            rule_fired="R6",
            reason=(
                f"{len(matched)} of {total} evaluated claims are within "
                f"{tolerance_pp} percentage points."
            ),
            rule_inputs=inputs,
            human_assisted=eff_human,
            assumptions=eff_assumptions,
            comparisons=eff_comparisons,
            tokens_used=tokens_used,
            db_path=db_path,
            run_id=run_id,
        )

    # R7: No claim within tolerance
    return _finalize(
        verdict="INCONSISTENT",
        rule_fired="R7",
        reason=f"0 of {total} evaluated claim(s) are within {tolerance_pp} percentage points.",
        rule_inputs=inputs,
        human_assisted=eff_human,
        assumptions=eff_assumptions,
        comparisons=eff_comparisons,
        tokens_used=tokens_used,
        db_path=db_path,
        run_id=run_id,
    )
