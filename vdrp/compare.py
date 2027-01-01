"""Stage 7: deterministic claim-vs-reproduced metric comparison (percentage scale).

No LLM is ever used here (VDRP_BUILD_SPEC.md section 6, Stage 7).
"""

from __future__ import annotations

import statistics
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

from vdrp.models import Claim, MetricName, PaperSpec

Scale = Literal["auto", "ratio", "percent"]


class ClaimComparison(BaseModel):
    """Comparison outcome for one reported claim against harness metrics."""

    metric: MetricName
    claimed_pct: float
    reproduced_mean_pct: float
    reproduced_std_pct: float = 0.0
    scores_pct: list[float] = Field(default_factory=list)
    signed_diff_pct: float  # reproduced - claimed
    abs_diff_pct: float
    tolerance_pp: float
    within_tolerance: bool
    within_tolerance_by_pp: dict[str, bool] = Field(default_factory=dict)


def to_percentage(value: float, *, scale: Scale = "auto") -> float:
    """Convert a metric value to percentage scale (0..100).

    - scale="ratio": always multiply by 100.
    - scale="percent": leave unchanged.
    - scale="auto": values in [0, 1] are treated as ratios and multiplied by 100.
    """
    dec = Decimal(str(value))
    if scale == "ratio":
        return float(dec * Decimal("100"))
    if scale == "percent":
        return float(dec)
    if Decimal("0") <= dec <= Decimal("1"):
        return float(dec * Decimal("100"))
    return float(dec)


def _exact_diff(a: float, b: float) -> Decimal:
    return Decimal(str(a)) - Decimal(str(b))


def compare_claim(
    *,
    metric: MetricName,
    claimed: float,
    reproduced_scores: list[float] | None = None,
    reproduced_mean: float | None = None,
    reproduced_std: float | None = None,
    tolerance_pp: float = 2.0,
    report_tolerances_pp: list[float] | None = None,
    claimed_scale: Scale = "auto",
    reproduced_scale: Scale = "auto",
) -> ClaimComparison:
    """Compare one paper claim with reproduced seed scores or mean/std."""
    claimed_pct = to_percentage(claimed, scale=claimed_scale)

    scores_pct: list[float] = []
    if reproduced_scores is not None and len(reproduced_scores) > 0:
        scores_pct = [to_percentage(s, scale=reproduced_scale) for s in reproduced_scores]
        mean_pct = statistics.mean(scores_pct)
        std_pct = statistics.stdev(scores_pct) if len(scores_pct) > 1 else 0.0
    elif reproduced_mean is not None:
        mean_pct = to_percentage(reproduced_mean, scale=reproduced_scale)
        std_pct = (
            to_percentage(reproduced_std, scale=reproduced_scale)
            if reproduced_std is not None
            else 0.0
        )
    else:
        raise ValueError(f"No reproduced metric provided for '{metric}'.")

    signed_dec = _exact_diff(mean_pct, claimed_pct)
    abs_dec = abs(signed_dec)
    tol_dec = Decimal(str(tolerance_pp))

    tols = report_tolerances_pp if report_tolerances_pp is not None else [1.0, 2.0, 5.0]
    by_pp = {
        f"{Decimal(str(t)).normalize():f}": bool(abs_dec <= Decimal(str(t)))
        for t in tols
    }

    return ClaimComparison(
        metric=metric,
        claimed_pct=claimed_pct,
        reproduced_mean_pct=mean_pct,
        reproduced_std_pct=std_pct,
        scores_pct=scores_pct,
        signed_diff_pct=float(signed_dec),
        abs_diff_pct=float(abs_dec),
        tolerance_pp=tolerance_pp,
        within_tolerance=bool(abs_dec <= tol_dec),
        within_tolerance_by_pp=by_pp,
    )


def _extract_harness_metric(harness_metrics: dict[str, Any], metric: str) -> dict[str, Any] | None:
    """Pull a metric entry from harness metrics.json."""
    by_metric = harness_metrics.get("metrics")
    if isinstance(by_metric, dict) and isinstance(by_metric.get(metric), dict):
        return by_metric[metric]
    if harness_metrics.get("metric") == metric and "mean" in harness_metrics:
        return harness_metrics
    return None


def compare_spec_claims(
    spec: PaperSpec,
    harness_metrics: dict[str, Any],
    *,
    tolerance_pp: float = 2.0,
    report_tolerances_pp: list[float] | None = None,
) -> list[ClaimComparison]:
    """Compare every numeric claim in spec that exists in harness metrics.json."""
    comparisons: list[ClaimComparison] = []
    for claim in spec.claims:
        if claim.value.status not in {"CONFIRMED", "HUMAN_PROVIDED"}:
            continue
        if not isinstance(claim.value.value, (int, float)):
            continue
        entry = _extract_harness_metric(harness_metrics, claim.metric)
        if entry is None:
            continue
        scores = entry.get("scores")
        mean = entry.get("mean")
        std = entry.get("std")
        comparisons.append(
            compare_claim(
                metric=claim.metric,
                claimed=float(claim.value.value),
                reproduced_scores=scores if isinstance(scores, list) and scores else None,
                reproduced_mean=float(mean) if isinstance(mean, (int, float)) else None,
                reproduced_std=float(std) if isinstance(std, (int, float)) else None,
                tolerance_pp=tolerance_pp,
                report_tolerances_pp=report_tolerances_pp,
                claimed_scale="auto",
                reproduced_scale="percent",  # harness.py always writes 0..100 percentages
            )
        )
    return comparisons
