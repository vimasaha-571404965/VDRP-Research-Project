"""Stage 3 (completeness gate + human edits) and Stage 4 (fixed implementation plan).

No LLM is ever called here (VDRP_BUILD_SPEC.md section 6, Stages 3 and 4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vdrp.config import VdrpConfig, load_config
from vdrp.db import log_event, save_spec
from vdrp.models import Field as SpecField
from vdrp.models import PaperSpec
from vdrp.verdict import ALLOWED_BLOCKING_STATUSES, find_unresolved_blocking_fields


class RunPlan(BaseModel):
    """Stage 4 fixed implementation plan built directly from the validated PaperSpec."""

    dataset_name: str | None = None
    target: str | None = None
    model_family: str | None = None
    split_protocol: str
    test_size: float
    seeds: list[int] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    preprocessing: list[str] = Field(default_factory=list)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)


class GateResult(BaseModel):
    """Stage 3 completeness gate decision."""

    blocked: bool
    unresolved_blocking: list[str] = Field(default_factory=list)
    defaults_applied: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    plan: RunPlan | None = None


def _is_resolved(field: SpecField) -> bool:
    return field.status in ALLOWED_BLOCKING_STATUSES and field.value is not None


def _build_defaults_and_assumptions(
    spec: PaperSpec,
    cfg: VdrpConfig,
) -> tuple[dict[str, Any], list[str]]:
    defaults: dict[str, Any] = {}
    assumptions: list[str] = []

    if not spec.hyperparameters or not any(_is_resolved(f) for f in spec.hyperparameters.values()):
        defaults["hyperparameters"] = "library_defaults"
        assumptions.append("Hyperparameters not fully specified; using library defaults.")

    if not _is_resolved(spec.split):
        defaults["split"] = f"stratified hold-out, test_size={cfg.default_test_size}"
        assumptions.append(
            f"Split protocol unspecified; using stratified hold-out (test_size={cfg.default_test_size})."
        )

    if not _is_resolved(spec.seed):
        defaults["seeds"] = list(cfg.default_seeds)
        assumptions.append(f"Random seed unspecified; using default seeds {cfg.default_seeds}.")

    if not spec.preprocessing or not any(_is_resolved(f) for f in spec.preprocessing):
        defaults["preprocessing"] = "minimal_in_pipeline"
        assumptions.append(
            "Preprocessing unspecified; applying only what is needed to run (impute/encode) inside the pipeline."
        )

    for claim in spec.claims:
        if claim.metric in {"precision", "recall", "f1"} and not _is_resolved(claim.averaging):
            key = f"{claim.metric}_averaging"
            defaults[key] = "binary_if_2_classes_else_macro"
            assumptions.append(
                f"Averaging unspecified for {claim.metric}; using binary for 2 classes or macro otherwise."
            )

    return defaults, assumptions


def build_plan(
    spec: PaperSpec,
    cfg: VdrpConfig,
    assumptions: list[str],
) -> RunPlan:
    """Build the deterministic Stage 4 RunPlan from PaperSpec and config defaults."""
    resolved_hps = {
        name: f.value
        for name, f in spec.hyperparameters.items()
        if _is_resolved(f)
    }
    resolved_pre = [
        str(f.value)
        for f in spec.preprocessing
        if _is_resolved(f)
    ]
    split_text = (
        str(spec.split.value)
        if _is_resolved(spec.split)
        else f"stratified hold-out, test_size={cfg.default_test_size}"
    )
    metrics = [c.metric for c in spec.claims] or ["accuracy"]

    return RunPlan(
        dataset_name=str(spec.dataset_name.value) if spec.dataset_name.value is not None else None,
        target=str(spec.target.value) if spec.target.value is not None else None,
        model_family=str(spec.model_family.value) if spec.model_family.value is not None else None,
        split_protocol=split_text,
        test_size=cfg.default_test_size,
        seeds=list(cfg.default_seeds),
        metrics=metrics,
        preprocessing=resolved_pre,
        hyperparameters=resolved_hps,
        assumptions=list(assumptions),
    )


def evaluate_completeness(
    spec: PaperSpec,
    *,
    config: VdrpConfig | None = None,
) -> GateResult:
    """Check blocking fields and either pause (blocked=True) or build the Stage 4 plan."""
    cfg = config or load_config()
    unresolved = find_unresolved_blocking_fields(spec)
    defaults, assumptions = _build_defaults_and_assumptions(spec, cfg)

    if cfg.completeness_gate and unresolved:
        return GateResult(
            blocked=True,
            unresolved_blocking=unresolved,
            defaults_applied=defaults,
            assumptions=assumptions,
            plan=None,
        )

    if not cfg.completeness_gate and unresolved:
        assumptions.append(
            f"Completeness gate disabled (ablation); proceeding despite unresolved: {', '.join(unresolved)}."
        )

    plan = build_plan(spec, cfg, assumptions)
    return GateResult(
        blocked=False,
        unresolved_blocking=unresolved,
        defaults_applied=defaults,
        assumptions=assumptions,
        plan=plan,
    )


def apply_human_edit(
    spec: PaperSpec,
    field_path: str,
    new_value: Any,
    *,
    db_path: Path | str | None = None,
    run_id: str | None = None,
) -> PaperSpec:
    """Apply a user correction tagged HUMAN_PROVIDED and log it to SQLite."""
    updated = spec.model_copy(deep=True)
    old_value: Any = None

    simple_fields = {
        "dataset_name",
        "dataset_link",
        "n_samples",
        "target",
        "model_family",
        "split",
        "seed",
    }
    if field_path in simple_fields:
        old_field: SpecField = getattr(updated, field_path)
        old_value = old_field.value
        setattr(
            updated,
            field_path,
            SpecField(value=new_value, status="HUMAN_PROVIDED", evidence=old_field.evidence),
        )
    elif field_path.startswith("hyperparameters."):
        hp_name = field_path.split(".", 1)[1]
        prev = updated.hyperparameters.get(hp_name)
        old_value = prev.value if prev is not None else None
        updated.hyperparameters[hp_name] = SpecField(
            value=new_value,
            status="HUMAN_PROVIDED",
            evidence=prev.evidence if prev is not None else [],
        )
    elif field_path in {"primary_claim.value", "claims[0].value"}:
        if not updated.claims:
            raise ValueError("Cannot edit primary claim value when spec.claims is empty.")
        prev = updated.claims[0].value
        old_value = prev.value
        updated.claims[0].value = SpecField(
            value=new_value,
            status="HUMAN_PROVIDED",
            evidence=prev.evidence,
        )
    elif field_path in {"primary_claim.averaging", "claims[0].averaging"}:
        if not updated.claims:
            raise ValueError("Cannot edit primary claim averaging when spec.claims is empty.")
        prev = updated.claims[0].averaging
        old_value = prev.value
        updated.claims[0].averaging = SpecField(
            value=new_value,
            status="HUMAN_PROVIDED",
            evidence=prev.evidence,
        )
    else:
        raise ValueError(f"Unsupported field path for human edit: '{field_path}'")

    if db_path is not None and run_id is not None:
        save_spec(db_path, run_id, updated)
        log_event(
            db_path,
            run_id,
            "human_edit",
            {"field": field_path, "old_value": old_value, "new_value": new_value},
        )

    return updated
