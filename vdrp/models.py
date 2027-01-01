"""Pydantic data schemas for VDRP (VDRP_BUILD_SPEC.md section 7)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field as PydanticField

Status = Literal[
    "CONFIRMED",
    "UNCERTAIN",
    "MISSING",
    "CONFLICTING",
    "HUMAN_PROVIDED",
]

MetricName = Literal[
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auroc",
]

EventType = Literal["rule_fired", "human_edit", "warning"]
RunMode = Literal["interactive", "unattended"]


class Evidence(BaseModel):
    """Exact quote and page number supporting an extracted field."""

    model_config = ConfigDict(extra="forbid")

    page: int | None = None
    quote: str | None = None


class Field(BaseModel):
    """One extracted specification field with provenance and status tag."""

    model_config = ConfigDict(extra="forbid")

    value: Any | None = None
    status: Status = "MISSING"
    evidence: list[Evidence] = PydanticField(default_factory=list)
    candidates: list[Any] = PydanticField(default_factory=list)


class Claim(BaseModel):
    """One numeric performance claim reported in the paper."""

    model_config = ConfigDict(extra="forbid")

    metric: MetricName
    value: Field
    averaging: Field = PydanticField(default_factory=Field)


class PaperSpec(BaseModel):
    """Structured paper specification extracted in Stage 2."""

    model_config = ConfigDict(extra="forbid")

    title: str
    in_scope: bool
    scope_reason: str = ""
    dataset_name: Field = PydanticField(default_factory=Field)
    dataset_link: Field = PydanticField(default_factory=Field)
    n_samples: Field = PydanticField(default_factory=Field)
    target: Field = PydanticField(default_factory=Field)
    model_family: Field = PydanticField(default_factory=Field)
    hyperparameters: dict[str, Field] = PydanticField(default_factory=dict)
    preprocessing: list[Field] = PydanticField(default_factory=list)
    split: Field = PydanticField(default_factory=Field)
    seed: Field = PydanticField(default_factory=Field)
    claims: list[Claim] = PydanticField(default_factory=list)  # first item is primary

    def to_claim_free_dict(self) -> dict[str, Any]:
        """Return spec without claimed metric values (for codegen and repair).

        Enforces Non-Negotiable Rule 2: never expose claimed metric values to
        the code writer or repairer.
        """
        return self.model_dump(exclude={"claims"})
