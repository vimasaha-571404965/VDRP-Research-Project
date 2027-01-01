from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, List


class FieldStatus(Enum):
    CONFIRMED = "CONFIRMED"
    UNCERTAIN = "UNCERTAIN"
    MISSING = "MISSING"
    CONFLICTING = "CONFLICTING"


@dataclass
class Field:
    """A field extracted from a paper with evidence tracking."""
    value: Optional[object] = None
    status: FieldStatus = FieldStatus.MISSING
    page: Optional[int] = None
    quote: Optional[str] = None


@dataclass
class PaperSpec:
    """Specifications extracted from an ML paper."""
    task: str = "classification"
    dataset: str = ""
    preprocessing: str = ""
    split: str = "train/test"
    model: str = ""
    hyperparameters: dict = field(default_factory=dict)
    seed: int = 42
    metric: str = ""
    claim: Optional[object] = None
    assumptions: list[str] = field(default_factory=list)


@dataclass
class Claim:
    """A numeric claim from a paper."""
    metric: str
    value: float
    unit: Optional[str] = None
    split: Optional[str] = None
    evidence: Optional[str] = None


@dataclass
class ExecResult:
    """Result of sandboxed execution."""
    exit_code: int = 0
    logs: str = ""
    runtime: float = 0.0
    metrics: dict = field(default_factory=dict)


@dataclass
class AuditFinding:
    """A finding from static code audit."""
    rule: str
    severity: str
    file: str
    line: int = 0
    explanation: str = ""


@dataclass
class Verdict:
    """The final verdict after comparison."""
    label: str  # e.g. CONSISTENT, INCONSISTENT
    claimed: float
    reproduced: dict  # mean and spread
    difference: float
    assumptions: list[str] = field(default_factory=list)
    findings: list[AuditFinding] = field(default_factory=list)
    tokens: int = 0


@dataclass
class RunState:
    """Mutable state passed through pipeline stages."""
    paper: Optional[object] = None  # parsed PDF data
    spec: Optional[PaperSpec] = None
    gap_report: Optional[object] = None
    plan: Optional[object] = None
    generated_code: Optional[str] = None
    audit_report: Optional[AuditReport] = None
    exec_result: Optional[ExecResult] = None
    verdict: Optional[Verdict] = None
    error: Optional[str] = None


@dataclass
class AuditReport:
    """Report from static code audit."""
    findings: list[AuditFinding] = field(default_factory=list)
    clean: bool = True