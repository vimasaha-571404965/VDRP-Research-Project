"""Standalone methodology auditor for ML classification scripts (rules A1-A7).

Used on baseline scripts and Experiment E3 (VDRP_BUILD_SPEC.md section 10).
Note: Static AST rules can miss leakage hidden inside helper functions or unusual code.
"""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from vdrp.models import PaperSpec

logger = logging.getLogger(__name__)

Severity = Literal["Critical", "Major", "Warning"]

AUDITOR_LIMITATION = (
    "Simple static AST rules can miss leakage hidden inside helper functions or unusual dynamic code."
)

SELECTOR_AND_RESAMPLER_CLASSES = {
    "SelectKBest",
    "SelectPercentile",
    "SelectFromModel",
    "RFE",
    "RFECV",
    "VarianceThreshold",
    "PCA",
    "TruncatedSVD",
    "SMOTE",
    "BorderlineSMOTE",
    "ADASYN",
    "RandomOverSampler",
    "RandomUnderSampler",
    "SMOTETomek",
    "SMOTEENN",
    "NearMiss",
    "TomekLinks",
}

METRIC_FUNCTIONS: dict[str, str] = {
    "accuracy_score": "accuracy",
    "precision_score": "precision",
    "recall_score": "recall",
    "f1_score": "f1",
    "roc_auc_score": "auroc",
}

AVERAGED_METRICS = {"precision_score", "recall_score", "f1_score"}


class AuditFinding(BaseModel):
    """One violation reported by the methodology auditor."""

    rule_id: Literal["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    severity: Severity
    line: int
    explanation: str


class AuditReport(BaseModel):
    """Full output of auditing one standalone Python script."""

    findings: list[AuditFinding] = Field(default_factory=list)
    limitation: str = AUDITOR_LIMITATION

    @property
    def clean(self) -> bool:
        return len(self.findings) == 0


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _receiver_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return node.func.value.id
    return None


def _is_train_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return "train" in node.id.lower()
    return False


def _is_test_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return "test" in node.id.lower()
    return False


def _is_full_data_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if "train" in low or "test" in low or "val" in low:
            return False
        return low in {"x", "x_all", "x_full", "features", "data", "df"} or low.startswith("x_")
    return False


def _collect_var_classes(tree: ast.AST) -> dict[str, str]:
    classes: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cname = _call_name(node.value)
            if cname is None:
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    classes[tgt.id] = cname
    return classes


def _find_split_line(tree: ast.AST) -> int | None:
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "train_test_split":
            lines.append(node.lineno)
    return min(lines) if lines else None


def _parse_expected_test_size(spec: PaperSpec | None, default_test_size: float) -> float | None:
    if spec is None or spec.split.value is None:
        return default_test_size
    text = str(spec.split.value).strip().lower()
    ratio_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    if ratio_match:
        first = float(ratio_match.group(1))
        second = float(ratio_match.group(2))
        if first > 1 and second > 1 and abs((first + second) - 100.0) < 1e-6:
            return second / 100.0
    ts_match = re.search(r"test_size\s*=\s*(0?\.\d+)", text)
    if ts_match:
        return float(ts_match.group(1))
    return default_test_size


def _get_kwarg(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _check_a1_and_a4(
    tree: ast.AST,
    split_line: int | None,
    var_classes: dict[str, str],
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        method = _call_name(node)
        if method not in {"fit", "fit_transform", "fit_resample"}:
            continue
        receiver = _receiver_name(node)
        cls_name = var_classes.get(receiver or "", "")
        if cls_name == "" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
            cls_name = _call_name(node.func.value) or ""

        first_arg = node.args[0] if node.args else None
        before_split = split_line is not None and node.lineno < split_line
        on_full = first_arg is not None and _is_full_data_arg(first_arg)

        if cls_name in SELECTOR_AND_RESAMPLER_CLASSES or method == "fit_resample":
            if before_split or on_full:
                findings.append(
                    AuditFinding(
                        rule_id="A4",
                        severity="Critical",
                        line=node.lineno,
                        explanation=(
                            f"Feature selection/resampling ('{cls_name or receiver}.{method}') "
                            "is fitted on full data before the train/test split."
                        ),
                    )
                )
        elif method in {"fit", "fit_transform"} and (before_split or on_full):
            if split_line is not None:
                findings.append(
                    AuditFinding(
                        rule_id="A1",
                        severity="Critical",
                        line=node.lineno,
                        explanation=(
                            f"'{receiver or cls_name or 'object'}.{method}' runs on full data "
                            f"before train_test_split (line {split_line})."
                        ),
                    )
                )
    return findings


def _check_a2_train_scoring(tree: ast.AST) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    train_preds: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _call_name(node.value) in {"predict", "predict_proba"}:
                if node.value.args and _is_train_expr(node.value.args[0]):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            train_preds.add(tgt.id)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        if cname == "score" and isinstance(node.func, ast.Attribute):
            if any(_is_train_expr(arg) for arg in node.args):
                findings.append(
                    AuditFinding(
                        rule_id="A2",
                        severity="Critical",
                        line=node.lineno,
                        explanation="Model .score() is called on training data.",
                    )
                )
        elif cname in METRIC_FUNCTIONS:
            uses_train_y = any(_is_train_expr(arg) for arg in node.args)
            uses_train_pred = any(
                isinstance(arg, ast.Name) and arg.id in train_preds for arg in node.args
            )
            if uses_train_y or uses_train_pred:
                findings.append(
                    AuditFinding(
                        rule_id="A2",
                        severity="Critical",
                        line=node.lineno,
                        explanation=f"Metric '{cname}' is evaluated on training data.",
                    )
                )
    return findings


def _check_a3_test_size(
    tree: ast.AST,
    spec: PaperSpec | None,
    default_test_size: float,
) -> list[AuditFinding]:
    expected = _parse_expected_test_size(spec, default_test_size)
    if expected is None:
        return []
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node) != "train_test_split":
            continue
        ts_node = _get_kwarg(node, "test_size")
        if isinstance(ts_node, ast.Constant) and isinstance(ts_node.value, (int, float)):
            actual = float(ts_node.value)
            if abs(actual - expected) > 1e-6:
                findings.append(
                    AuditFinding(
                        rule_id="A3",
                        severity="Major",
                        line=node.lineno,
                        explanation=(
                            f"train_test_split uses test_size={actual}, "
                            f"which differs from expected {expected}."
                        ),
                    )
                )
    return findings


def _check_a5_metric_and_averaging(tree: ast.AST, spec: PaperSpec | None) -> list[AuditFinding]:
    if spec is None or not spec.claims:
        return []
    primary = spec.claims[0]
    expected_metric = primary.metric
    expected_avg = (
        str(primary.averaging.value).strip().lower()
        if primary.averaging.value is not None
        and primary.averaging.status in {"CONFIRMED", "HUMAN_PROVIDED"}
        else None
    )

    findings: list[AuditFinding] = []
    metric_calls: list[tuple[int, str, ast.Call]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in METRIC_FUNCTIONS:
                metric_calls.append((node.lineno, cname, node))

    if metric_calls:
        seen_metrics = {METRIC_FUNCTIONS[name] for _, name, _ in metric_calls}
        if expected_metric not in seen_metrics:
            line, first_name, _ = metric_calls[0]
            findings.append(
                AuditFinding(
                    rule_id="A5",
                    severity="Major",
                    line=line,
                    explanation=(
                        f"Script computes '{first_name}' ({METRIC_FUNCTIONS[first_name]}) "
                        f"instead of expected primary metric '{expected_metric}'."
                    ),
                )
            )

    if expected_avg:
        for line, cname, call in metric_calls:
            if cname not in AVERAGED_METRICS:
                continue
            avg_node = _get_kwarg(call, "average")
            if isinstance(avg_node, ast.Constant) and isinstance(avg_node.value, str):
                actual_avg = avg_node.value.strip().lower()
                if actual_avg != expected_avg:
                    findings.append(
                        AuditFinding(
                            rule_id="A5",
                            severity="Major",
                            line=line,
                            explanation=(
                                f"'{cname}' uses average='{actual_avg}', "
                                f"which differs from spec average='{expected_avg}'."
                            ),
                        )
                    )
    return findings


def _check_a6_target_leak(tree: ast.AST, spec: PaperSpec | None) -> list[AuditFinding]:
    target_names: set[str] = set()
    if spec is not None and spec.target.value is not None:
        target_names.add(str(spec.target.value))

    # Also infer target column from assignments like `y = df["target"]`
    y_vars: set[str] = {"y"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Subscript):
            if any(isinstance(t, ast.Name) and t.id == "y" for t in node.targets):
                if isinstance(node.value.slice, ast.Constant) and isinstance(node.value.slice.value, str):
                    target_names.add(node.value.slice.value)

    if not target_names:
        return []

    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            # Case 1: X = df[["f1", "target"]]
            if isinstance(tgt, ast.Name) and tgt.id.lower() in {"x", "features"}:
                if isinstance(node.value, ast.Subscript) and isinstance(node.value.slice, ast.List):
                    for elt in node.value.slice.elts:
                        if isinstance(elt, ast.Constant) and elt.value in target_names:
                            findings.append(
                                AuditFinding(
                                    rule_id="A6",
                                    severity="Critical",
                                    line=node.lineno,
                                    explanation=f"Target column '{elt.value}' is included in feature matrix '{tgt.id}'.",
                                )
                            )
                # Case 2: X = df or X = df.copy() without dropping target
                elif isinstance(node.value, ast.Name) and node.value.id.lower() in {"df", "data", "frame"}:
                    findings.append(
                        AuditFinding(
                            rule_id="A6",
                            severity="Critical",
                            line=node.lineno,
                            explanation=f"Feature matrix '{tgt.id}' is assigned the full dataframe '{node.value.id}' without dropping target.",
                        )
                    )
                elif (
                    isinstance(node.value, ast.Call)
                    and _call_name(node.value) == "copy"
                    and isinstance(node.value.func, ast.Attribute)
                    and isinstance(node.value.func.value, ast.Name)
                    and node.value.func.value.id.lower() in {"df", "data", "frame"}
                ):
                    findings.append(
                        AuditFinding(
                            rule_id="A6",
                            severity="Critical",
                            line=node.lineno,
                            explanation=f"Feature matrix '{tgt.id}' copies full dataframe without dropping target.",
                        )
                    )

            # Case 3: X["leak"] = df["target"] or X["leak"] = y
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                if tgt.value.id.lower() in {"x", "features"}:
                    if isinstance(node.value, ast.Name) and node.value.id in y_vars:
                        findings.append(
                            AuditFinding(
                                rule_id="A6",
                                severity="Critical",
                                line=node.lineno,
                                explanation=f"Target variable '{node.value.id}' is copied into features '{tgt.value.id}'.",
                            )
                        )
                    elif (
                        isinstance(node.value, ast.Subscript)
                        and isinstance(node.value.slice, ast.Constant)
                        and node.value.slice.value in target_names
                    ):
                        findings.append(
                            AuditFinding(
                                rule_id="A6",
                                severity="Critical",
                                line=node.lineno,
                                explanation=(
                                    f"Target column '{node.value.slice.value}' is copied into "
                                    f"features '{tgt.value.id}'."
                                ),
                            )
                        )
    return findings


def _check_a7_seed(tree: ast.AST) -> list[AuditFinding]:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw_name in ("random_state", "seed"):
            kw_val = _get_kwarg(node, kw_name)
            if kw_val is not None and not (isinstance(kw_val, ast.Constant) and kw_val.value is None):
                return []
        cname = _call_name(node)
        if cname in {"seed", "default_rng", "set_seed"} and node.args:
            arg0 = node.args[0]
            if not (isinstance(arg0, ast.Constant) and arg0.value is None):
                return []
    return [
        AuditFinding(
            rule_id="A7",
            severity="Warning",
            line=1,
            explanation="No random seed (random_state / np.random.seed / random.seed) found in script.",
        )
    ]


def audit_script(
    code: str,
    spec: PaperSpec | None = None,
    *,
    default_test_size: float = 0.2,
    enabled: bool = True,
) -> AuditReport:
    """Run static methodology rules A1-A7 against a standalone Python training script."""
    if not enabled:
        return AuditReport(findings=[])
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        logger.warning("Cannot audit script with SyntaxError at line %s: %s", exc.lineno, exc.msg)
        return AuditReport(
            findings=[
                AuditFinding(
                    rule_id="A7",
                    severity="Warning",
                    line=exc.lineno or 1,
                    explanation=f"Script could not be parsed (SyntaxError: {exc.msg}).",
                )
            ]
        )

    split_line = _find_split_line(tree)
    var_classes = _collect_var_classes(tree)
    findings: list[AuditFinding] = []
    findings.extend(_check_a1_and_a4(tree, split_line, var_classes))
    findings.extend(_check_a2_train_scoring(tree))
    findings.extend(_check_a3_test_size(tree, spec, default_test_size))
    findings.extend(_check_a5_metric_and_averaging(tree, spec))
    findings.extend(_check_a6_target_leak(tree, spec))
    findings.extend(_check_a7_seed(tree))

    severity_rank = {"Critical": 0, "Major": 1, "Warning": 2}
    findings.sort(key=lambda f: (severity_rank.get(f.severity, 3), f.line, f.rule_id))
    return AuditReport(findings=findings)


def audit_file(
    script_path: Path | str,
    spec_path: Path | str | None = None,
    *,
    default_test_size: float = 0.2,
) -> AuditReport:
    """Load a script file and optional spec.json, then run A1-A7."""
    code = Path(script_path).read_text(encoding="utf-8")
    spec = PaperSpec.model_validate_json(Path(spec_path).read_text(encoding="utf-8")) if spec_path else None
    return audit_script(code, spec, default_test_size=default_test_size)
