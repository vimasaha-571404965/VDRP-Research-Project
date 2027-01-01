"""Phase 3 tests: percentage comparison, tolerance edges, and verdict rules R1-R7."""

from __future__ import annotations

from pathlib import Path

from vdrp.compare import compare_claim, to_percentage
from vdrp.db import create_run, get_events, init_db
from vdrp.models import Claim, Field, PaperSpec
from vdrp.verdict import REQUIRED_DISCLAIMERS, decide_verdict


def _complete_spec(
    *,
    in_scope: bool = True,
    scope_reason: str = "",
    claims: list[Claim] | None = None,
    dataset_status: str = "CONFIRMED",
) -> PaperSpec:
    if claims is None:
        claims = [Claim(metric="accuracy", value=Field(value=95.0, status="CONFIRMED"))]
    return PaperSpec(
        title="Test Paper",
        in_scope=in_scope,
        scope_reason=scope_reason,
        dataset_name=Field(value="iris", status=dataset_status),  # type: ignore[arg-type]
        target=Field(value="target", status="CONFIRMED"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        claims=claims,
    )


def _harness_metrics(acc_mean: float, f1_mean: float | None = None) -> dict:
    metrics: dict = {"accuracy": {"scores": [acc_mean], "mean": acc_mean, "std": 0.0}}
    if f1_mean is not None:
        metrics["f1"] = {"scores": [f1_mean], "mean": f1_mean, "std": 0.0}
    return {"metric": "accuracy", "mean": acc_mean, "std": 0.0, "metrics": metrics}


def test_to_percentage_and_multi_seed_summary():
    assert to_percentage(0.95) == 95.0
    assert to_percentage(95.0) == 95.0
    assert to_percentage(0.5, scale="percent") == 0.5
    assert to_percentage(0.5, scale="ratio") == 50.0

    cmp = compare_claim(
        metric="accuracy",
        claimed=0.95,
        reproduced_scores=[94.0, 95.0, 96.0],
        tolerance_pp=2.0,
        claimed_scale="auto",
        reproduced_scale="percent",
    )
    assert cmp.claimed_pct == 95.0
    assert cmp.reproduced_mean_pct == 95.0
    assert cmp.reproduced_std_pct == 1.0
    assert cmp.abs_diff_pct == 0.0
    assert cmp.within_tolerance is True
    assert cmp.within_tolerance_by_pp == {"1": True, "2": True, "5": True}


def test_tolerance_edges_exact_2_0_passes_and_2_01_fails():
    exact = compare_claim(
        metric="accuracy",
        claimed=93.2,
        reproduced_mean=95.2,
        tolerance_pp=2.0,
        claimed_scale="percent",
        reproduced_scale="percent",
    )
    assert exact.abs_diff_pct == 2.0
    assert exact.within_tolerance is True
    assert exact.within_tolerance_by_pp == {"1": False, "2": True, "5": True}

    over = compare_claim(
        metric="accuracy",
        claimed=93.2,
        reproduced_mean=95.21,
        tolerance_pp=2.0,
        claimed_scale="percent",
        reproduced_scale="percent",
    )
    assert over.abs_diff_pct == 2.01
    assert over.within_tolerance is False
    assert over.within_tolerance_by_pp == {"1": False, "2": False, "5": True}


def test_rule_r1_outside_scope():
    report = decide_verdict(
        _complete_spec(in_scope=False, scope_reason="Requires GPU BERT fine-tuning"),
        real_dataset_available=False,
        executed_ok=False,
    )
    assert report.rule_fired == "R1"
    assert report.verdict == "NOT_ASSESSABLE"
    assert report.disclaimers == REQUIRED_DISCLAIMERS


def test_rule_r2_blocking_field_unresolved():
    # Dataset status UNCERTAIN -> blocked by R2 even if dataset unavailable
    spec = _complete_spec(dataset_status="UNCERTAIN")
    report = decide_verdict(spec, real_dataset_available=False, executed_ok=False)
    assert report.rule_fired == "R2"
    assert report.verdict == "INSUFFICIENT_SPECIFICATION"
    assert "dataset_name" in report.rule_inputs["unresolved_blocking_fields"]


def test_rule_r3_real_dataset_unavailable_and_synthetic_blocked():
    r_unavail = decide_verdict(
        _complete_spec(), real_dataset_available=False, executed_ok=True, harness_metrics=_harness_metrics(95.0)
    )
    assert r_unavail.rule_fired == "R3"
    assert r_unavail.verdict == "NOT_ASSESSABLE"

    r_synth = decide_verdict(
        _complete_spec(),
        real_dataset_available=True,
        is_synthetic_data=True,
        executed_ok=True,
        harness_metrics=_harness_metrics(95.0),
    )
    assert r_synth.rule_fired == "R3"
    assert r_synth.verdict == "NOT_ASSESSABLE"
    assert "synthetic" in r_synth.reason.lower()


def test_rule_r4_implementation_failure():
    report = decide_verdict(
        _complete_spec(),
        real_dataset_available=True,
        executed_ok=False,
        failure_reason="SyntaxError after 2 repairs",
    )
    assert report.rule_fired == "R4"
    assert report.verdict == "IMPLEMENTATION_FAILURE"

    # Also R4 if executed_ok=True but no claimed metric exists in harness output
    missing_metric = decide_verdict(
        _complete_spec(claims=[Claim(metric="auroc", value=Field(value=95.0, status="CONFIRMED"))]),
        real_dataset_available=True,
        executed_ok=True,
        harness_metrics=_harness_metrics(95.0),
    )
    assert missing_metric.rule_fired == "R4"
    assert missing_metric.verdict == "IMPLEMENTATION_FAILURE"


def test_rule_r5_all_claims_consistent_and_logs_event(tmp_path: Path):
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-r5", "hash", "interactive")

    spec = _complete_spec(
        dataset_status="HUMAN_PROVIDED",
        claims=[
            Claim(metric="accuracy", value=Field(value=95.0, status="CONFIRMED")),
            Claim(metric="f1", value=Field(value=94.0, status="CONFIRMED")),
        ],
    )
    report = decide_verdict(
        spec,
        real_dataset_available=True,
        executed_ok=True,
        harness_metrics=_harness_metrics(93.5, 95.5),
        tolerance_pp=2.0,
        assumptions=["Seeds 0..4 default used"],
        tokens_used=1234,
        db_path=db_path,
        run_id="run-r5",
    )
    assert report.rule_fired == "R5"
    assert report.verdict == "CONSISTENT"
    assert report.human_assisted is True  # auto-detected from HUMAN_PROVIDED
    assert report.tokens_used == 1234
    assert report.assumptions == ["Seeds 0..4 default used"]
    assert report.disclaimers == REQUIRED_DISCLAIMERS

    events = get_events(db_path, "run-r5")
    assert len(events) == 1
    assert events[0]["type"] == "rule_fired"


def test_rule_r6_some_claims_within_tolerance():
    spec = _complete_spec(
        claims=[
            Claim(metric="accuracy", value=Field(value=95.0, status="CONFIRMED")),
            Claim(metric="f1", value=Field(value=95.0, status="CONFIRMED")),
        ]
    )
    report = decide_verdict(
        spec,
        real_dataset_available=True,
        executed_ok=True,
        harness_metrics=_harness_metrics(94.0, 88.0),  # acc matches, f1 misses
        tolerance_pp=2.0,
    )
    assert report.rule_fired == "R6"
    assert report.verdict == "PARTIALLY_CONSISTENT"
    assert report.human_assisted is False


def test_rule_r7_no_claim_within_tolerance():
    report = decide_verdict(
        _complete_spec(claims=[Claim(metric="accuracy", value=Field(value=95.0, status="CONFIRMED"))]),
        real_dataset_available=True,
        executed_ok=True,
        harness_metrics=_harness_metrics(92.99),  # diff = 2.01 > 2.0
        tolerance_pp=2.0,
    )
    assert report.rule_fired == "R7"
    assert report.verdict == "INCONSISTENT"
    assert report.comparisons[0].abs_diff_pct == 2.01
