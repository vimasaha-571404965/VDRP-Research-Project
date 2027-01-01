"""Tests for milestone 0: schemas, LLM client, and token ledger."""
import pytest

from vdrp.schemas import Field, FieldStatus, PaperSpec, Claim, ExecResult, AuditFinding, Verdict, RunState
from vdrp.llm.client import FakeLLMClient, RealLLMClient, get_client, log_tokens, get_token_usage


def test_field_creation():
    """Field can be created with all attributes."""
    f = Field(value=0.85, status=FieldStatus.CONFIRMED, page=3, quote="some quote")
    assert f.value == 0.85
    assert f.status == FieldStatus.CONFIRMED
    assert f.page == 3
    assert f.quote == "some quote"


def test_field_missing():
    """Field with MISSING status has None value."""
    f = Field(value=None, status=FieldStatus.MISSING, page=None, quote=None)
    assert f.value is None
    assert f.status == FieldStatus.MISSING


def test_paperspec_creation():
    """PaperSpec can be created with required fields."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        preprocessing="normalize",
        split="train/test",
        model="logistic regression",
        hyperparameters={"C": 1.0},
        seed=42,
        metric="accuracy",
    )
    assert spec.task == "classification"
    assert spec.dataset == "iris"
    assert spec.metric == "accuracy"


def test_claim_creation():
    """Claim can be created with all attributes."""
    c = Claim(metric="accuracy", value=0.95, unit="%", split="test", evidence="paper section 4")
    assert c.metric == "accuracy"
    assert c.value == 0.95
    assert c.unit == "%"
    assert c.split == "test"


def test_exec_result_creation():
    """ExecResult can be created."""
    r = ExecResult(exit_code=0, logs="", runtime=1.5, metrics={"accuracy": 0.93})
    assert r.exit_code == 0
    assert r.runtime == 1.5


def test_audit_finding_creation():
    """AuditFinding can be created."""
    f = AuditFinding(
        rule="fit before split",
        severity="important",
        file="model.py",
        line=10,
        explanation="Model fits on all data before train/test split",
    )
    assert f.rule == "fit before split"
    assert f.severity == "important"


def test_verdict_creation():
    """Verdict can be created."""
    finding = AuditFinding(
        rule="fit before split",
        severity="important",
        file="model.py",
        line=10,
        explanation="Model fits on all data before train/test split",
    )
    v = Verdict(
        label="CONSISTENT",
        claimed=0.95,
        reproduced={"mean": 0.93, "spread": 0.02},
        difference=0.02,
        assumptions=[],
        findings=[finding],
        tokens=150,
    )
    assert v.label == "CONSISTENT"
    assert v.claimed == 0.95


def test_fake_llm_client():
    """Fake LLM client returns 0 tokens and structured responses."""
    client = FakeLLMClient()
    response, tokens = client.chat([{"role": "user", "content": "hello"}])
    assert tokens == 0
    assert response is not None

    response2, tokens2 = client.complete("test prompt")
    assert tokens2 == 0


def test_real_llm_client():
    """Real LLM client is available."""
    client = RealLLMClient()
    # Should not crash, just returns unavailable
    response, tokens = client.chat([{"role": "user", "content": "hello"}])
    assert tokens == 0


def test_get_client_fake():
    """get_client returns FakeLLMClient when fake=True."""
    client = get_client(fake=True)
    assert hasattr(client, "chat")
    assert hasattr(client, "complete")


def test_get_token_usage():
    """Token usage tracking works."""
    log_tokens("test_stage", 25)
    usage = get_token_usage()
    assert usage["total"] == 25
    assert "test_stage" in usage["per_stage"]
    assert usage["per_stage"]["test_stage"] == 25


def test_log_tokens_accumulation():
    """Token usage accumulates across calls."""
    from vdrp.llm.client import token_ledger as _ledger
    _ledger["total"] = 0
    _ledger["per_stage"] = {}
    log_tokens("stage_a", 10)
    log_tokens("stage_a", 20)
    log_tokens("stage_b", 5)
    usage = get_token_usage()
    assert usage["total"] == 35
    assert usage["per_stage"]["stage_a"] == 30
    assert usage["per_stage"]["stage_b"] == 5