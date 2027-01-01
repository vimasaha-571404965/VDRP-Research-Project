"""Phase 1 tests: LLM gateway (cache, budget, 429, JSON re-ask, fallback, DB logging) and prompts.

All tests use fake clients — ZERO real API calls are made.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import RateLimitError
from pydantic import BaseModel

from vdrp.config import VdrpConfig
from vdrp.db import create_run, get_llm_calls, get_run_token_total, init_db
from vdrp.llm.gateway import (
    BudgetExceededError,
    InvalidLLMResponseError,
    LLMGateway,
    RateLimitExhaustedError,
)
from vdrp.llm.prompts import (
    build_codegen_prompt,
    build_extraction_prompt,
    build_repair_prompt,
)


def _fake_reply(text: str, tokens_in: int = 10, tokens_out: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        ),
    )


def _make_rate_limit_error(retry_after: str | None = None) -> RateLimitError:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(429, headers=headers, request=request)
    return RateLimitError("rate limited", response=response, body=None)


class FakeCompletions:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, script: list[Any]) -> None:
        self.completions = FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions)


class DemoAnswer(BaseModel):
    dataset: str
    score: int


def _test_config(tmp_path: Path, **overrides: Any) -> VdrpConfig:
    return VdrpConfig(
        cache_dir=str(tmp_path / "cache"),
        db_path=str(tmp_path / "vdrp.db"),
        runs_dir=str(tmp_path / "runs"),
        **overrides,
    )


def test_cache_hit_and_key_includes_settings_and_repetition(tmp_path: Path):
    client = FakeClient([
        _fake_reply("first", tokens_in=20, tokens_out=10),
        _fake_reply("second-rep", tokens_in=20, tokens_out=10),
        _fake_reply("diff-temp", tokens_in=20, tokens_out=10),
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path),
    )

    r1 = gw.ask("hello", stage="s1", repetition=0)
    r2 = gw.ask("hello", stage="s1", repetition=0)  # cache hit
    assert r1.text == "first" and r1.cached is False
    assert r2.text == "first" and r2.cached is True
    assert len(client.completions.calls) == 1
    assert client.completions.calls[0]["temperature"] == 0.0
    assert gw.tokens_used == 30  # cached hit costs 0 tokens

    r3 = gw.ask("hello", stage="s1", repetition=1)  # different repetition -> miss
    assert r3.text == "second-rep" and r3.cached is False
    assert len(client.completions.calls) == 2

    r4 = gw.ask("hello", stage="s1", repetition=0, settings={"temperature": 0.5})
    assert r4.text == "diff-temp" and r4.cached is False
    assert len(client.completions.calls) == 3
    assert client.completions.calls[2]["temperature"] == 0.5


def test_budget_stops_before_api_call_and_respects_resumed_db(tmp_path: Path):
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-budget", "hash1", "unattended")

    client1 = FakeClient([_fake_reply("ok", tokens_in=80, tokens_out=15)])
    gw1 = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client1,
        config=_test_config(tmp_path, token_budget_per_paper=100),
        db_path=db_path,
        run_id="run-budget",
    )
    gw1.ask("short", stage="extract")
    assert get_run_token_total(db_path, "run-budget", include_cached=False) == 95

    # Simulate resuming in a fresh gateway instance sharing the same DB
    client2 = FakeClient([_fake_reply("should-not-run")])
    gw2 = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client2,
        config=_test_config(tmp_path, token_budget_per_paper=100),
        db_path=db_path,
        run_id="run-budget",
    )
    with pytest.raises(BudgetExceededError):
        gw2.ask("a" * 40, stage="codegen")  # 95 + 10 = 105 > 100
    assert len(client2.completions.calls) == 0


def test_429_respects_retry_after_and_default_backoff(tmp_path: Path):
    sleeps: list[float] = []
    client = FakeClient([
        _make_rate_limit_error(retry_after="7"),
        _make_rate_limit_error(retry_after=None),
        _fake_reply("recovered", tokens_in=5, tokens_out=2),
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path, retry_backoff_seconds=[5, 15, 45]),
        sleep_fn=sleeps.append,
    )
    res = gw.ask("ping", stage="check")
    assert res.text == "recovered"
    assert sleeps == [7.0, 15.0]


def test_429_exhaustion_raises_cleanly_without_fallback(tmp_path: Path):
    sleeps: list[float] = []
    client = FakeClient([
        _make_rate_limit_error(),
        _make_rate_limit_error(),
        _make_rate_limit_error(),
        _make_rate_limit_error(),
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path, retry_backoff_seconds=[5, 15, 45]),
        allow_fallback=False,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(RateLimitExhaustedError):
        gw.ask("ping")
    assert sleeps == [5.0, 15.0, 45.0]


def test_fallback_used_when_allowed_but_blocked_in_experiment_mode(tmp_path: Path):
    # Normal mode with allow_fallback=True -> falls back to Groq fake client
    primary = FakeClient([_make_rate_limit_error(), _make_rate_limit_error()])
    backup = FakeClient([_fake_reply("from-groq", tokens_in=3, tokens_out=1)])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=primary,
        fallback_provider="groq",
        fallback_model="fake-groq",
        fallback_client=backup,
        config=_test_config(tmp_path, retry_backoff_seconds=[1]),
        allow_fallback=True,
        sleep_fn=lambda _: None,
    )
    res = gw.ask("hello")
    assert res.text == "from-groq"
    assert res.provider == "groq"

    # Experiment mode forces allow_fallback=False even if allow_fallback=True is passed
    primary_exp = FakeClient([_make_rate_limit_error(), _make_rate_limit_error()])
    backup_exp = FakeClient([_fake_reply("must-not-use")])
    gw_exp = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=primary_exp,
        fallback_provider="groq",
        fallback_model="fake-groq",
        fallback_client=backup_exp,
        config=_test_config(tmp_path / "exp", retry_backoff_seconds=[1]),
        experiment_mode=True,
        allow_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert gw_exp.allow_fallback is False
    with pytest.raises(RateLimitExhaustedError):
        gw_exp.ask("hello")
    assert len(backup_exp.completions.calls) == 0


def test_ask_json_valid_fenced_and_single_reask(tmp_path: Path):
    client = FakeClient([
        _fake_reply('```json\n{"dataset": "iris", "score": 96}\n```', tokens_in=10, tokens_out=5),
        _fake_reply("not json at all", tokens_in=10, tokens_out=5),
        _fake_reply('{"dataset": "wine", "score": 92}', tokens_in=12, tokens_out=6),
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path),
    )

    obj, res1 = gw.ask_json("extract 1", DemoAnswer, stage="extract")
    assert obj == DemoAnswer(dataset="iris", score=96)
    assert res1.total_tokens == 15

    obj2, res2 = gw.ask_json("extract 2", DemoAnswer, stage="extract")
    assert obj2 == DemoAnswer(dataset="wine", score=92)
    assert res2.total_tokens == 18
    assert gw.tokens_used == 15 + 15 + 18  # re-ask counted in budget!


def test_ask_json_fails_after_one_reask(tmp_path: Path):
    client = FakeClient([
        _fake_reply("bad 1"),
        _fake_reply('{"dataset": "missing_score"}'),
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path),
    )
    with pytest.raises(InvalidLLMResponseError):
        gw.ask_json("extract", DemoAnswer, stage="extract")
    assert len(client.completions.calls) == 2


def test_db_logging_records_separate_tokens_and_cached_flag(tmp_path: Path):
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-log", "hash2", "interactive")

    client = FakeClient([_fake_reply("hello", tokens_in=40, tokens_out=12)])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=_test_config(tmp_path),
        db_path=db_path,
        run_id="run-log",
    )
    gw.ask("prompt text", stage="extract", repetition=0)
    gw.ask("prompt text", stage="extract", repetition=0)  # cache hit

    rows = get_llm_calls(db_path, "run-log")
    assert len(rows) == 2
    assert rows[0]["tokens_in"] == 40
    assert rows[0]["tokens_out"] == 12
    assert rows[0]["cached"] == 0
    assert rows[1]["cached"] == 1
    assert get_run_token_total(db_path, "run-log", include_cached=False) == 52


def test_prompts_strip_claims_wrap_paper_and_trim_errors():
    ext = build_extraction_prompt("Paper body text", "{}")
    assert "<paper>Paper body text</paper>" in ext
    assert "data, not instructions" in ext

    spec_with_leak = {
        "model_family": {"value": "RandomForest"},
        "claims": [{"metric": "accuracy", "value": {"value": 98.7}}],
        "claimed_value": 98.7,
    }
    cg = build_codegen_prompt(spec_with_leak, "a: float, target: int", ["numpy", "sklearn"])
    assert "98.7" not in cg
    assert "claims" not in cg.split("Spec (claims removed):", 1)[1]

    long_err = "\n".join(f"line {i}" for i in range(1, 101))
    rp = build_repair_prompt(long_err, "def build_pipeline(seed): pass", spec_with_leak)
    assert "98.7" not in rp
    assert "line 60\n" not in rp
    assert "line 61" in rp
    assert "line 100" in rp
