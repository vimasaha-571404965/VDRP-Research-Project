"""Phase 6 tests: static checks, claim hiding, bounded repair with unified diffs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from vdrp.codegen import generate_and_verify_with_repair, generate_model_code, repair_model_code
from vdrp.config import VdrpConfig
from vdrp.llm.gateway import LLMGateway
from vdrp.models import Claim, Field, PaperSpec
from vdrp.sandbox.docker_runner import SandboxResult
from vdrp.static_checks import check_generated_code

CLEAN_MODEL_CODE = """
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(seed: int):
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(random_state=seed)),
    ])
"""

BROKEN_SYNTAX_CODE = """
from sklearn.linear_model import LogisticRegression
def build_pipeline(seed: int)
    return LogisticRegression(random_state=seed)
"""


def _fake_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )


class RecordingFakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.prompts.append(kwargs["messages"][0]["content"])
        return _fake_reply(self.responses.pop(0))


def _spec_with_secret_claim() -> PaperSpec:
    return PaperSpec(
        title="Claim Hiding Test",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED"),
        target=Field(value="species", status="CONFIRMED"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(value=97.43, status="CONFIRMED"),
            )
        ],
    )


def test_static_checks_accept_clean_pipeline():
    res = check_generated_code(CLEAN_MODEL_CODE)
    assert res.ok is True
    assert res.errors == []


def test_static_checks_reject_unsafe_imports_calls_and_bad_contract():
    bad_samples = [
        "import os\ndef build_pipeline(seed): pass\n",
        "import subprocess\ndef build_pipeline(seed): pass\n",
        "import urllib.request\ndef build_pipeline(seed): pass\n",
        "def build_pipeline(seed):\n    open('x.txt', 'w')\n",
        "def build_pipeline(seed):\n    eval('1+1')\n",
        "def build_pipeline(seed):\n    exec('x=1')\n",
        "import pandas as pd\ndef build_pipeline(seed):\n    pd.read_csv('a.csv')\n",
        "def wrong_name(seed):\n    return None\n",
        "def build_pipeline():\n    return None\n",
        BROKEN_SYNTAX_CODE,
    ]
    for sample in bad_samples:
        res = check_generated_code(sample)
        assert res.ok is False, f"Expected static check failure for:\n{sample}"
        assert len(res.errors) >= 1


def test_claim_values_never_appear_in_codegen_or_repair_prompts(tmp_path: Path):
    spec = _spec_with_secret_claim()
    client = RecordingFakeClient([
        f"```python\n{CLEAN_MODEL_CODE}\n```",
        f"Added missing colon.\n```python\n{CLEAN_MODEL_CODE}\n```",
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=VdrpConfig(cache_dir=str(tmp_path / "cache")),
    )

    generate_model_code(spec, "rows: 150\ntarget: species", gw)
    repair_model_code(BROKEN_SYNTAX_CODE, "SyntaxError: expected ':'", spec, gw)

    assert len(client.prompts) == 2
    for prompt in client.prompts:
        assert "97.43" not in prompt
        assert '"claims"' not in prompt


def test_planted_syntax_error_repaired_with_diff_within_2_attempts(tmp_path: Path):
    spec = _spec_with_secret_claim()
    client = RecordingFakeClient([
        f"```python\n{BROKEN_SYNTAX_CODE}\n```",
        f"Added the missing colon after def build_pipeline(seed: int).\n```python\n{CLEAN_MODEL_CODE}\n```",
    ])
    gw = LLMGateway(
        provider="gemini",
        model="fake-gemini",
        client=client,
        config=VdrpConfig(cache_dir=str(tmp_path / "cache"), repair_attempts=2),
    )

    exec_calls: list[int] = []

    def fake_exec(code: str, attempt_n: int, diff: str) -> SandboxResult:
        exec_calls.append(attempt_n)
        # Simulate a real run returning a metric far from 97.43 -> MUST NOT trigger repair!
        return SandboxResult(ok=True, exit_code=0, metrics={"mean": 82.0})

    result = generate_and_verify_with_repair(
        spec,
        "rows: 150\ntarget: species",
        gw,
        execute_fn=fake_exec,
        config=VdrpConfig(cache_dir=str(tmp_path / "cache"), repair_attempts=2),
    )
    assert result.ok is True
    assert len(result.attempts) == 1
    assert "missing colon" in result.attempts[0].diagnosis.lower()
    assert "---" in result.attempts[0].diff and "+++" in result.attempts[0].diff
    assert exec_calls == [1]  # only ran once after repair; never retried on mismatch!


def test_repair_stops_after_max_attempts_and_respects_zero_repairs(tmp_path: Path):
    spec = _spec_with_secret_claim()
    broken_missing_fn = "from sklearn.linear_model import LogisticRegression\n"
    broken_bad_import = "import os\ndef build_pipeline(seed):\n    return None\n"
    client = RecordingFakeClient([
        f"```python\n{BROKEN_SYNTAX_CODE}\n```",
        f"Try 1.\n```python\n{broken_missing_fn}\n```",
        f"Try 2.\n```python\n{broken_bad_import}\n```",
    ])
    cfg = VdrpConfig(cache_dir=str(tmp_path / "cache"), repair_attempts=2)
    gw = LLMGateway(provider="gemini", model="fake-gemini", client=client, config=cfg)

    res = generate_and_verify_with_repair(spec, "rows: 150", gw, config=cfg)
    assert res.ok is False
    assert len(res.attempts) == 2
    assert len(client.prompts) == 3  # 1 codegen + 2 distinct repairs

    # Ablation: repair_attempts=0
    client0 = RecordingFakeClient([f"```python\n{BROKEN_SYNTAX_CODE}\n```"])
    cfg0 = VdrpConfig(cache_dir=str(tmp_path / "cache0"), repair_attempts=0)
    gw0 = LLMGateway(provider="gemini", model="fake-gemini", client=client0, config=cfg0)
    res0 = generate_and_verify_with_repair(spec, "rows: 150", gw0, config=cfg0)
    assert res0.ok is False
    assert len(res0.attempts) == 0
    assert len(client0.prompts) == 1
