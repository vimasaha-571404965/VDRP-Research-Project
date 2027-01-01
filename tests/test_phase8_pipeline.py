"""Phase 8 tests: end-to-end 9-stage pipeline, report generation, review/resume, stop, and UI syntax."""

from __future__ import annotations

import py_compile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf

from vdrp.completeness import apply_human_edit
from vdrp.config import VdrpConfig
from vdrp.db import get_events, get_run, init_db
from vdrp.llm.gateway import LLMGateway
from vdrp.models import Claim, Evidence, Field, PaperSpec
from vdrp.pipeline import continue_after_review, start_run
from vdrp.sandbox.docker_runner import SandboxResult

MODEL_CODE = """
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(seed: int):
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(random_state=seed)),
    ])
"""


def _make_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    lines = [
        "Iris Classification Experiment",
        "Abstract",
        "We evaluate LogisticRegression on the Iris dataset with target species.",
        "Results",
        "Our model achieved 96.0% accuracy across five stratified runs.",
    ]
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=10)
        y += 18
    doc.save(str(path))
    doc.close()
    return path


def _fake_reply(text: str, tokens_in: int = 40, tokens_out: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        ),
    )


class ScriptedClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.prompts.append(kwargs["messages"][0]["content"])
        return _fake_reply(self.responses.pop(0))


def _cfg(tmp_path: Path) -> VdrpConfig:
    return VdrpConfig(
        db_path=str(tmp_path / "vdrp.db"),
        runs_dir=str(tmp_path / "runs"),
        cache_dir=str(tmp_path / "cache"),
    )


def _complete_spec_json() -> str:
    return PaperSpec(
        title="Iris Classification Experiment",
        in_scope=True,
        scope_reason="Tabular classification on CPU",
        dataset_name=Field(value="iris", status="CONFIRMED", evidence=[Evidence(page=1, quote="Iris dataset")]),
        target=Field(value="species", status="CONFIRMED", evidence=[Evidence(page=1, quote="target species")]),
        model_family=Field(
            value="LogisticRegression",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="LogisticRegression")],
        ),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(value=96.0, status="CONFIRMED", evidence=[Evidence(page=1, quote="96.0%")]),
            )
        ],
    ).model_dump_json()


def test_pipeline_full_unattended_run_consistent(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "paper.pdf")
    cfg = _cfg(tmp_path)
    db_path = init_db(cfg.db_path)

    client = ScriptedClient([_complete_spec_json(), f"```python\n{MODEL_CODE}\n```"])
    gw = LLMGateway(provider="gemini", model="fake", client=client, config=cfg, db_path=db_path, run_id="r-ok")

    def fake_exec(code, data_csv, target, attempt_n, diff, plan):
        assert Path(data_csv).exists()
        assert target == "species"
        return SandboxResult(
            ok=True,
            exit_code=0,
            metrics={
                "metric": "accuracy",
                "mean": 96.5,
                "std": 1.1,
                "scores": [95.0, 96.0, 97.0, 97.0, 97.5],
                "metrics": {
                    "accuracy": {
                        "mean": 96.5,
                        "std": 1.1,
                        "scores": [95.0, 96.0, 97.0, 97.0, 97.5],
                    }
                },
            },
        )

    res = start_run(pdf, mode="unattended", config=cfg, gateway=gw, execute_fn=fake_exec, run_id="r-ok")
    assert res.status == "completed"
    assert res.verdict is not None
    assert res.verdict.verdict == "CONSISTENT"
    assert res.verdict.rule_fired == "R5"
    assert res.verdict.human_assisted is False
    assert Path(res.artifact_paths["report_md"]).exists()
    assert Path(res.artifact_paths["report_json"]).exists()
    assert Path(res.artifact_paths["model_code"]).exists()
    assert "96.0" not in client.prompts[1]  # Claim hidden from codegen!
    assert "Consistent is evidence of agreement" in res.markdown_report
    assert get_run(db_path, "r-ok")["verdict"] == "CONSISTENT"


def test_pipeline_interactive_pause_edit_and_resume_human_assisted(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "paper.pdf")
    cfg = _cfg(tmp_path)
    db_path = init_db(cfg.db_path)

    incomplete_json = PaperSpec(
        title="Iris Missing Target",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED", evidence=[Evidence(page=1, quote="Iris dataset")]),
        target=Field(value=None, status="MISSING"),
        model_family=Field(
            value="LogisticRegression",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="LogisticRegression")],
        ),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(value=96.0, status="CONFIRMED", evidence=[Evidence(page=1, quote="96.0%")]),
            )
        ],
    ).model_dump_json()

    client = ScriptedClient([incomplete_json, f"```python\n{MODEL_CODE}\n```"])
    gw = LLMGateway(provider="gemini", model="fake", client=client, config=cfg, db_path=db_path, run_id="r-int")

    paused = start_run(pdf, mode="interactive", config=cfg, gateway=gw, run_id="r-int")
    assert paused.status == "awaiting_review"
    assert paused.gate is not None and "target" in paused.gate.unresolved_blocking
    assert len(client.prompts) == 1  # paused before codegen!

    edited = apply_human_edit(paused.spec, "target", "species", db_path=db_path, run_id="r-int")

    def fake_exec(code, data_csv, target, attempt_n, diff, plan):
        return SandboxResult(
            ok=True,
            exit_code=0,
            metrics={"metric": "accuracy", "mean": 96.0, "std": 0.0, "scores": [96.0], "metrics": {"accuracy": {"mean": 96.0, "std": 0.0, "scores": [96.0]}}},
        )

    done = continue_after_review(paused, edited, config=cfg, gateway=gw, execute_fn=fake_exec)
    assert done.status == "completed"
    assert done.verdict is not None
    assert done.verdict.verdict == "CONSISTENT"
    assert done.verdict.human_assisted is True
    assert get_run(db_path, "r-int")["human_assisted"] == 1
    assert any(e["type"] == "human_edit" for e in get_events(db_path, "r-int"))


def test_pipeline_unattended_r1_r2_r3_shortcuts_skip_codegen(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "paper.pdf")
    cfg = _cfg(tmp_path)
    db_path = init_db(cfg.db_path)

    # R1: outside scope
    r1_json = PaperSpec(title="LLM Paper", in_scope=False, scope_reason="Requires GPU").model_dump_json()
    c1 = ScriptedClient([r1_json])
    res1 = start_run(
        pdf,
        mode="unattended",
        config=cfg,
        gateway=LLMGateway(provider="gemini", model="fake", client=c1, config=cfg, db_path=db_path, run_id="r1"),
        run_id="r1",
    )
    assert res1.verdict is not None and res1.verdict.rule_fired == "R1" and res1.verdict.verdict == "NOT_ASSESSABLE"
    assert len(c1.prompts) == 1

    # R2: missing blocking field in unattended mode (distinct repetition avoids cache hit from r1)
    r2_json = PaperSpec(
        title="Missing Dataset",
        in_scope=True,
        dataset_name=Field(value=None, status="MISSING"),
    ).model_dump_json()
    c2 = ScriptedClient([r2_json])
    res2 = start_run(
        pdf,
        mode="unattended",
        config=cfg,
        gateway=LLMGateway(provider="gemini", model="fake", client=c2, config=cfg, db_path=db_path, run_id="r2"),
        run_id="r2",
        repetition=1,
    )
    assert res2.verdict is not None and res2.verdict.rule_fired == "R2" and res2.verdict.verdict == "INSUFFICIENT_SPECIFICATION"
    assert len(c2.prompts) == 1

    # R3: unavailable real dataset (no synthetic fallback!)
    r3_json = PaperSpec(
        title="Private Dataset",
        in_scope=True,
        dataset_name=Field(value="secret_hospital_data", status="CONFIRMED", evidence=[Evidence(page=1, quote="Iris")]),
        target=Field(value="species", status="CONFIRMED", evidence=[Evidence(page=1, quote="target species")]),
        model_family=Field(value="LogisticRegression", status="CONFIRMED", evidence=[Evidence(page=1, quote="LogisticRegression")]),
        claims=[Claim(metric="accuracy", value=Field(value=96.0, status="CONFIRMED", evidence=[Evidence(page=1, quote="96.0%")]))],
    ).model_dump_json()
    c3 = ScriptedClient([r3_json])
    res3 = start_run(
        pdf,
        mode="unattended",
        config=cfg,
        gateway=LLMGateway(provider="gemini", model="fake", client=c3, config=cfg, db_path=db_path, run_id="r3"),
        run_id="r3",
        repetition=2,
    )
    assert res3.verdict is not None and res3.verdict.rule_fired == "R3" and res3.verdict.verdict == "NOT_ASSESSABLE"
    assert len(c3.prompts) == 1


def test_pipeline_stop_callback_and_app_syntax(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "paper.pdf")
    cfg = _cfg(tmp_path)
    res = start_run(pdf, mode="interactive", config=cfg, should_stop=lambda: True, run_id="r-stop")
    assert res.status == "stopped"

    # Confirm app.py compiles cleanly with no syntax errors
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    py_compile.compile(str(app_path), doraise=True)
