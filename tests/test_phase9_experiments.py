"""Phase 9 tests: experiment runner (E1, E3, E4), claim masking, 429 resume, export, and analyze stats."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf

from vdrp.config import VdrpConfig
from vdrp.db import create_run, init_db, log_llm_call, update_run
from vdrp.experiments import (
    RESULT_COLUMNS,
    export_runs,
    mask_claimed_values,
    run_experiment,
)
from vdrp.llm.gateway import LLMGateway, RateLimitExhaustedError
from vdrp.models import Claim, Evidence, Field, PaperSpec
from vdrp.sandbox.docker_runner import SandboxResult

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import analyze  # noqa: E402

MODEL_CODE = """
from sklearn.linear_model import LogisticRegression
def build_pipeline(seed: int):
    return LogisticRegression(random_state=seed)
"""


def _make_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Iris Classification Paper\nAbstract\nWe evaluate on Iris dataset with target species.\nResults\nAccuracy was 96.5% (0.965).", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def _fake_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=10, total_tokens=40),
    )


class FakeExpClient:
    def __init__(self, spec_json: str, fail_on_call: int | None = None) -> None:
        self.spec_json = spec_json
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.call_count += 1
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        if self.fail_on_call is not None and self.call_count == self.fail_on_call:
            raise RateLimitExhaustedError("429 simulated")
        if "PaperSpec" in prompt:
            return _fake_reply(self.spec_json)
        return _fake_reply(f"```python\n{MODEL_CODE}\n```")


def _spec_json() -> str:
    return PaperSpec(
        title="Iris Classification Paper",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED", evidence=[Evidence(page=1, quote="Iris dataset")]),
        target=Field(value="species", status="CONFIRMED", evidence=[Evidence(page=1, quote="target species")]),
        model_family=Field(value="LogisticRegression", status="CONFIRMED", evidence=[Evidence(page=1, quote="Iris")]),
        claims=[Claim(metric="accuracy", value=Field(value=96.5, status="CONFIRMED", evidence=[Evidence(page=1, quote="96.5%")]))],
    ).model_dump_json()


def _fake_exec(code, data_csv, target, attempt_n, diff, plan):
    return SandboxResult(
        ok=True,
        exit_code=0,
        metrics={
            "metric": "accuracy",
            "mean": 96.0,
            "std": 0.5,
            "scores": [95.5, 96.0, 96.5],
            "metrics": {"accuracy": {"mean": 96.0, "std": 0.5, "scores": [95.5, 96.0, 96.5]}},
        },
    )


def _write_papers_csv(csv_path: Path, pdf_path: Path) -> Path:
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "paper_id", "title", "year", "venue", "doi_or_url", "dataset",
                "dataset_source", "model_type", "metric", "claimed_value",
                "split_reported", "seed_reported", "notes", "pdf_path",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "paper_id": "p1",
            "title": "Iris Paper",
            "year": "2026",
            "venue": "Demo",
            "doi_or_url": "",
            "dataset": "iris",
            "dataset_source": "",
            "model_type": "LogisticRegression",
            "metric": "accuracy",
            "claimed_value": "96.5",
            "split_reported": "yes",
            "seed_reported": "no",
            "notes": "",
            "pdf_path": str(pdf_path),
        })
    return csv_path


def test_mask_claimed_values_hides_percent_and_ratio():
    text = "Our classifier reached 96.5% accuracy (0.965) on the test set."
    masked = mask_claimed_values(text, 96.5)
    assert "96.5" not in masked
    assert "0.965" not in masked
    assert "[MASKED_METRIC]" in masked


def test_e1_runner_columns_claim_masking_and_resume_after_429(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "pdfs" / "p1.pdf")
    papers_csv = _write_papers_csv(tmp_path / "papers.csv", pdf)
    out_csv = tmp_path / "results_e1.csv"
    cfg = VdrpConfig(
        db_path=str(tmp_path / "vdrp.db"),
        runs_dir=str(tmp_path / "runs"),
        cache_dir=str(tmp_path / "cache"),
    )
    db_path = init_db(cfg.db_path)

    # First pass hits simulated 429 during vdrp (call #2; baseline2 reuses baseline1's cached prompt!)
    # -> saves baseline1 & baseline2 rows and exits cleanly for resume!
    client1 = FakeExpClient(_spec_json(), fail_on_call=2)

    def make_gw1(run_id: str) -> LLMGateway:
        return LLMGateway(provider="gemini", model="fake-m", client=client1, config=cfg, db_path=db_path, run_id=run_id, experiment_mode=True)

    run_experiment("e1", papers_csv, repetitions=1, out_csv=out_csv, config=cfg, gateway_factory=make_gw1, execute_fn=_fake_exec)
    rows1 = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [r["system"] for r in rows1] == ["baseline1", "baseline2"]
    assert list(rows1[0].keys()) == RESULT_COLUMNS
    # Baseline prompt must NOT contain unmasked 96.5 or 0.965!
    assert "96.5" not in client1.prompts[0]
    assert "0.965" not in client1.prompts[0]

    # Second pass resumes cleanly -> skips baseline1 & baseline2, finishes vdrp!
    client2 = FakeExpClient(_spec_json())

    def make_gw2(run_id: str) -> LLMGateway:
        return LLMGateway(provider="gemini", model="fake-m", client=client2, config=cfg, db_path=db_path, run_id=run_id, experiment_mode=True)

    run_experiment("e1", papers_csv, repetitions=1, out_csv=out_csv, config=cfg, gateway_factory=make_gw2, execute_fn=_fake_exec)
    rows2 = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [r["system"] for r in rows2] == ["baseline1", "baseline2", "vdrp"]
    assert all(r["executed"] == "True" for r in rows2)


def test_e3_audits_scripts_and_e4_runs_all_variants(tmp_path: Path):
    s_dir = tmp_path / "audit_scripts"
    s_dir.mkdir()
    (s_dir / "clean.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n",
        encoding="utf-8",
    )
    (s_dir / "leak.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "s = StandardScaler()\n"
        "X = s.fit_transform(X)\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n",
        encoding="utf-8",
    )
    e3_csv = run_experiment("e3", tmp_path / "unused.csv", out_csv=tmp_path / "e3.csv", scripts_dir=s_dir)
    e3_rows = list(csv.DictReader(e3_csv.open(encoding="utf-8")))
    assert e3_rows[0]["clean"] == "True"
    assert "A1" in e3_rows[1]["rules_fired"]

    # E4 variants
    pdf = _make_pdf(tmp_path / "pdfs" / "p1.pdf")
    papers_csv = _write_papers_csv(tmp_path / "papers.csv", pdf)
    cfg = VdrpConfig(db_path=str(tmp_path / "vdrp.db"), runs_dir=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    db_path = init_db(cfg.db_path)
    client = FakeExpClient(_spec_json())
    e4_csv = run_experiment(
        "e4",
        papers_csv,
        repetitions=1,
        out_csv=tmp_path / "e4.csv",
        config=cfg,
        gateway_factory=lambda rid: LLMGateway(provider="gemini", model="fake-m", client=client, config=cfg, db_path=db_path, run_id=rid, experiment_mode=True),
        execute_fn=_fake_exec,
    )
    e4_rows = list(csv.DictReader(e4_csv.open(encoding="utf-8")))
    assert len(e4_rows) == 7  # all 7 E4 ablation variants
    assert "repair_on_mismatch" in {r["system"] for r in e4_rows}


def test_export_runs_csv_and_json(tmp_path: Path):
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-x", "deadbeef123456", "unattended")
    update_run(db_path, "run-x", status="completed", verdict="CONSISTENT", finished="2026-12-29T00:00:00Z")
    log_llm_call(db_path, "run-x", "extract", "gemini", "m1", "p", "r", 100, 50, cached=False)

    csv_path = export_runs(db_path, tmp_path / "out.csv", fmt="csv")
    json_path = export_runs(db_path, tmp_path / "out.json", fmt="json")
    csv_rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(csv_rows) == 1 and csv_rows[0]["verdict"] == "CONSISTENT"
    assert json_rows[0]["tokens_in"] == 100 and json_rows[0]["tokens_out"] == 50


def test_analyze_statistical_helpers(tmp_path: Path):
    lo, hi = analyze.wilson_ci(15, 20)
    assert 0.5 < lo < 0.75 < hi < 0.92
    assert analyze.exact_mcnemar(5, 5) == 1.0
    assert analyze.exact_mcnemar(10, 0) < 0.01
    assert abs(analyze.cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) - 1.0) < 1e-9

    res_csv = tmp_path / "r.csv"
    res_csv.write_text(
        "paper_id,system,repetition,executed,mean_metric,difference,verdict,tokens_in,tokens_out,seconds,model_id,date\n"
        "p1,vdrp,0,True,96.0,-0.5,CONSISTENT,100,50,1.0,m,2026-12-29\n"
        "p2,vdrp,0,False,,,IMPLEMENTATION_FAILURE,80,20,1.0,m,2026-12-29\n",
        encoding="utf-8",
    )
    summary = analyze.summarize_results_csv(res_csv)
    assert summary[0]["executed"] == "1/2"
    assert summary[0]["within_2pp"] == "1/2"
    assert summary[0]["mean_tokens"] == 125.0
