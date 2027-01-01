"""Phase 4 tests: PDF parser (text, tables, scanned stop), sections, evidence, and extraction."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest

from vdrp.config import VdrpConfig
from vdrp.db import create_run, get_events, get_latest_spec, init_db
from vdrp.evidence import normalize_text, quote_exists_on_page, verify_spec_evidence
from vdrp.extract import extract_paper_spec
from vdrp.llm.gateway import LLMGateway
from vdrp.models import Claim, Evidence, Field, PaperSpec
from vdrp.pdf_parser import ParsedPage, ParsedPaper, ParsedTable, ScannedPDFError, parse_pdf
from vdrp.sections import select_sections


def _fake_reply(text: str, tokens_in: int = 50, tokens_out: int = 40) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        ),
    )


class FakeClient:
    def __init__(self, text: str) -> None:
        self.calls: list[dict[str, Any]] = []
        self._text = text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return _fake_reply(self._text)


def _make_text_pdf_with_table(path: Path) -> Path:
    doc = pymupdf.open()
    p1 = doc.new_page()
    lines = [
        "Iris Classification with Logistic Regression",
        "Abstract",
        "We study multi-class classi-fication on the Iris dataset with strong results.",
        "Related Work",
        "Prior papers discussed many unrelated neural networks and benchmarks.",
        "Dataset",
        "We evaluate on the Iris dataset (150 samples, target column species).",
        "Methodology",
        "We train a LogisticRegression model inside a StandardScaler pipeline.",
        "Results",
        "Our model achieved 96.0% accuracy across five stratified folds.",
        "References",
        "[1] Smith et al. 2020. Some long reference entry that should be dropped.",
    ]
    y = 60
    for line in lines:
        p1.insert_text((50, y), line, fontsize=10)
        y += 18

    # Draw a simple 2x2 bordered table on page 2 so pdfplumber detects it cleanly
    p2 = doc.new_page()
    p2.insert_text((50, 50), "Table 1 summarizes the evaluation results on Iris.", fontsize=10)
    x0, y0, col_w, row_h = 50, 80, 120, 25
    for r in range(3):
        p2.draw_line((x0, y0 + r * row_h), (x0 + 2 * col_w, y0 + r * row_h))
    for c in range(3):
        p2.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + 2 * row_h))
    p2.insert_text((x0 + 10, y0 + 17), "Model", fontsize=10)
    p2.insert_text((x0 + col_w + 10, y0 + 17), "Accuracy", fontsize=10)
    p2.insert_text((x0 + 10, y0 + row_h + 17), "LogReg", fontsize=10)
    p2.insert_text((x0 + col_w + 10, y0 + row_h + 17), "96.0%", fontsize=10)

    doc.save(str(path))
    doc.close()
    return path


def test_parse_pdf_extracts_text_tables_and_hash(tmp_path: Path):
    pdf = _make_text_pdf_with_table(tmp_path / "paper.pdf")
    paper = parse_pdf(pdf)
    assert paper.num_pages == 2
    assert len(paper.paper_hash) == 64
    assert "Iris dataset" in paper.pages[0].text
    assert len(paper.pages[1].tables) >= 1
    md = paper.pages[1].tables[0].to_markdown()
    assert "LogReg" in md and "96.0%" in md


def test_parse_pdf_stops_on_scanned_empty_pdf(tmp_path: Path):
    pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(pdf))
    doc.close()

    with pytest.raises(ScannedPDFError, match="OCR is not supported"):
        parse_pdf(pdf)


def test_select_sections_drops_references_keeps_tables_and_caps_tokens():
    paper = ParsedPaper(
        path="paper.pdf",
        paper_hash="h",
        pages=[
            ParsedPage(
                page=1,
                text=(
                    "Title Line\n"
                    "Abstract\nShort summary.\n"
                    "Related Work\nOld stuff to drop.\n"
                    "Dataset\nIris dataset.\n"
                    "Results\nAccuracy is 96%.\n"
                    "References\n[1] Long ref."
                ),
                tables=[ParsedTable(page=1, rows=[["Model", "Acc"], ["SVM", "96%"]])],
            )
        ],
    )
    selected = select_sections(paper, token_cap=12_000, section_selection=True)
    assert "Iris dataset" in selected.text
    assert "SVM | 96%" in selected.text
    assert "Old stuff to drop" not in selected.text
    assert "Long ref" not in selected.text
    assert any("Related Work" in s for s in selected.dropped_sections)
    assert any("References" in s for s in selected.dropped_sections)

    # Ablation switch: section_selection=False keeps everything
    full = select_sections(paper, token_cap=12_000, section_selection=False)
    assert "Old stuff to drop" in full.text
    assert "Long ref" in full.text

    # Token cap truncation works
    capped = select_sections(paper, token_cap=10, section_selection=False)
    assert capped.truncated is True
    assert len(capped.text) == 40


def test_evidence_normalization_fake_quote_downgrade_and_conflict():
    assert normalize_text("classi-\nfication\n  task") == "classification task"
    assert quote_exists_on_page("classification task", "A classi-\nfication   task.")

    paper = ParsedPaper(
        path="p.pdf",
        paper_hash="h",
        pages=[
            ParsedPage(page=1, text="We evaluate on the Iris dataset with classi-\nfication."),
        ],
    )
    spec = PaperSpec(
        title="Sample",
        in_scope=True,
        dataset_name=Field(
            value="iris",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="Iris dataset with classification")],
        ),
        target=Field(
            value="species",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="TOTALLY MADE UP QUOTE")],
        ),
        model_family=Field(value="LogReg", status="HUMAN_PROVIDED"),
        split=Field(value="80/20", status="CONFIRMED", candidates=["80/20", "70/30"]),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(value=96.0, status="CONFIRMED", evidence=[]),
            )
        ],
    )
    checked, warnings = verify_spec_evidence(spec, paper)
    assert checked.dataset_name.status == "CONFIRMED"  # hyphen-normalized match
    assert checked.target.status == "UNCERTAIN"  # fake quote downgraded
    assert checked.model_family.status == "HUMAN_PROVIDED"  # human override preserved
    assert checked.split.status == "CONFLICTING"  # multiple candidates flagged
    assert checked.claims[0].value.status == "UNCERTAIN"  # missing evidence downgraded
    assert len(warnings) == 3


def test_extract_paper_spec_end_to_end_and_ablation_switch(tmp_path: Path):
    pdf = _make_text_pdf_with_table(tmp_path / "paper.pdf")
    paper = parse_pdf(pdf)

    spec_payload = PaperSpec(
        title="Iris Classification",
        in_scope=True,
        scope_reason="Tabular classification on CPU",
        dataset_name=Field(
            value="iris",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="Iris dataset")],
        ),
        target=Field(
            value="species",
            status="CONFIRMED",
            evidence=[Evidence(page=1, quote="fake quote not in paper")],
        ),
        model_family=Field(value="LogisticRegression", status="CONFIRMED", evidence=[Evidence(page=1, quote="LogisticRegression")]),
        claims=[
            Claim(
                metric="accuracy",
                value=Field(value=96.0, status="CONFIRMED", evidence=[Evidence(page=2, quote="96.0%")]),
            )
        ],
    ).model_dump_json()

    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-ext", paper.paper_hash, "unattended")

    cfg = VdrpConfig(cache_dir=str(tmp_path / "cache"), evidence_check=True)
    client = FakeClient(spec_payload)
    gw = LLMGateway(provider="gemini", model="fake-gemini", client=client, config=cfg, db_path=db_path, run_id="run-ext")

    spec, selected, res, warnings = extract_paper_spec(
        paper, gw, config=cfg, db_path=db_path, run_id="run-ext"
    )
    assert len(client.calls) == 1
    assert spec.dataset_name.status == "CONFIRMED"
    assert spec.target.status == "UNCERTAIN"  # downgraded by evidence check
    assert spec.claims[0].value.status == "CONFIRMED"  # matched inside page 2 table!
    assert any("References" in s for s in selected.dropped_sections)
    assert res.total_tokens == 90
    assert len(warnings) == 1
    assert get_latest_spec(db_path, "run-ext") is not None
    assert len(get_events(db_path, "run-ext")) == 1

    # Ablation: evidence_check=False skips downgrading fake quote
    cfg_no_ev = VdrpConfig(cache_dir=str(tmp_path / "cache2"), evidence_check=False)
    gw_no_ev = LLMGateway(provider="gemini", model="fake-gemini", client=FakeClient(spec_payload), config=cfg_no_ev)
    spec_unchecked, _, _, warns_unchecked = extract_paper_spec(paper, gw_no_ev, config=cfg_no_ev)
    assert spec_unchecked.target.status == "CONFIRMED"
    assert warns_unchecked == []
