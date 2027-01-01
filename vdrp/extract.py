"""Stage 2: structured PaperSpec extraction via LLM gateway + evidence verification."""

from __future__ import annotations

import json
from pathlib import Path

from vdrp.config import VdrpConfig, load_config
from vdrp.db import log_event, save_spec
from vdrp.evidence import verify_spec_evidence
from vdrp.llm.gateway import LLMGateway, LLMResult
from vdrp.llm.prompts import build_extraction_prompt
from vdrp.models import PaperSpec
from vdrp.pdf_parser import ParsedPaper
from vdrp.sections import SelectedText, select_sections


def extract_paper_spec(
    paper: ParsedPaper,
    gateway: LLMGateway,
    *,
    config: VdrpConfig | None = None,
    repetition: int = 0,
    db_path: Path | str | None = None,
    run_id: str | None = None,
) -> tuple[PaperSpec, SelectedText, LLMResult, list[str]]:
    """Run section selection, 1 LLM extraction call, and optional evidence check."""
    cfg = config or load_config()
    selected = select_sections(
        paper,
        token_cap=cfg.extraction_token_cap,
        section_selection=cfg.section_selection,
    )
    schema_json = json.dumps(PaperSpec.model_json_schema(), ensure_ascii=False)
    prompt = build_extraction_prompt(selected.text, schema_json)
    spec, llm_result = gateway.ask_json(
        prompt,
        PaperSpec,
        stage="extract",
        repetition=repetition,
    )

    warnings: list[str] = []
    if cfg.evidence_check:
        spec, warnings = verify_spec_evidence(spec, paper)
        if db_path is not None and run_id is not None:
            for msg in warnings:
                log_event(db_path, run_id, "warning", msg)

    if db_path is not None and run_id is not None:
        save_spec(db_path, run_id, spec)

    return spec, selected, llm_result, warnings
