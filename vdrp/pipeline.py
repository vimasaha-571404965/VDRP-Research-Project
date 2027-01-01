"""Plain-Python 9-stage VDRP state machine (no LangChain, CrewAI, or LangGraph)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from vdrp.audit import audit_script
from vdrp.codegen import RepairAttempt, generate_and_verify_with_repair
from vdrp.compare import compare_spec_claims
from vdrp.completeness import GateResult, RunPlan, evaluate_completeness
from vdrp.config import VdrpConfig, load_config
from vdrp.datasets import DatasetInfo, resolve_dataset
from vdrp.db import create_run, get_llm_calls, get_run, init_db, log_event, save_spec, update_run
from vdrp.extract import extract_paper_spec
from vdrp.llm.gateway import BudgetExceededError, LLMGateway, RateLimitExhaustedError
from vdrp.models import PaperSpec, RunMode
from vdrp.pdf_parser import ParsedPaper, ScannedPDFError, parse_pdf
from vdrp.report import render_markdown_report, save_run_artifacts
from vdrp.sandbox.docker_runner import SandboxResult, run_in_docker
from vdrp.sections import SelectedText
from vdrp.verdict import VerdictReport, decide_verdict

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, str], None]
StopFn = Callable[[], bool]
ExecuteFn = Callable[[str, Path, str, int, str, RunPlan], SandboxResult]


class PipelineResult(BaseModel):
    """Complete state snapshot returned at pause, stop, failure, or verdict."""

    run_id: str
    mode: RunMode
    status: str  # awaiting_review | completed | stopped | error
    run_dir: str
    paper_hash: str = ""
    spec: PaperSpec | None = None
    selected: SelectedText | None = None
    gate: GateResult | None = None
    plan: RunPlan | None = None
    dataset: DatasetInfo | None = None
    final_code: str = ""
    attempts: list[RepairAttempt] = Field(default_factory=list)
    exec_result: SandboxResult | None = None
    verdict: VerdictReport | None = None
    markdown_report: str = ""
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cached_calls: int = 0
    stage_log: list[str] = Field(default_factory=list)
    error: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _emit(result: PipelineResult, stage: str, message: str, on_stage: ProgressFn | None) -> None:
    line = f"[{stage}] {message}"
    result.stage_log.append(line)
    if on_stage is not None:
        on_stage(stage, message)


def _summarize_tokens(db_path: Path, run_id: str) -> tuple[int, int, int, int]:
    calls = get_llm_calls(db_path, run_id)
    tokens_in = sum(int(c["tokens_in"]) for c in calls if not c["cached"])
    tokens_out = sum(int(c["tokens_out"]) for c in calls if not c["cached"])
    cached_calls = sum(1 for c in calls if c["cached"])
    return tokens_in, tokens_out, tokens_in + tokens_out, cached_calls


def _finish_with_verdict(
    result: PipelineResult,
    *,
    db_path: Path,
    cfg: VdrpConfig,
    spec: PaperSpec,
    real_dataset_available: bool,
    is_synthetic_data: bool = False,
    executed_ok: bool = False,
    harness_metrics: dict[str, Any] | None = None,
    assumptions: list[str] | None = None,
    failure_reason: str = "",
    on_stage: ProgressFn | None = None,
) -> PipelineResult:
    tokens_in, tokens_out, total_tokens, cached_calls = _summarize_tokens(db_path, result.run_id)
    result.tokens_in = tokens_in
    result.tokens_out = tokens_out
    result.cached_calls = cached_calls

    comparisons = (
        compare_spec_claims(
            spec,
            harness_metrics,
            tolerance_pp=cfg.tolerance_pp,
            report_tolerances_pp=cfg.report_tolerances_pp,
        )
        if (executed_ok and harness_metrics is not None)
        else None
    )

    verdict = decide_verdict(
        spec,
        real_dataset_available=real_dataset_available,
        is_synthetic_data=is_synthetic_data,
        executed_ok=executed_ok,
        harness_metrics=harness_metrics,
        comparisons=comparisons,
        tolerance_pp=cfg.tolerance_pp,
        report_tolerances_pp=cfg.report_tolerances_pp,
        assumptions=assumptions,
        tokens_used=total_tokens,
        failure_reason=failure_reason,
        db_path=db_path,
        run_id=result.run_id,
    )
    result.verdict = verdict
    result.status = "completed"

    dropped = result.selected.dropped_sections if result.selected else []
    dataset_source = result.dataset.source if result.dataset else ""
    attempts_dump = [a.model_dump() for a in result.attempts]

    md = render_markdown_report(
        run_id=result.run_id,
        title=spec.title,
        mode=result.mode,
        verdict=verdict,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cached_calls=cached_calls,
        dropped_sections=dropped,
        attempts=attempts_dump,
        dataset_source=dataset_source,
    )
    result.markdown_report = md

    payload = {
        "run_id": result.run_id,
        "mode": result.mode,
        "paper_hash": result.paper_hash,
        "verdict": verdict.model_dump(),
        "tokens": {"in": tokens_in, "out": tokens_out, "total": total_tokens, "cached_calls": cached_calls},
        "dataset": result.dataset.model_dump() if result.dataset else None,
        "attempts": attempts_dump,
    }
    result.artifact_paths = save_run_artifacts(
        Path(result.run_dir),
        markdown=md,
        report_payload=payload,
        model_code=result.final_code,
        spec_json=spec.model_dump_json(indent=2),
        plan_json=result.plan.model_dump_json(indent=2) if result.plan else "",
    )

    update_run(
        db_path,
        result.run_id,
        status="completed",
        verdict=verdict.verdict,
        human_assisted=verdict.human_assisted,
        finished=_utc_now(),
    )
    _emit(
        result,
        "Stage 9",
        f"Verdict: {verdict.verdict} (rule {verdict.rule_fired}) — {verdict.reason}",
        on_stage,
    )
    return result


def _mark_stopped(result: PipelineResult, db_path: Path, on_stage: ProgressFn | None) -> PipelineResult:
    result.status = "stopped"
    update_run(db_path, result.run_id, status="stopped", finished=_utc_now())
    _emit(result, "Stopped", "Run stopped by user.", on_stage)
    return result


def _default_docker_exec(
    cfg: VdrpConfig,
    db_path: Path,
    run_id: str,
) -> ExecuteFn:
    def _exec(
        code: str,
        data_csv: Path,
        target: str,
        attempt_n: int,
        diff: str,
        plan: RunPlan,
    ) -> SandboxResult:
        code_file = Path(cfg.runs_dir) / run_id / f"model_code_attempt_{attempt_n}.py"
        code_file.parent.mkdir(parents=True, exist_ok=True)
        code_file.write_text(code, encoding="utf-8")
        primary_metric = plan.metrics[0] if plan.metrics else "accuracy"
        return run_in_docker(
            code_file,
            data_csv,
            target,
            config=cfg,
            seeds=plan.seeds,
            test_size=plan.test_size,
            metric=primary_metric,
            db_path=db_path,
            run_id=run_id,
            attempt_n=attempt_n,
            diff=diff,
        )

    return _exec


def start_run(
    pdf_path: Path | str,
    *,
    mode: RunMode = "interactive",
    data_path: Path | str | None = None,
    config: VdrpConfig | None = None,
    gateway: LLMGateway | None = None,
    execute_fn: ExecuteFn | None = None,
    repetition: int = 0,
    run_id: str | None = None,
    experiment_mode: bool = False,
    on_stage: ProgressFn | None = None,
    should_stop: StopFn | None = None,
) -> PipelineResult:
    """Run Stages 1-3, pausing for human review if needed or continuing through Stage 9."""
    cfg = config or load_config()
    rid = run_id or f"run-{uuid.uuid4().hex[:10]}"
    run_dir = Path(cfg.runs_dir) / rid
    db_path = init_db(cfg.db_path)

    result = PipelineResult(run_id=rid, mode=mode, status="started", run_dir=str(run_dir))

    # Stage 1: Parse PDF
    _emit(result, "Stage 1", f"Parsing PDF: {pdf_path}", on_stage)
    try:
        paper: ParsedPaper = parse_pdf(pdf_path)
    except (FileNotFoundError, ScannedPDFError) as exc:
        result.status = "error"
        result.error = str(exc)
        _emit(result, "Stage 1", f"Error: {exc}", on_stage)
        return result

    result.paper_hash = paper.paper_hash
    if get_run(db_path, rid) is None:
        create_run(db_path, rid, paper.paper_hash, mode, status="running")
    else:
        update_run(db_path, rid, status="running")

    if should_stop and should_stop():
        return _mark_stopped(result, db_path, on_stage)

    # Stage 2: Extract PaperSpec + evidence check
    _emit(result, "Stage 2", "Extracting structured PaperSpec and checking quotes...", on_stage)
    gw = gateway or LLMGateway(
        config=cfg,
        db_path=db_path,
        run_id=rid,
        experiment_mode=experiment_mode,
    )
    try:
        spec, selected, _, warnings = extract_paper_spec(
            paper,
            gw,
            config=cfg,
            repetition=repetition,
            db_path=db_path,
            run_id=rid,
        )
    except RateLimitExhaustedError as exc:
        logger.warning("Stage 2 hit HTTP 429 exhaustion for run %s: %s", rid, exc)
        result.status = "rate_limited"
        result.error = str(exc)
        update_run(db_path, rid, status="rate_limited", finished=_utc_now())
        _emit(result, "Stage 2", f"Rate limit reached (resumable): {exc}", on_stage)
        return result
    except (BudgetExceededError, Exception) as exc:
        logger.exception("Stage 2 extraction failed for run %s", rid)
        result.status = "error"
        result.error = str(exc)
        update_run(db_path, rid, status="error", finished=_utc_now())
        _emit(result, "Stage 2", f"Error: {exc}", on_stage)
        return result

    result.spec = spec
    result.selected = selected
    _emit(
        result,
        "Stage 2",
        f"Extracted '{spec.title}' (~{selected.estimated_tokens} input tokens, {len(warnings)} warning(s)).",
        on_stage,
    )

    # Rule R1 shortcut: if out of MVP scope, finish immediately without wasting codegen tokens
    if not spec.in_scope:
        return _finish_with_verdict(
            result,
            db_path=db_path,
            cfg=cfg,
            spec=spec,
            real_dataset_available=False,
            on_stage=on_stage,
        )

    if should_stop and should_stop():
        return _mark_stopped(result, db_path, on_stage)

    # Stage 3: Completeness gate
    return _continue_from_stage3(
        result,
        spec=spec,
        cfg=cfg,
        db_path=db_path,
        gateway=gw,
        data_path=data_path,
        execute_fn=execute_fn,
        repetition=repetition,
        on_stage=on_stage,
        should_stop=should_stop,
    )


def continue_after_review(
    result: PipelineResult,
    edited_spec: PaperSpec,
    *,
    data_path: Path | str | None = None,
    config: VdrpConfig | None = None,
    gateway: LLMGateway | None = None,
    execute_fn: ExecuteFn | None = None,
    repetition: int = 0,
    experiment_mode: bool = False,
    on_stage: ProgressFn | None = None,
    should_stop: StopFn | None = None,
) -> PipelineResult:
    """Resume a paused interactive run after the user confirms or edits facts."""
    cfg = config or load_config()
    db_path = init_db(cfg.db_path)
    save_spec(db_path, result.run_id, edited_spec)
    result.spec = edited_spec
    update_run(db_path, result.run_id, status="running")

    gw = gateway or LLMGateway(
        config=cfg,
        db_path=db_path,
        run_id=result.run_id,
        experiment_mode=experiment_mode,
    )
    return _continue_from_stage3(
        result,
        spec=edited_spec,
        cfg=cfg,
        db_path=db_path,
        gateway=gw,
        data_path=data_path,
        execute_fn=execute_fn,
        repetition=repetition,
        on_stage=on_stage,
        should_stop=should_stop,
    )


def _continue_from_stage3(
    result: PipelineResult,
    *,
    spec: PaperSpec,
    cfg: VdrpConfig,
    db_path: Path,
    gateway: LLMGateway,
    data_path: Path | str | None,
    execute_fn: ExecuteFn | None,
    repetition: int,
    on_stage: ProgressFn | None,
    should_stop: StopFn | None,
) -> PipelineResult:
    if not spec.in_scope:
        return _finish_with_verdict(
            result,
            db_path=db_path,
            cfg=cfg,
            spec=spec,
            real_dataset_available=False,
            on_stage=on_stage,
        )

    gate = evaluate_completeness(spec, config=cfg)
    result.gate = gate

    if gate.blocked:
        if result.mode == "interactive":
            result.status = "awaiting_review"
            update_run(db_path, result.run_id, status="awaiting_review")
            _emit(
                result,
                "Stage 3",
                f"Paused for human review. Missing/uncertain: {', '.join(gate.unresolved_blocking)}",
                on_stage,
            )
            return result
        # Unattended mode: skip human input and apply Rule R2
        _emit(
            result,
            "Stage 3",
            f"Blocked in unattended mode: {', '.join(gate.unresolved_blocking)}",
            on_stage,
        )
        return _finish_with_verdict(
            result,
            db_path=db_path,
            cfg=cfg,
            spec=spec,
            real_dataset_available=False,
            assumptions=gate.assumptions,
            on_stage=on_stage,
        )

    # Stage 4: Plan built deterministically by completeness gate
    plan = gate.plan
    result.plan = plan
    _emit(result, "Stage 4", f"Built plan for model='{plan.model_family}', seeds={plan.seeds}.", on_stage)

    if should_stop and should_stop():
        return _mark_stopped(result, db_path, on_stage)

    # Resolve real dataset on host before calling codegen (Rule 1 + token frugality)
    ds_name = str(spec.dataset_name.value or "")
    target_col = str(spec.target.value or "")
    ds_link = str(spec.dataset_link.value) if spec.dataset_link.value is not None else None
    dataset = resolve_dataset(
        ds_name,
        target_col,
        dataset_link=ds_link,
        local_path=data_path,
        dest_dir=Path(cfg.runs_dir) / "datasets",
    )
    result.dataset = dataset
    if not dataset.available or dataset.path is None or dataset.is_synthetic:
        _emit(result, "Stage 6", f"Dataset unavailable: {dataset.error}", on_stage)
        return _finish_with_verdict(
            result,
            db_path=db_path,
            cfg=cfg,
            spec=spec,
            real_dataset_available=dataset.available,
            is_synthetic_data=dataset.is_synthetic,
            assumptions=gate.assumptions,
            on_stage=on_stage,
        )

    if should_stop and should_stop():
        return _mark_stopped(result, db_path, on_stage)

    # Stages 5, 6, 8: Codegen (claim-free) -> static checks -> Docker sandbox -> bounded repair
    _emit(result, "Stage 5", "Generating claim-free model_code.py...", on_stage)
    eff_exec = execute_fn or _default_docker_exec(cfg, db_path, result.run_id)
    data_csv = Path(dataset.path)

    def _wrapped_exec(code: str, attempt_n: int, diff: str) -> SandboxResult:
        _emit(result, "Stage 6", f"Running attempt {attempt_n} inside Docker sandbox...", on_stage)
        return eff_exec(code, data_csv, target_col, attempt_n, diff, plan)

    try:
        cg_res = generate_and_verify_with_repair(
            spec,
            dataset.schema_text,
            gateway,
            execute_fn=_wrapped_exec,
            config=cfg,
            repetition=repetition,
        )
    except RateLimitExhaustedError as exc:
        logger.warning("Codegen/repair hit HTTP 429 exhaustion for run %s: %s", result.run_id, exc)
        result.status = "rate_limited"
        result.error = str(exc)
        update_run(db_path, result.run_id, status="rate_limited", finished=_utc_now())
        _emit(result, "Stage 5/8", f"Rate limit reached (resumable): {exc}", on_stage)
        return result
    except (BudgetExceededError, Exception) as exc:
        logger.exception("Codegen/repair failed for run %s", result.run_id)
        result.status = "error"
        result.error = str(exc)
        update_run(db_path, result.run_id, status="error", finished=_utc_now())
        _emit(result, "Stage 5/8", f"Error: {exc}", on_stage)
        return result

    result.final_code = cg_res.final_code
    result.attempts = cg_res.attempts
    result.exec_result = cg_res.exec_result

    # Optional static methodology audit warning log (never lets LLM judge verdict)
    if cfg.audit_enabled and cg_res.final_code:
        audit_rep = audit_script(cg_res.final_code, spec, default_test_size=cfg.default_test_size)
        for finding in audit_rep.findings:
            log_event(db_path, result.run_id, "warning", f"Audit {finding.rule_id}: {finding.explanation}")

    if not cg_res.ok or cg_res.exec_result is None or not cg_res.exec_result.ok:
        return _finish_with_verdict(
            result,
            db_path=db_path,
            cfg=cfg,
            spec=spec,
            real_dataset_available=True,
            executed_ok=False,
            assumptions=gate.assumptions,
            failure_reason=cg_res.error,
            on_stage=on_stage,
        )

    # Stages 7 & 9: Claim comparison and deterministic verdict
    _emit(result, "Stage 7", "Comparing multi-seed metrics against claimed values...", on_stage)
    return _finish_with_verdict(
        result,
        db_path=db_path,
        cfg=cfg,
        spec=spec,
        real_dataset_available=True,
        executed_ok=True,
        harness_metrics=cg_res.exec_result.metrics,
        assumptions=gate.assumptions,
        on_stage=on_stage,
    )
