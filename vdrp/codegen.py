"""Stage 5 (code generation) and Stage 8 (bounded repair with unified diffs).

Non-Negotiable Rules enforced here:
- Rule 2: claimed metric values are ALWAYS removed via spec.to_claim_free_dict().
- Rule 3: repair runs ONLY for static-check failures, crashes, timeouts, or contract errors —
          NEVER because a metric did not match the paper's claim.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from vdrp.config import VdrpConfig, load_config
from vdrp.llm.gateway import LLMGateway, LLMResult
from vdrp.llm.prompts import build_codegen_prompt, build_repair_prompt
from vdrp.models import PaperSpec
from vdrp.sandbox.docker_runner import SandboxResult
from vdrp.static_checks import ALLOWED_IMPORT_LIST, StaticCheckResult, check_generated_code

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class RepairAttempt(BaseModel):
    """Record of one Stage 8 repair attempt."""

    attempt_n: int
    diagnosis: str = ""
    error_in: str
    diff: str = ""
    code: str
    static_ok: bool
    exec_ok: bool | None = None


class CodegenRunResult(BaseModel):
    """Outcome of generating, statically checking, executing, and optionally repairing code."""

    ok: bool
    final_code: str
    static_result: StaticCheckResult
    exec_result: SandboxResult | None = None
    attempts: list[RepairAttempt] = Field(default_factory=list)
    error: str = ""


def extract_diagnosis_and_code(response_text: str) -> tuple[str, str]:
    """Extract optional one-sentence diagnosis and Python source from an LLM response."""
    stripped = response_text.strip()
    match = _CODE_BLOCK_RE.search(stripped)
    if match:
        diagnosis = stripped[: match.start()].strip()
        code = match.group(1).strip() + "\n"
        return diagnosis, code
    return "", stripped + ("\n" if stripped else "")


def make_unified_diff(
    old_code: str,
    new_code: str,
    *,
    fromfile: str = "model_code_prev.py",
    tofile: str = "model_code_next.py",
) -> str:
    """Return a readable unified diff between two versions of model_code.py."""
    diff_lines = difflib.unified_diff(
        old_code.splitlines(keepends=True),
        new_code.splitlines(keepends=True),
        fromfile=fromfile,
        tofile=tofile,
    )
    return "".join(diff_lines)


def generate_model_code(
    spec: PaperSpec,
    data_schema: str,
    gateway: LLMGateway,
    *,
    repetition: int = 0,
    allowlist: list[str] | None = None,
) -> tuple[str, LLMResult]:
    """Stage 5: generate model_code.py using a claim-free spec."""
    claim_free = spec.to_claim_free_dict()
    prompt = build_codegen_prompt(
        claim_free,
        data_schema,
        allowlist if allowlist is not None else ALLOWED_IMPORT_LIST,
    )
    result = gateway.ask(prompt, stage="codegen", repetition=repetition)
    _, code = extract_diagnosis_and_code(result.text)
    return code, result


def repair_model_code(
    current_code: str,
    error_tail: str,
    spec: PaperSpec,
    gateway: LLMGateway,
    *,
    attempt_n: int = 1,
    repetition: int = 0,
) -> tuple[str, str, str, LLMResult]:
    """Stage 8: request one targeted fix using a claim-free spec and return unified diff."""
    claim_free = spec.to_claim_free_dict()
    prompt = build_repair_prompt(error_tail, current_code, claim_free)
    result = gateway.ask(prompt, stage=f"repair_{attempt_n}", repetition=repetition)
    diagnosis, new_code = extract_diagnosis_and_code(result.text)
    diff = make_unified_diff(
        current_code,
        new_code,
        fromfile=f"model_code_v{attempt_n - 1}.py",
        tofile=f"model_code_v{attempt_n}.py",
    )
    return new_code, diagnosis, diff, result


def generate_and_verify_with_repair(
    spec: PaperSpec,
    data_schema: str,
    gateway: LLMGateway,
    *,
    execute_fn: Callable[[str, int, str], SandboxResult] | None = None,
    config: VdrpConfig | None = None,
    repetition: int = 0,
) -> CodegenRunResult:
    """Run Stage 5 codegen, static checks, optional execution, and bounded Stage 8 repair.

    execute_fn(code, attempt_n, diff) -> SandboxResult.
    Repair NEVER triggers when execute_fn returns ok=True.
    """
    cfg = config or load_config()
    max_repairs = cfg.repair_attempts

    current_code, _ = generate_model_code(spec, data_schema, gateway, repetition=repetition)
    attempts: list[RepairAttempt] = []
    last_diff = ""

    for attempt_idx in range(max_repairs + 1):
        static_res = check_generated_code(current_code)
        exec_res: SandboxResult | None = None
        failure_error = ""

        if not static_res.ok:
            failure_error = "Static check failed:\n" + "\n".join(static_res.errors)
        elif execute_fn is not None:
            exec_res = execute_fn(current_code, attempt_idx, last_diff)
            if exec_res.ok:
                return CodegenRunResult(
                    ok=True,
                    final_code=current_code,
                    static_result=static_res,
                    exec_result=exec_res,
                    attempts=attempts,
                )
            failure_error = exec_res.error or exec_res.stderr or "Sandbox execution failed."
        else:
            return CodegenRunResult(
                ok=True,
                final_code=current_code,
                static_result=static_res,
                exec_result=None,
                attempts=attempts,
            )

        if attempt_idx >= max_repairs:
            return CodegenRunResult(
                ok=False,
                final_code=current_code,
                static_result=static_res,
                exec_result=exec_res,
                attempts=attempts,
                error=failure_error,
            )

        new_code, diagnosis, diff, _ = repair_model_code(
            current_code,
            failure_error,
            spec,
            gateway,
            attempt_n=attempt_idx + 1,
            repetition=repetition,
        )
        attempts.append(
            RepairAttempt(
                attempt_n=attempt_idx + 1,
                diagnosis=diagnosis,
                error_in=failure_error,
                diff=diff,
                code=new_code,
                static_ok=check_generated_code(new_code).ok,
                exec_ok=None,
            )
        )
        current_code = new_code
        last_diff = diff

    raise RuntimeError("Unreachable state in generate_and_verify_with_repair.")
