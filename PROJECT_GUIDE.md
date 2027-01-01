# VDRP Complete Project Guide

**Verification-Driven Research Paper to Prototype Agent**

This guide explains **every file**, **every stage**, and **how the whole system works** — written clearly for students and developers. Where the **current codebase** differs from the **target design** in `VDRP_BUILD_SPEC.md`, both are shown honestly side by side.

> **Source of truth:** `VDRP_BUILD_SPEC.md` (architecture & rules), `VDRP_TESTING_PLAN.md` (experiments), and `AGENTS.md` (coding rules).

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [How the 9-Stage Pipeline Works (Diagram)](#2-how-the-9-stage-pipeline-works)
3. [Stage-by-Stage Deep Dive (Stages 1–9)](#3-stage-by-stage-deep-dive-stages-19)
4. [Every Existing File Explained](#4-every-existing-file-explained)
5. [How Data Moves Between Stages (`RunState` & Schemas)](#5-how-data-moves-between-stages-runstate--schemas)
6. [Files Required by the Spec That Are Not Built Yet](#6-files-required-by-the-spec-that-are-not-built-yet)
7. [Automated Reasoning Rules (Audit A1–A7 & Verdict R1–R7)](#7-automated-reasoning-rules-audit-a1a7--verdict-r1r7)
8. [The Non-Negotiable Rules (and Why They Exist)](#8-the-non-negotiable-rules-and-why-they-exist)
9. [LLM Gateway, Token Budget & API Safety](#9-llm-gateway-token-budget--api-safety)
10. [How to Run & Test What Exists Right Now](#10-how-to-run--test-what-exists-right-now)
11. [Build Phases Roadmap (0–9)](#11-build-phases-roadmap-09)
12. [Glossary for Students & Viva Prep](#12-glossary-for-students--viva-prep)

---

## 1. The Big Picture

- **Input:** A machine learning **classification** research paper (PDF) using a public tabular or small text dataset that trains on a laptop CPU.
- **Output:** A runnable Python prototype **plus** an evidence-backed, rule-based verdict saying whether the reproduced metric is consistent with the paper's claim.
- **Core idea:**
  > *The LLM reads and writes; plain Python rules check and decide; a human reviews whatever is doubtful.*

Instead of asking a chatbot "implement this paper and tell me if it matches", VDRP splits the work into:
1. **Language tasks (LLM):** Reading messy paper text into structured JSON, writing model code, and fixing crashes.
2. **Reasoning tasks (Plain Python rules — deterministic, auditable, no LLM):** Checking quotes exist in the PDF, spotting contradictions, checking missing fields, auditing code for leakage, comparing metrics within tolerance, and picking a verdict.
3. **Human-in-the-loop:** Showing the user exact page numbers and quotes, pausing when important facts are missing or uncertain, recording manual edits as `HUMAN_PROVIDED`, and showing *why* a verdict was reached.

---

## 2. How the 9-Stage Pipeline Works

Below is the **target 9-stage flow** defined in `VDRP_BUILD_SPEC.md` §6:

```mermaid
flowchart TD
    PDF["Input: Paper PDF"] --> S1["Stage 1: PDF Parsing (0 LLM calls)"]
    S1 --> S2["Stage 2: LLM Extraction + Evidence Check (1 LLM call)"]
    S2 --> S3["Stage 3: Completeness Gate (0 LLM calls)"]
    S3 -->|"Blocking field missing"| HR["Human Review (Pause & Edit)"]
    HR --> S3
    S3 -->|"Unattended mode & blocked"| S9["Stage 9: Verdict & Report (0 LLM calls)"]
    S3 -->|"All blocking fields ready"| S4["Stage 4: Implementation Plan (0 LLM calls)"]
    S4 --> S5["Stage 5: Code Generation - model_code.py (1 LLM call)"]
    S5 --> SC["Static Safety Checks (AST allowlist)"]
    SC -->|"Pass"| S6["Stage 6: Docker Sandbox + Trusted Harness (0 LLM calls)"]
    SC -->|"Fail"| S8["Stage 8: Diagnosis & Bounded Repair (0 to 2 LLM calls)"]
    S6 -->|"Crash / Timeout / Contract Error"| S8
    S8 -->|"Patched model_code.py (max 2 tries)"| SC
    S6 -->|"Valid metrics.json"| S7["Stage 7: Claim Comparison (0 LLM calls)"]
    S8 -->|"Retries exhausted"| S9
    S7 --> S9
    S9 --> OUT["Final Report: Verdict, Trace, Assumptions, Tokens"]
```

**Typical token cost target:** Usually **2 LLM calls per paper** (Stage 2 + Stage 5), at most **4 LLM calls** (if Stage 8 needs both repair attempts), with a hard cap of **30,000 total tokens per paper**.

> **Current repo status:** There is **no `pipeline.py` orchestrator yet**, so these stages are currently individual Python modules that you can call manually, and several stages are still early stubs/placeholders. See Sections 3 and 4 for the exact status of each one.

---

## 3. Stage-by-Stage Deep Dive (Stages 1–9)

| # | Stage | LLM calls | Spec status in current repo |
|---|---|---|---|
| 1 | PDF Parsing | 0 | **Partial** — extracts text, missing tables & scanned-PDF stop |
| 2 | Extraction + Evidence Check | 1 | **Partial/Stub** — uses keyword rules, no LLM or section picker |
| 3 | Completeness Gate | 0 | **Partial** — checks fields, missing `target`/`claim` & human pause |
| 4 | Implementation Plan | 0 | **Not built** |
| 5 | Code Generation | 1 | **Placeholder** — writes 5 hardcoded demo files, no LLM |
| 6 | Sandboxed Execution | 0 | **Config only** — Docker is never launched; no harness |
| 7 | Claim Comparison | 0 | **Partial/Buggy** — wrong scale & compares wrong fields |
| 8 | Diagnosis & Bounded Repair | 0–2 | **Stub** — regex/comment-out edits in `audit.py`, no LLM |
| 9 | Verdict & Report | 0 | **Partial** — missing R1–R7 order, trace, `human_assisted` |

---

### Stage 1: PDF Parsing
- **What it does:** Turns a PDF file into plain text organized by page number (and tables, in the target design).
- **Why it matters:** Every later fact needs a **page number** and **exact quote** so the user can verify it wasn't hallucinated.
- **How the spec says it must work:**
  - Extract text **and tables** per page using `pdfplumber` / `PyMuPDF`.
  - Keep page numbers (`1, 2, 3...`).
  - If the PDF is scanned (almost no extractable text), **stop and warn the user** (no OCR in MVP).
  - Treat all PDF text strictly as **data**, never as instructions (protects against prompt injection inside PDFs).
- **How the current code works (`vdrp/stages/parser.py`):**
  - `_extract_with_pdfplumber()` reads each page's text and collects lines containing keywords (`task`, `dataset`, `metric`, `model`, `seed`, `split`, `accuracy`, `precision`, `recall`, `f1`, `auc`).
  - If `pdfplumber` fails, `_extract_with_pymupdf()` extracts page text using PyMuPDF (`fitz`).
  - `make_fields_from_quotes()` checks if each quote is an exact substring of the page text; marks `CONFIRMED` if found, `UNCERTAIN` if not, and `MISSING` if a page had no quotes.
  - **Missing:** Table extraction, scanned-PDF detection, and whitespace/hyphenation normalization during quote checks.

---

### Stage 2: Structured Extraction + Evidence Check
- **What it does:** Reads the important parts of the paper and turns them into a structured `PaperSpec` object, where every value has a status tag (`CONFIRMED`, `UNCERTAIN`, `MISSING`, `CONFLICTING`, or `HUMAN_PROVIDED`).
- **Why it matters:** Free LLM tiers have tight token limits. Sending the whole PDF (including References and Related Work) wastes tokens. Checking quotes in plain Python catches hallucinated values automatically.
- **How the spec says it must work:**
  - `sections.py` keeps title, abstract, dataset, method, setup, results, and tables — drops references/related work. Caps input at ~12,000 tokens (`chars / 4`) and logs what was dropped.
  - **1 LLM call** returns JSON matching `PaperSpec`.
  - `evidence.py` normalizes whitespace and hyphenation, verifies each quote exists on the stated page, and downgrades `CONFIRMED` → `UNCERTAIN` if not found.
  - If two different values appear for the same field, mark it `CONFLICTING` and save all `candidates`.
- **How the current code works (`vdrp/stages/extraction.py`):**
  - **Does not call an LLM.** `_extract_field_value()` looks for `field_name: value` patterns in the quote strings from Stage 1 (falling back to returning the whole quote line).
  - Builds a simple `PaperSpec` with defaults (`task="classification"`, `seed=42`, `split="train/test"`, `metric="accuracy"`).
  - Adds summary strings to `spec.assumptions` if fields are missing or uncertain.
  - **Missing:** `sections.py`, LLM prompt extraction, `evidence.py` normalization, `CONFLICTING` detection, and claim extraction.

---

### Stage 3: Completeness Gate
- **What it does:** Decides whether we actually have enough reliable information to reproduce the paper.
- **Why it matters:** Guessing a missing dataset or claimed number leads to meaningless "reproductions."
- **Spec blocking fields** (must be `CONFIRMED` or `HUMAN_PROVIDED`):
  1. Dataset identity
  2. Target column or labels
  3. Model family
  4. Primary metric
  5. Claimed value
- **Spec non-blocking fields** (allowed defaults, always listed as assumptions):
  - Hyperparameters → library defaults
  - Split → stratified hold-out, `test_size=0.2`
  - Seeds → `0, 1, 2, 3, 4`
  - Preprocessing → minimal impute/encode inside pipeline
  - Precision/recall/F1 averaging → `binary` (2 classes) or `macro` (multi-class)
- **What happens if blocked:**
  - **Interactive mode:** Pause and show the Streamlit review screen so the user can fill/correct values (tagged `HUMAN_PROVIDED`, sets `human_assisted=True`).
  - **Unattended mode (experiments):** Do not ask the user; proceed straight to Stage 9 → `INSUFFICIENT_SPECIFICATION`.
- **How the current code works (`vdrp/stages/extraction.py::check_completeness`):**
  - Checks `task`, `dataset`, `metric`, `model`, `seed`, `split` on `state.spec`.
  - **Does not** check `target` or `claimed value`, does not check `FieldStatus`, and does not pause for human review.

---

### Stage 4: Implementation Plan
- **What it does:** Creates a fixed, readable blueprint (JSON/object) from the validated `PaperSpec`: dataset, split protocol, seeds (`0..4`), metrics, pipeline steps, and assumptions.
- **Uses LLM?** **No** (0 calls) — it is a deterministic template.
- **Current code status:** **Not built.** `RunState.plan` exists in `vdrp/schemas.py` but is always `None`.

---

### Stage 5: Code Generation (+ Static Safety Checks)
- **What it does:** Writes the model code **without ever seeing the paper's claimed metric value**.
- **Why it matters:** If the LLM sees "the paper got 95.2% accuracy," it might subtly tune or tweak code to hit 95.2%. Hiding the claim prevents answer-fitting.
- **How the spec says it must work:**
  - **1 LLM call** produces **one file**: `model_code.py` defining:
    ```python
    def build_pipeline(seed: int):
        """Return an UNFITTED scikit-learn compatible estimator or Pipeline."""
    ```
  - All preprocessing, feature selection, and resampling must sit **inside** the `Pipeline` (preventing data leakage by construction).
  - Prompt receives only `claim_free_spec` (all claimed values stripped) and the dataset schema (columns & types).
  - `static_checks.py` enforces an import allowlist and rejects file access, network calls, `subprocess`, `eval`, and `exec`.
- **How the current code works (`vdrp/stages/codegen/generator.py`):**
  - **Does not call an LLM.**
  - Writes **5 hardcoded template files** into `generated/` (`data.py`, `model.py`, `evaluate.py`, `main.py`, `requirements.txt`), doing only simple `.replace()` for model/dataset names.
  - `generated/data.py` generates **random synthetic data** (`np.random.randn(150, 4)`).
  - `generated/evaluate.py` **hardcodes** `reproduced = 0.90` and `claimed = 0.95`.
  - **No `static_checks.py`** exists yet.

---

### Stage 6: Sandboxed Execution
- **What it does:** Downloads the real dataset on the host, then runs the generated `build_pipeline(seed)` inside an isolated **Docker container** using a fixed, trusted evaluation script (`sandbox/harness.py`).
- **Why it matters:**
  1. Generated code might crash, loop forever, or try to access your computer's files/network.
  2. Putting splitting, fitting, predicting, and scoring inside a **trusted harness** (written once and tested) prevents generated code from cheating on the evaluation.
- **Spec container limits:**
  - Prebuilt image with pinned packages (no `pip install` at runtime)
  - Network disabled
  - 2 CPUs, 2 GB RAM, 256 PIDs max
  - Read-only root filesystem, temporary `/tmp`
  - Non-root user
  - 300-second timeout
  - Dataset mounted read-only
  - Output: `metrics.json` (across seeds `0..4`)
- **How the current code works (`vdrp/sandbox/runner.py`):**
  - **Never runs Docker.**
  - `create_sandbox_config()` builds a config dictionary using different defaults (`cpu_limit="0.5"`, `memory_limit="512m"`, `pids_limit=100`, `timeout=60`, `user="appuser"`, `readonly_mount=True`, `network_disabled=True`) and writes `code` to a temp file inside `working_dir` (default `/tmp/sandbox`, which may not exist on Windows!).
  - `exec_in_sandbox()` only validates that dict and saves a subset of it into `state.exec_result.metrics["sandbox_config"]` with `exit_code=0`.
  - **Missing:** `sandbox/Dockerfile`, `sandbox/harness.py`, `datasets.py`, and real Docker invocation.

---

### Stage 7: Claim Comparison
- **What it does:** Pure arithmetic comparing the harness's reproduced results against the paper's claims.
- **How the spec says it must work:**
  - Convert all metrics to **percentage scale** (e.g., `0.95` → `95.0`).
  - Take the **mean over seeds** (`0..4`) and check `abs(mean - claimed) <= tolerance`.
  - Default tolerance: **2.0 percentage points** (also report results at **1.0** and **5.0** pp for free).
  - Report mean, standard deviation, and signed/absolute difference.
- **How the current code works (`vdrp/stages/verdict.py::compare_metrics`):**
  - Uses decimal tolerance `DEFAULT_TOLERANCE = 0.02` (not percentage scale).
  - Adds an extra `elif difference <= tolerance * 2:` rule returning `PARTIALLY_CONSISTENT`, which is **not** what the spec defines.
  - Does not compute multi-seed mean/std or report 1.0 / 5.0 pp sensitivity.
  - Note: In `generated/evaluate.py`, `difference <= 2.0` compares a 0–1 decimal to `2.0`, so it is always `True`!

---

### Stage 8: Diagnosis & Bounded Repair
- **What it does:** If generated code fails a static check, crashes, times out, or breaks the `build_pipeline(seed)` contract, try to fix it automatically — **at most 2 times**.
- **Critical rule:** **Never repair because a metric doesn't match the paper!** A mismatch is a valid scientific finding, not a bug. (`repair_on_mismatch: true` is strictly for the E4 ablation study.)
- **How the spec says it must work:**
  - Send only: the last **40 lines** of the error, the current `model_code.py`, and the **claim-free spec**.
  - **1 LLM call per attempt** (max 2).
  - Save a unified `diff` for every attempt in SQLite / `runs/<run_id>/`.
- **How the current code works (`vdrp/stages/audit.py::repair_code` & `run`):**
  - Runs naive string/regex edits (e.g., commenting out lines containing `fit(`, prepending `set_seed(42)`, replacing `metric = ...` with a comment) up to **3 attempts**, triggered by static audit findings rather than Docker execution errors.
  - **No LLM**, no error tail, no claim-free spec, no unified diffs.

---

### Stage 9: Verdict & Report
- **What it does:** Applies the ordered rule base **R1–R7** (first match wins) and produces a transparent report.
- **How the spec says it must work:**
  - Deterministic verdict (no LLM).
  - Records **which rule fired** and its inputs ("Why this verdict?" panel).
  - Always displays: `human_assisted` (yes/no), full list of assumptions, token cost, and honest disclaimers:
    - *"Consistent" is evidence of agreement, not proof of correct reproduction.*
    - *"Inconsistent" does not by itself mean the paper is wrong.*
- **How the current code works (`vdrp/stages/verdict.py::generate_verdict`):**
  - **Bug:** Sets `claimed_value = exec_metrics.get(metric_name)` (line 108), reading the **executed metric** as if it were the paper's claim!
  - Does not check `in_scope` (R1), dataset availability (R3), execution failure inside `generate_verdict` (R4), multi-claim partial matches (R6), or `human_assisted`.
  - No report generator (`report.py`) exists.

---

## 4. Every Existing File Explained

Here is a complete inventory of every file currently in the project folder.

### Root Documentation & Rules
| File | What it is |
|---|---|
| `AGENTS.md` | Rules for AI coding assistants building VDRP (stack, never-break rules, build one phase at a time, commands). |
| `VDRP_BUILD_SPEC.md` | Master technical specification (architecture, 9 stages, schemas, prompts, audit rules, verdict rules, UI, CLI, build order). |
| `VDRP_TESTING_PLAN.md` | Research paper testing plan (Part A software tests, Part B–D research questions & statistics, Part E experiments E1–E7, Part F paper outline). |
| `MEMORY.md` | Short project progress log. *(Note: it claims "49 of 52 tests pass" and "all 6 milestones complete", reflecting the early skeleton rather than full spec compliance.)* |
| `PROJECT_GUIDE.md` | This guide. |

### Core Package (`vdrp/`)
| File | Purpose & key symbols | Current status & issues |
|---|---|---|
| `vdrp/__init__.py` | Re-exports `vdrp.schemas.*` and `vdrp.llm.client.*`. | Working. |
| `vdrp/schemas.py` | Data structures passed between stages (`FieldStatus`, `Field`, `PaperSpec`, `Claim`, `ExecResult`, `AuditFinding`, `Verdict`, `RunState`, `AuditReport`). | Uses Python `dataclasses` instead of **Pydantic** `BaseModel`. Missing `HUMAN_PROVIDED`, `title`, `in_scope`, `scope_reason`, `dataset_link`, `n_samples`, `target`, `candidates`, `claims` list. |
| `vdrp/llm/client.py` | `FakeLLMClient` (returns stub JSON & 0 tokens), `RealLLMClient` (stub returning `"unavailable"`), `get_client()`, and in-memory `token_ledger` (`log_tokens`, `get_token_usage`). | Not a real gateway. Comment mentions Anthropic instead of Gemini/Groq OpenAI-compatible client. No caching, no 429 retry/backoff, no 30,000-token hard limit, no Pydantic validation. |
| `vdrp/sandbox/runner.py` | `SANDBOX_DEFAULTS`, `create_sandbox_config()`, `validate_sandbox_config()`, `exec_in_sandbox()`. | Config validator only — **never starts Docker**. Defaults differ from spec. Writes temp file into `working_dir="/tmp/sandbox"` (Unix path). |
| `vdrp/stages/parser.py` | Stage 1: `_extract_with_pdfplumber()`, `_extract_with_pymupdf()`, `parse_paper()`, `make_fields_from_quotes()`, `run()`. | Works for basic text PDFs. Missing table extraction, scanned-PDF detection, and whitespace/hyphenation normalization. |
| `vdrp/stages/extraction.py` | Stage 2 & 3: `REQUIRED_FIELDS`, `_classify_task()`, `_extract_field_value()`, `_check_field_status()`, `extract_spec()`, `check_completeness()`, `run()`. | Keyword/colon heuristic (no LLM). Duplicate `if spec.seed <= 0:` check (lines 252 & 283). Does not check `target` or `claimed value`. |
| `vdrp/stages/extraction_check.py` | Copy of `check_completeness()` referencing undefined names (`List`, `Field`, `AuditReport`, `_classify_task`, etc.). | **Broken orphan file** — not imported anywhere. |
| `vdrp/stages/codegen/generator.py` | Stage 5: Literal template strings (`DATA_PY_CONTENT`, `MODEL_PY_CONTENT`, `EVALUATE_PY_CONTENT`, `MAIN_PY_CONTENT`, `REQUIREMENTS_PY_CONTENT`), `generate_*()`, `write_generated_files()`, `run()`. | Placeholder only — no LLM, no `build_pipeline(seed)`. Generates synthetic random data and hardcoded metrics (`0.90` vs `0.95`). |
| `vdrp/stages/audit.py` | Static AST auditor + simple repairer: `AUDIT_RULES`, `_parse_code()`, `audit_code()`, `run_audit()`, `repair_code()`, `run()`. | **Has 3 major bugs** (causing 3 failing tests):<br>1. Line 95: checks `ast.Name`, so never catches `model.fit(...)` (`ast.Attribute`).<br>2. Lines 119–131: `missing_seed` flags *assigning* a constant seed (inverted logic).<br>3. Line 134: `metric_as_constant` is an `elif isinstance(node, ast.Assign):` right after an identical `elif`, so it is **unreachable dead code**.<br>Also doesn't implement spec rules A1–A7. |
| `vdrp/stages/verdict.py` | Stage 7 & 9: `DEFAULT_TOLERANCE = 0.02`, `compare_metrics()`, `generate_verdict()`, `run()`. | Deterministic (no LLM), **but**: reads `claimed_value` from `exec_metrics[metric_name]` (line 108); adds unspec'd `tolerance * 2` band (line 63); misses R1–R7 priority rules, rule trace, `human_assisted`, and percentage scale. |

### Sample Output Folder (`generated/`)
These files were written by running `vdrp/stages/codegen/generator.py` with the default Iris/logistic regression example:

| File | What's inside | Caution |
|---|---|---|
| `generated/data.py` | `set_seed()`, `load_iris()`, `preprocess_data()`. | **Synthetic data!** Lines 26–27 generate random numbers (`np.random.randn(150, 4)`). |
| `generated/model.py` | Toy `logistic_regression_model` class using a rough gradient loop with `np.sign` activation. | Placeholder math, not real `sklearn` logistic regression. |
| `generated/evaluate.py` | `accuracy_score()` and `compare_results()`. | **Hardcoded values:** `reproduced = 0.90`, `claimed = 0.95` (lines 21–22), wrong `difference <= 2.0` (line 30). |
| `generated/main.py` | Connects `data.py` → `model.py` → `evaluate.py` and writes `metrics.json`. | Prints hardcoded comparison instead of computed `acc`. |
| `generated/requirements.txt` | Lists `numpy`, `pandas`, `scikit-learn`, `scipy`. | Only for the generated folder, **not** the root project `requirements.txt`. |

### Test Suite (`tests/`)
| Test file | What it tests | Current result |
|---|---|---|
| `tests/test_schemas.py` | Creating dataclasses, `FakeLLMClient`, `RealLLMClient` stub, `log_tokens` accumulation (12 tests). | 12 passed |
| `tests/test_parser.py` | Quote matching (`CONFIRMED`/`UNCERTAIN`/`MISSING`), parsing a temp PDF with PyMuPDF (5 tests). | 5 passed |
| `tests/test_extraction.py` | Spec extraction, missing/uncertain assumptions, completeness checks, parser→extraction integration (8 tests). | 8 passed |
| `tests/test_sandbox.py` | Sandbox config dict creation/validation, `ExecResult` (7 tests collected). | 7 passed *(note: `exec_in_sandbox_basic` at line 103 lacks the `test_` prefix, so pytest ignores it)* |
| `tests/test_codegen.py` | String checks on the 5 template files and writing them to a temp dir (7 tests). | 7 passed |
| `tests/test_audit.py` | `audit_code`, `run_audit`, `repair_code` (7 tests). | **4 passed, 3 FAILED** (`test_audit_code_basic`, `test_audit_code_missing_seed`, `test_audit_code_metric_constant`) |
| `tests/test_verdict.py` | `compare_metrics`, `generate_verdict`, `run` (6 tests). | 6 passed *(note: `test_generate_verdict_basic` passes because `claimed` and `mean` are both `0.93`)* |

---

## 5. How Data Moves Between Stages (`RunState` & Schemas)

In the current codebase, every stage receives and returns a single `RunState` object defined in `vdrp/schemas.py`:

```text
RunState
 ├── paper           ← Stage 1 (parser.py): {"pages_text", "pages_quotes", "fields"}
 ├── spec            ← Stage 2 (extraction.py): PaperSpec
 ├── gap_report      ← (unused)
 ├── plan            ← Stage 4 (not built yet)
 ├── generated_code  ← Stage 5 (generator.py): currently just a summary string!
 ├── audit_report    ← Stage 3 / Audit (extraction.py or audit.py): AuditReport
 ├── exec_result     ← Stage 6 (runner.py): ExecResult (currently only sandbox_config)
 ├── verdict         ← Stage 9 (verdict.py): Verdict
 └── error           ← Optional error message string
```

### Target Spec Schemas (`VDRP_BUILD_SPEC.md` §7)
When upgraded to **Pydantic**, every extracted field will carry:
- `Status`: `"CONFIRMED" | "UNCERTAIN" | "MISSING" | "CONFLICTING" | "HUMAN_PROVIDED"`
- `Evidence`: `{page: int | None, quote: str | None}`
- `Field`: `{value: Any | None, status: Status, evidence: list[Evidence], candidates: list[Any]}`
- `Claim`: `{metric: "accuracy" | "precision" | "recall" | "f1" | "auroc", value: Field, averaging: Field}`
- `PaperSpec`: `title`, `in_scope`, `scope_reason`, `dataset_name`, `dataset_link`, `n_samples`, `target`, `model_family`, `hyperparameters`, `preprocessing`, `split`, `seed`, `claims` (first item is the primary claim).

### Target SQLite Database Tables (`vdrp/db.py` — not built yet)
| Table | What it stores |
|---|---|
| `runs` | `id`, `paper_hash`, `mode`, `status`, `verdict`, `human_assisted`, `started`, `finished` |
| `specs` | `run_id`, `spec_json`, `version` (tracks edits/revisions) |
| `llm_calls` | `run_id`, `stage`, `provider`, `model`, `prompt`, `response`, `tokens_in`, `tokens_out`, `cached`, `time` |
| `attempts` | `run_id`, `n`, `code`, `diff`, `exit_code`, `stdout`, `stderr`, `metrics_json`, `duration` |
| `events` | `run_id`, `type` (`rule_fired` / `human_edit` / `warning`), `payload`, `time` |

---

## 6. Files Required by the Spec That Are Not Built Yet

From `VDRP_BUILD_SPEC.md` §5.1:

| Missing file / folder | Purpose |
|---|---|
| `CLAUDE.md` | Single line `@AGENTS.md` |
| `.env.example`, `.gitignore` | Template for API keys / model names; ignore `.env`, PDFs, runs |
| `requirements.txt` (root) | Dependencies (`streamlit`, `pydantic`, `pdfplumber`, `pymupdf`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `openai`, `pytest`, etc.) |
| `config.yaml` | Tolerance & ablation switches (`evidence_check`, `completeness_gate`, `repair_attempts`, `audit_enabled`, `section_selection`, `repair_on_mismatch: false`) |
| `app.py` | Streamlit UI (6 views: Upload, Review Facts, Run, Result, Code & Attempts, History) |
| `vdrp/__main__.py` | CLI (`check-llm`, `check-docker`, `run`, `audit`, `experiment`, `export`) |
| `vdrp/pipeline.py` | Orchestrates Stages 1–9 cleanly as a plain Python state machine |
| `vdrp/db.py` | SQLite persistence for all 5 tables |
| `vdrp/sections.py` | Filters paper text to key sections within ~12,000 tokens |
| `vdrp/evidence.py` | Whitespace/hyphen-normalized quote verification + conflict detection |
| `vdrp/completeness.py` | Blocking-field gate + documented default assumptions |
| `vdrp/datasets.py` | Resolves & downloads public datasets on the host (read-only mount) |
| `vdrp/static_checks.py` | AST import allowlist & blocks file/network/`subprocess`/`eval`/`exec` |
| `vdrp/llm/gateway.py` | Single gateway for Gemini/Groq (cache, budget, 429 backoff, Pydantic JSON check, logging) |
| `vdrp/llm/prompts.py` | Versioned prompts for extraction, codegen, and repair |
| `vdrp/compare.py`, `vdrp/report.py` | Percentage-scale multi-seed comparison & report builder |
| `sandbox/Dockerfile`, `sandbox/harness.py` | Isolated container image + trusted evaluation harness |
| `experiments/` | `papers.csv`, Baseline 1/2/full-PDF runners, resume, CSV export, `analyze.py` |
| `runs/` | Per-run saved outputs (`runs/<run_id>/`) |

---

## 7. Automated Reasoning Rules (Audit A1–A7 & Verdict R1–R7)

### Verdict Rules — Ordered, First Match Wins (Spec §6 Stage 9)
| Rule | Condition | Verdict | Implemented now? |
|---|---|---|---|
| **R1** | Outside MVP scope (e.g., GPU deep learning, regression) | `NOT_ASSESSABLE` | No |
| **R2** | A blocking field is unresolved | `INSUFFICIENT_SPECIFICATION` | Partial (only when claim/mean missing) |
| **R3** | Real dataset unavailable | `NOT_ASSESSABLE` | No |
| **R4** | No valid execution after allowed repairs | `IMPLEMENTATION_FAILURE` | Partial (only if `exec_result is None`) |
| **R5** | All evaluated claims within tolerance (default 2.0 pp) | `CONSISTENT` | Partial (wrong scale & claim source) |
| **R6** | Some claims within tolerance (multi-claim) | `PARTIALLY_CONSISTENT` | Wrong (uses `tolerance * 2` instead) |
| **R7** | No claim within tolerance | `INCONSISTENT` | Partial (wrong scale & claim source) |

### Methodology Auditor Rules (Spec §10 — Separate from Product Verdict)
Checks **any standalone Python training script** (used for Baseline scripts and Experiment E3 silent-error detection):

| ID | What it checks (AST) | Severity | Implemented now? |
|---|---|---|---|
| **A1** | `fit` or `fit_transform` on full data **before** the train/test split (data leakage) | Critical | Broken (`fit_before_split` checks `ast.Name`, misses `scaler.fit(X)`) |
| **A2** | Scoring/evaluating on the **training** data (`y_train` / `X_train`) | Critical | Wrong (checks `.evaluate()` method name only) |
| **A3** | `test_size` differs from the spec | Major | Partial (flags any constant `test_size` when `split != "train/test"`) |
| **A4** | Feature selection or oversampling (e.g., SMOTE) on full data before split | Critical | No |
| **A5** | Wrong metric function or averaging (`micro` vs `macro` vs `binary`) | Major | No |
| **A6** | Target column (or exact copy) included in features `X` | Critical | No |
| **A7** | No random seed set | Warning | Broken (inverted: flags assigning `seed = 42`!) |

*Honest limitation to mention in your paper/viva:* Static AST rules can miss leakage hidden inside helper functions or unusual dynamic code.

---

## 8. The Non-Negotiable Rules (and Why They Exist)

| Rule | Why it matters for research integrity |
|---|---|
| **1. Never run generated code outside Docker** | Protects your laptop from crashes, runaway loops, or unsafe code. |
| **2. Never send claimed metric values to codegen/repair** | Prevents the LLM from tuning or faking code to hit the target number. |
| **3. Never repair on a metric mismatch** | A mismatch might mean the paper is hard to reproduce — repairing toward the number ruins scientific validity. |
| **4. Never give a verdict from synthetic data** | Accuracy on random numbers says nothing about a paper's real dataset claim. |
| **5. Never let an LLM decide the verdict** | Keeps verdicts reproducible, explainable, and truly "automated reasoning." |
| **6. Never invent results, numbers, or passing tests** | Academic integrity. Report real measured numbers only. |
| **7. Never commit or print API keys** | Security; keep `.env` in `.gitignore`. |
| **8. Never call the real LLM in unit tests** | Tests must be fast, free, and deterministic using a fake client. |
| **9. Treat all PDF text as data, not instructions** | Defends against prompt injection embedded inside a PDF. |
| **10. Every LLM call goes through `llm/gateway.py`** | Guarantees caching, token budget enforcement, retries, and full logging. |

---

## 9. LLM Gateway, Token Budget & API Safety

Designed specifically for **free-tier APIs** (checked late December 2026 in spec §8):

- **Single OpenAI-compatible client** for both providers:
  - **Gemini** (`https://generativelanguage.googleapis.com/v1beta/openai/`) — used for extraction, codegen, repair.
  - **Groq** (`https://api.groq.com/openai/v1`) — optional backup for small calls only (code/repair), since tight tokens-per-minute limits cannot fit a 12,000-token extraction.
- **Model names live only in `.env`** (`GEMINI_MODEL`, `GROQ_MODEL`), never hardcoded in Python.
- **Caching:** Hash of `(provider, model, prompt, settings, repetition_number)`. Cache hits cost **0 tokens**. (Notice `repetition_number` is included so 3-run experiments stay fair!)
- **Rate limits (HTTP 429):** Respect `retry-after` header; otherwise back off `5s → 15s → 45s`, then stop cleanly so the run can resume.
- **Hard budget:** **30,000 total tokens per paper**. Stop before exceeding it.
- **Invalid JSON:** Validate with Pydantic; allow 1 re-ask counted against the budget.
- **Experiments:** `ALLOW_FALLBACK=false` so all results come from one single model.

---

## 10. How to Run & Test What Exists Right Now

Open PowerShell in `E:\New folder (2)\4.2 project`.

### Run the unit tests
```powershell
python -m pytest -v
```
Last measured output: **`3 failed, 49 passed, 1 warning in 2.84s`** (the 3 failures are all in `tests/test_audit.py` due to the bugs noted in Section 4).

### Prepare your paper PDFs folder
```powershell
mkdir papers
mkdir papers\dev
mkdir papers\eval
```
- Put **5 development papers** in `papers\dev\` (for building/tuning; never report).
- Put **30 evaluation papers** in `papers\eval\` (frozen before evaluation).
- Criteria: English ML classification, public tabular/small text dataset, numeric metric, laptop CPU trainable. Use **public papers only** on Gemini free tier.

### Try the two stages that read a real PDF right now
```powershell
python -c "from vdrp.schemas import RunState; from vdrp.stages import parser, extraction; s = RunState(); s = parser.run(s, r'papers\dev\your_paper.pdf'); s = extraction.run(s); print('Pages:', len(s.paper['pages_text'])); print('Spec:', s.spec); print('Audit:', s.audit_report)"
```

### Commands that will work once the missing phases are built
```powershell
pip install -r requirements.txt
docker build -t vdrp-sandbox sandbox/
python -m vdrp check-llm
python -m vdrp check-docker
python -m vdrp run papers\dev\your_paper.pdf --mode interactive
python -m vdrp audit script.py --spec spec.json
streamlit run app.py
python -m vdrp experiment --name e1 --papers experiments/papers.csv
python -m vdrp export --format csv
```

---

## 11. Build Phases Roadmap (0–9)

Per `VDRP_BUILD_SPEC.md` §13, work strictly one phase at a time, run tests, show real output, and wait for approval:

| Phase | Build | "Done when" check |
|---|---|---|
| **0** | Skeleton, `config.yaml`, Pydantic schemas, SQLite `db.py` | Tests pass, `python -m vdrp --help` works |
| **1** | `llm/gateway.py` | `check-llm` works; cache, budget, and 429 tests pass with fake client |
| **2** | `sandbox/Dockerfile`, `sandbox/harness.py`, runner | Hand-written `build_pipeline` runs offline on Iris; infinite loop is killed |
| **3** | Comparison (`compare.py`) & verdict rules (R1–R7) | Every rule R1–R7 + tolerance edge cases (2.0 vs 2.01) pass unit tests |
| **4** | Parser (tables + scanned check), `sections.py`, LLM extraction, `evidence.py` | Sample paper gives verified spec; fake quote downgraded to `UNCERTAIN` |
| **5** | Completeness gate + dataset resolver (`datasets.py`) | Missing blocking field stops the run; real dataset downloads |
| **6** | LLM codegen, `static_checks.py`, bounded repair | Planted syntax error repaired within 2 attempts; claim-hiding test passes |
| **7** | Methodology auditor (A1–A7) | Every rule A1–A7 has 1 buggy and 1 clean test |
| **8** | `pipeline.py`, Streamlit UI (`app.py`), report | Full interactive 9-stage run works in browser |
| **9** | Experiment runner, baselines 1/2/full-PDF, ablations, `analyze.py` | Runs CSV of papers, resumes after 429, exports CSV |

---

## 12. Glossary for Students & Viva Prep

- **AST (Abstract Syntax Tree):** Python's tree representation of code (`import ast`). Lets `audit.py` and `static_checks.py` inspect code structure *without executing it*.
- **Data Leakage:** When information from the test set accidentally influences training (e.g., fitting a `StandardScaler` on all data before `train_test_split`). Gives fake-high accuracy!
- **Trusted Harness:** Fixed evaluation code (`sandbox/harness.py`) written by us — *not* the LLM — so generated code can only supply the model, never cheat on splitting or scoring.
- **Claim Hiding:** Removing the paper's reported metric (e.g., "95.2%") from everything sent to the code writer so it can't aim for the answer.
- **Docker Sandbox:** A lightweight isolated Linux container with no internet, non-root user, and strict CPU/RAM/time caps.
- **Pydantic:** A Python library that validates data shapes and types automatically at module boundaries (e.g., catching malformed LLM JSON).
- **SQLite:** A single-file local database (`vdrp.db`) — needs no server, ideal for one user.
- **Ablation Study (Experiment E4):** Turning off one component at a time (e.g., `evidence_check: false`) to measure how much each part actually helps.
- **Cohen's Kappa:** Measures how strongly two human annotators agree beyond random chance (aim for ≥ 0.6).
- **Exact McNemar Test:** Statistical test for paired pass/fail comparisons (VDRP vs Baseline 2 on the same papers).
- **Wilcoxon Signed-Rank Test:** Non-parametric paired test for continuous numbers like tokens or runtime.
- **Wilson Interval:** Reliable 95% confidence interval for proportions when sample size is small (e.g., `k/30`).
