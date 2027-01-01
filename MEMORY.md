# VDRP project memory

Keep this short (under 100 lines). Never store API keys or passwords.

## Current position
- Status: **ALL build phases 0–9 COMPLETE and ALL tests green!**
- Real test status: non-live suite → **118 passed, 0 failed, 1 deselected, 1 warning**; live Docker test passed in Phase 2 (**119 total passing**)
- Live checks: `check-docker` → `Docker server: 29.10.2`, `vdrp-sandbox (present)`; `check-llm` → `gemini-3.8-flash` replied `ready` (`in=8, out=1`, took 14m6s)
- Next step: populate `papers/dev/`, `papers/eval/`, and `experiments/papers.csv`, run a real end-to-end paper in `streamlit run app.py` or CLI, then run experiments E1–E6 (see `VDRP_TESTING_PLAN.md`)
- Blocked by: nothing in code
- Last updated: 2026-12-29

## Spec phases checklist (`VDRP_BUILD_SPEC.md` §13)
- [x] 0 Skeleton, `config.yaml`, `.env.example`, `.gitignore`, root `requirements.txt`, `CLAUDE.md`, Pydantic schemas (`vdrp/models.py`), SQLite (`vdrp/db.py`), CLI (`vdrp/__main__.py`)
- [x] 1 LLM gateway (`vdrp/llm/gateway.py`, `vdrp/llm/prompts.py`, `check-llm`, fake-client tests)
- [x] 2 Docker sandbox (`sandbox/Dockerfile`, `sandbox/harness.py`, `vdrp/sandbox/docker_runner.py`, `check-docker`, live Iris + security tests)
- [x] 3 Comparison (`vdrp/compare.py`, % scale, multi-seed, exact Decimal 1/2/5 pp) & verdict rules R1–R7 (`vdrp/verdict.py`) + trace + synthetic block
- [x] 4 PDF parser (`vdrp/pdf_parser.py`, tables + scanned stop), `vdrp/sections.py` (12k cap), `vdrp/evidence.py` (norm + conflicts), `vdrp/extract.py`
- [x] 5 Completeness gate + Stage 4 plan (`vdrp/completeness.py`) & real dataset resolver (`vdrp/datasets.py`)
- [x] 6 LLM codegen (`vdrp/codegen.py`, claim-free), `vdrp/static_checks.py` (AST allowlist), bounded repair (max 2) + unified diffs
- [x] 7 Methodology auditor A1–A7 (`vdrp/audit.py`, `python -m vdrp audit`, positive & negative tests each)
- [x] 8 `vdrp/pipeline.py`, `vdrp/report.py`, `python -m vdrp run`, Streamlit UI (`app.py`)
- [x] 9 Experiment runner (`vdrp/experiments.py`), `experiments/analyze.py`, `experiments/papers.csv` template, `python -m vdrp experiment` & `export`

## Environment & manual items still to do
- `.env` exists in project root, protected by `.gitignore` (never read, print, or commit)
- `vdrp-sandbox:latest` rebuilt with updated `sandbox/harness.py` (`numpy==2.1.3 pandas==2.2.3 scikit-learn==1.5.2`, UID 1000)
- `xgboost` not yet installed locally; `xgboost`/`imbalanced-learn` not yet in `sandbox/Dockerfile`
- `app.py` syntax-checked; do a live interactive walkthrough in a browser
- Research-paper manual tasks: collect 5 dev + 30 eval PDFs, fill `experiments/papers.csv`, two-annotator labels (Cohen's kappa ≥ 0.6), 15 reference scripts + mutants for E3, user study E6

## Decisions (date: decision, reason)
- 2026-12-29: `pipeline.py` uses distinct `status="rate_limited"` and reuses existing `runs.id` on resume so HTTP 429 stops/resumes cleanly in E1/E4/E5
- 2026-12-29: `experiments.py` masks claimed values from baseline prompts and forces `experiment_mode=True` (fallback off)
- 2026-12-29: `pipeline.py` resolves real dataset before codegen so unavailable datasets return R3 `NOT_ASSESSABLE` with zero wasted codegen tokens
- 2026-12-29: `Decimal` arithmetic in `vdrp/compare.py` for exact `2.0` vs `2.01` tolerance checks

## Session log (newest first, one line each, keep the last 10)
- 2026-12-29: completed **Phase 9** (`test_phase9_experiments.py`: 5/5 passed; non-live suite: **118 passed, 0 failed**; all 6 CLI commands live)
- 2026-12-29: completed **Phase 8** (`test_phase8_pipeline.py`: 4/4 passed; `app.py` and `python -m vdrp run` ready)
- 2026-12-29: fixed 3 bugs in legacy `vdrp/stages/audit.py` → non-live suite **109 passed, 0 failed**
- 2026-12-29: completed **Phase 6** (`test_phase6_codegen.py`: 5/5 passed)
- 2026-12-29: completed **Phase 7** (`test_phase7_audit.py`: 9/9 passed; `python -m vdrp audit` works)
- 2026-12-29: completed **Phase 5** (`test_phase5_gate_datasets.py`: 7/7 passed)
- 2026-12-29: completed **Phase 4** (`test_phase4_extraction.py`: 5/5 passed)
- 2026-12-29: completed **Phase 3** (`test_phase3_verdict.py`: 9/9 passed)
- 2026-12-29: completed **Phase 2** (`test_phase2_sandbox.py`: 5/5 passed incl. live Docker Iris/timeout/net/UID; `check-docker` OK)
- 2026-12-29: completed **Phase 1** (`test_phase0` + `test_phase1_gateway`: 18/18 passed; live `check-llm` exited 0)
