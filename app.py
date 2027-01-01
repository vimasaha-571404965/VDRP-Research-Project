"""Streamlit UI for VDRP (VDRP_BUILD_SPEC.md section 11).

Six screens: Upload, Review facts, Run, Result, Code & attempts, History.
Statuses are always shown with text AND color (never color alone).
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from vdrp.completeness import apply_human_edit
from vdrp.config import load_config
from vdrp.db import init_db, list_runs
from vdrp.pipeline import PipelineResult, continue_after_review, start_run
from vdrp.sandbox.docker_runner import check_docker

STATUS_COLORS: dict[str, str] = {
    "CONFIRMED": "#1b7f37",
    "HUMAN_PROVIDED": "#0969da",
    "UNCERTAIN": "#9a6700",
    "CONFLICTING": "#cf222e",
    "MISSING": "#57606a",
}


def _status_badge(status: str) -> str:
    color = STATUS_COLORS.get(status, "#57606a")
    return (
        f"<span style='background:{color};color:white;padding:2px 8px;"
        f"border-radius:10px;font-size:0.8em;font-weight:600'>{status}</span>"
    )


def _save_upload(upload, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / upload.name
    path.write_bytes(upload.getvalue())
    return path


def _render_sidebar_status(cfg) -> None:
    st.sidebar.title("VDRP")
    st.sidebar.caption("Verification-Driven Research Paper to Prototype")
    provider = os.getenv("LLM_PROVIDER", "gemini")
    has_key = bool(os.getenv(f"{provider.upper()}_API_KEY", "").strip())
    st.sidebar.markdown(
        f"**LLM:** `{provider}` ({'key set' if has_key else 'key missing in .env'})"
    )
    docker_status = check_docker(config=cfg)
    st.sidebar.markdown(
        f"**Docker:** {'ready' if docker_status.available else 'unavailable'}"
    )
    if not docker_status.available and docker_status.error:
        st.sidebar.caption(docker_status.error)


def _render_upload_tab(cfg) -> None:
    st.header("1. Upload paper")
    pdf_file = st.file_uploader("ML classification paper (PDF)", type=["pdf"])
    csv_file = st.file_uploader("Optional real dataset CSV (overrides download)", type=["csv"])
    mode = st.radio(
        "Mode",
        ["interactive", "unattended"],
        horizontal=True,
        help="Interactive pauses for human review when blocking facts are missing or uncertain.",
    )
    col1, col2 = st.columns(2)
    start_clicked = col1.button("Start VDRP Run", type="primary", disabled=pdf_file is None)
    stop_clicked = col2.button("Stop")

    if stop_clicked:
        st.session_state["stop_requested"] = True
        st.warning("Stop requested. Current run will halt at the next safe checkpoint.")

    if start_clicked and pdf_file is not None:
        st.session_state["stop_requested"] = False
        tmp_dir = Path(cfg.runs_dir) / "uploads"
        saved_pdf = _save_upload(pdf_file, tmp_dir)
        saved_csv = _save_upload(csv_file, tmp_dir) if csv_file is not None else None
        st.session_state["data_path"] = str(saved_csv) if saved_csv else None

        with st.spinner("Running Stages 1–3..."):
            result = start_run(
                saved_pdf,
                mode=mode,  # type: ignore[arg-type]
                data_path=saved_csv,
                config=cfg,
                should_stop=lambda: bool(st.session_state.get("stop_requested", False)),
            )
        st.session_state["result"] = result
        if result.status == "awaiting_review":
            st.warning("Paused at Stage 3 — open the **Review facts** tab to confirm missing fields.")
        elif result.status == "completed" and result.verdict is not None:
            st.success(f"Completed! Verdict: {result.verdict.verdict} (rule {result.verdict.rule_fired})")
        elif result.status == "error":
            st.error(f"Run failed: {result.error}")


def _render_review_tab(cfg) -> None:
    st.header("2. Review extracted facts")
    result: PipelineResult | None = st.session_state.get("result")
    if result is None or result.spec is None:
        st.info("Upload and start a paper run first.")
        return

    spec = result.spec
    db_path = init_db(cfg.db_path)

    fields_to_show = [
        ("dataset_name", "Dataset name", spec.dataset_name),
        ("dataset_link", "Dataset URL (optional)", spec.dataset_link),
        ("target", "Target column", spec.target),
        ("model_family", "Model family", spec.model_family),
        ("split", "Split protocol (optional)", spec.split),
        ("seed", "Random seed (optional)", spec.seed),
    ]
    if spec.claims:
        fields_to_show.append(
            ("primary_claim.value", f"Primary claim ({spec.claims[0].metric})", spec.claims[0].value)
        )

    edits: dict[str, str] = {}
    for path, label, field in fields_to_show:
        ev = field.evidence[0] if field.evidence else None
        page_text = f"p.{ev.page}" if ev and ev.page else "no page"
        quote_text = ev.quote if ev and ev.quote else "—"
        st.markdown(
            f"**{label}** &nbsp; {_status_badge(field.status)} &nbsp; `({page_text})`",
            unsafe_allow_html=True,
        )
        st.caption(f"Quote: {quote_text}")
        if field.candidates:
            st.caption(f"Candidates: {field.candidates}")
        current = "" if field.value is None else str(field.value)
        edits[path] = st.text_input(
            f"Edit {label}",
            value=current,
            key=f"edit_{result.run_id}_{path}",
            label_visibility="collapsed",
        )
        st.divider()

    col1, col2 = st.columns(2)
    confirm = col1.button("Confirm and continue", type="primary")
    stop = col2.button("Stop run")

    if stop:
        st.session_state["stop_requested"] = True
        st.warning("Run stopped.")
        return

    if confirm:
        updated = spec
        for path, new_text in edits.items():
            if not new_text.strip():
                continue
            orig_val: object = None
            if path == "primary_claim.value" and updated.claims:
                field_status = updated.claims[0].value.status
                orig_val = updated.claims[0].value.value
                try:
                    parsed: object = float(new_text)
                except ValueError:
                    parsed = new_text
            else:
                field_obj = getattr(updated, path)
                field_status = field_obj.status
                orig_val = field_obj.value
                parsed = new_text
            value_changed = str(orig_val if orig_val is not None else "") != str(new_text)
            needs_confirm = field_status not in {"CONFIRMED", "HUMAN_PROVIDED"}
            if value_changed or needs_confirm:
                updated = apply_human_edit(updated, path, parsed, db_path=db_path, run_id=result.run_id)

        with st.spinner("Running Stages 4–9 inside Docker sandbox..."):
            resumed = continue_after_review(
                result,
                updated,
                data_path=st.session_state.get("data_path"),
                config=cfg,
                should_stop=lambda: bool(st.session_state.get("stop_requested", False)),
            )
        st.session_state["result"] = resumed
        if resumed.status == "completed" and resumed.verdict is not None:
            st.success(f"Done! Verdict: {resumed.verdict.verdict} (rule {resumed.verdict.rule_fired})")
        elif resumed.status == "awaiting_review":
            st.warning(f"Still missing: {', '.join(resumed.gate.unresolved_blocking if resumed.gate else [])}")
        elif resumed.status == "error":
            st.error(resumed.error)


def _render_run_tab(cfg) -> None:
    st.header("3. Run progress & tokens")
    result: PipelineResult | None = st.session_state.get("result")
    if result is None:
        st.info("No active run yet.")
        return
    used = result.tokens_in + result.tokens_out
    remaining = max(0, cfg.token_budget_per_paper - used)
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", result.status)
    c2.metric("Tokens used", used)
    c3.metric("Tokens remaining", remaining)
    st.progress(min(1.0, used / max(1, cfg.token_budget_per_paper)))
    st.subheader("Stage log")
    st.code("\n".join(result.stage_log) or "(no stages yet)")


def _render_result_tab() -> None:
    st.header("4. Verdict & explanation")
    result: PipelineResult | None = st.session_state.get("result")
    if result is None or result.verdict is None:
        st.info("No verdict yet. Finish a run first.")
        return
    v = result.verdict
    st.subheader(f"Verdict: `{v.verdict}` (rule `{v.rule_fired}`)")
    st.write(v.reason)
    st.write(f"**Human-assisted:** {'yes' if v.human_assisted else 'no'}")

    if v.comparisons:
        rows = [
            {
                "Metric": c.metric,
                "Claimed (%)": round(c.claimed_pct, 2),
                "Mean (%)": round(c.reproduced_mean_pct, 2),
                "Std (%)": round(c.reproduced_std_pct, 2),
                "Diff (pp)": round(c.signed_diff_pct, 2),
                "Within 1 pp": "yes" if c.within_tolerance_by_pp.get("1") else "no",
                "Within 2 pp": "yes" if c.within_tolerance_by_pp.get("2") else "no",
                "Within 5 pp": "yes" if c.within_tolerance_by_pp.get("5") else "no",
            }
            for c in v.comparisons
        ]
        st.dataframe(rows, use_container_width=True)

    with st.expander("Why this verdict?", expanded=True):
        st.json(v.rule_inputs)

    st.subheader("Assumptions")
    for a in v.assumptions or ["None recorded."]:
        st.markdown(f"- {a}")

    st.subheader("Disclaimers")
    for d in v.disclaimers:
        st.caption(f"• {d}")


def _render_code_tab() -> None:
    st.header("5. Code & repair attempts")
    result: PipelineResult | None = st.session_state.get("result")
    if result is None:
        st.info("No run yet.")
        return
    if result.final_code:
        st.subheader("model_code.py")
        st.code(result.final_code, language="python")
    if result.attempts:
        for att in result.attempts:
            with st.expander(f"Repair attempt {att.attempt_n}"):
                st.write(f"**Diagnosis:** {att.diagnosis or '—'}")
                st.code(att.diff or "(no diff)", language="diff")
    if result.exec_result and result.exec_result.stderr:
        with st.expander("Container stderr"):
            st.code(result.exec_result.stderr)


def _render_history_tab(cfg) -> None:
    st.header("6. Run history")
    db_path = init_db(cfg.db_path)
    runs = list_runs(db_path)
    if not runs:
        st.info("No past runs recorded yet.")
        return
    st.dataframe(runs, use_container_width=True)

    selected_id = st.selectbox("Download report for run", [r["id"] for r in runs])
    if selected_id:
        md_path = Path(cfg.runs_dir) / selected_id / "report.md"
        if md_path.exists():
            st.download_button(
                "Download report.md",
                data=md_path.read_text(encoding="utf-8"),
                file_name=f"{selected_id}_report.md",
                mime="text/markdown",
            )


def main() -> None:
    st.set_page_config(page_title="VDRP Agent", layout="wide")
    cfg = load_config()
    _render_sidebar_status(cfg)

    tabs = st.tabs([
        "Upload",
        "Review facts",
        "Run",
        "Result",
        "Code & attempts",
        "History",
    ])
    with tabs[0]:
        _render_upload_tab(cfg)
    with tabs[1]:
        _render_review_tab(cfg)
    with tabs[2]:
        _render_run_tab(cfg)
    with tabs[3]:
        _render_result_tab()
    with tabs[4]:
        _render_code_tab()
    with tabs[5]:
        _render_history_tab(cfg)


if __name__ == "__main__":
    main()
