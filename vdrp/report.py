"""Stage 9 report generator: renders Markdown and JSON audit reports to runs/<run_id>/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vdrp.verdict import VerdictReport


def render_markdown_report(
    *,
    run_id: str,
    title: str,
    mode: str,
    verdict: VerdictReport,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cached_calls: int = 0,
    dropped_sections: list[str] | None = None,
    attempts: list[dict[str, Any]] | None = None,
    dataset_source: str = "",
) -> str:
    """Render a transparent, student-readable Markdown verification report."""
    lines: list[str] = [
        f"# VDRP Verification Report: {title}",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Mode:** `{mode}`",
        f"- **Verdict:** **`{verdict.verdict}`**",
        f"- **Rule fired:** `{verdict.rule_fired}`",
        f"- **Reason:** {verdict.reason}",
        f"- **Human-assisted:** {'yes' if verdict.human_assisted else 'no'}",
        f"- **Dataset source:** `{dataset_source or 'unavailable'}`",
        f"- **Tokens used:** {verdict.tokens_used} (in={tokens_in}, out={tokens_out}, cached_calls={cached_calls})",
        "",
    ]

    if verdict.comparisons:
        lines.extend([
            "## Claimed vs Obtained (percentage scale)",
            "",
            "| Metric | Claimed (%) | Mean (%) | Std (%) | Diff (pp) | Within 1 pp | Within 2 pp | Within 5 pp |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for c in verdict.comparisons:
            by = c.within_tolerance_by_pp
            lines.append(
                f"| `{c.metric}` | {c.claimed_pct:.2f} | {c.reproduced_mean_pct:.2f} | "
                f"{c.reproduced_std_pct:.2f} | {c.signed_diff_pct:+.2f} | "
                f"{'yes' if by.get('1') else 'no'} | "
                f"{'yes' if by.get('2') else 'no'} | "
                f"{'yes' if by.get('5') else 'no'} |"
            )
        lines.append("")

    lines.extend([
        "## Why this verdict?",
        "",
        f"Rule **`{verdict.rule_fired}`** fired on these inputs:",
        "",
        "```json",
        json.dumps(verdict.rule_inputs, indent=2, ensure_ascii=False),
        "```",
        "",
    ])

    lines.append("## Assumptions")
    lines.append("")
    if verdict.assumptions:
        for item in verdict.assumptions:
            lines.append(f"- {item}")
    else:
        lines.append("- None recorded.")
    lines.append("")

    if dropped_sections:
        lines.append("## Sections Dropped to Save Tokens")
        lines.append("")
        for sec in dropped_sections:
            lines.append(f"- {sec}")
        lines.append("")

    if attempts:
        lines.append("## Repair Attempts")
        lines.append("")
        for att in attempts:
            lines.append(f"### Attempt {att.get('attempt_n')}")
            if att.get("diagnosis"):
                lines.append(f"- **Diagnosis:** {att['diagnosis']}")
            if att.get("diff"):
                lines.extend(["```diff", att["diff"].rstrip(), "```"])
            lines.append("")

    lines.append("## Disclaimers")
    lines.append("")
    for disc in verdict.disclaimers:
        lines.append(f"- {disc}")
    lines.append("")
    return "\n".join(lines)


def save_run_artifacts(
    run_dir: Path,
    *,
    markdown: str,
    report_payload: dict[str, Any],
    model_code: str = "",
    spec_json: str = "",
    plan_json: str = "",
) -> dict[str, str]:
    """Persist report.md, report.json, and optional code/spec/plan inside runs/<run_id>/."""
    run_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    md_path = run_dir / "report.md"
    md_path.write_text(markdown, encoding="utf-8")
    paths["report_md"] = str(md_path)

    json_path = run_dir / "report.json"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["report_json"] = str(json_path)

    if model_code:
        code_path = run_dir / "model_code.py"
        code_path.write_text(model_code, encoding="utf-8")
        paths["model_code"] = str(code_path)

    if spec_json:
        spec_path = run_dir / "spec.json"
        spec_path.write_text(spec_json, encoding="utf-8")
        paths["spec_json"] = str(spec_path)

    if plan_json:
        plan_path = run_dir / "plan.json"
        plan_path.write_text(plan_json, encoding="utf-8")
        paths["plan_json"] = str(plan_path)

    return paths
