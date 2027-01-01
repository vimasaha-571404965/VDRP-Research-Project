"""Command-line interface for VDRP (VDRP_BUILD_SPEC.md section 12)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence


def _cmd_check_llm() -> int:
    """Send one tiny prompt through LLMGateway and report model + token usage."""
    from vdrp.llm.gateway import LLMGateway

    try:
        gateway = LLMGateway(experiment_mode=True)
        result = gateway.ask(
            "Reply with the single word: ready",
            stage="check_llm",
            repetition=int(time.time()),
        )
    except Exception as exc:
        print(f"check-llm failed: {exc}")
        return 1

    print(f"Provider: {result.provider}")
    print(f"Model: {result.model}")
    print(f"Reply: {result.text.strip()}")
    print(
        f"Tokens: in={result.tokens_in}, out={result.tokens_out}, "
        f"total={result.total_tokens}, cached={result.cached}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m vdrp",
        description="VDRP: Verification-Driven Research Paper to Prototype Agent",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "check-llm",
        help="Send a tiny test prompt through the LLM gateway (Phase 1).",
    )
    subparsers.add_parser(
        "check-docker",
        help="Verify Docker and the vdrp-sandbox image are available (Phase 2).",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run the VDRP verification pipeline on a paper PDF.",
    )
    run_parser.add_argument("paper", help="Path to the paper PDF file.")
    run_parser.add_argument(
        "--mode",
        choices=["interactive", "unattended"],
        default="interactive",
        help="Pipeline mode (default: interactive).",
    )
    run_parser.add_argument(
        "--data",
        default=None,
        help="Optional local CSV path for the paper's real dataset.",
    )

    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit a standalone training script against a spec (Phase 7).",
    )
    audit_parser.add_argument("script", help="Path to the Python training script.")
    audit_parser.add_argument("--spec", required=True, help="Path to spec.json.")

    exp_parser = subparsers.add_parser(
        "experiment",
        help="Run an evaluation experiment from a papers CSV.",
    )
    exp_parser.add_argument("--name", required=True, choices=["e1", "e3", "e4", "e5"], help="Experiment name.")
    exp_parser.add_argument("--papers", required=True, help="Path to experiments/papers.csv.")
    exp_parser.add_argument("--reps", type=int, default=3, help="Repetitions per paper/system (default: 3).")

    export_parser = subparsers.add_parser(
        "export",
        help="Export recorded run results.",
    )
    export_parser.add_argument(
        "--format",
        choices=["csv", "json"],
        default="csv",
        help="Export format (default: csv).",
    )
    export_parser.add_argument(
        "--out",
        default=None,
        help="Output file path (default: runs/export.<format>).",
    )

    return parser


def _cmd_check_docker() -> int:
    """Verify Docker Desktop and the vdrp-sandbox image are ready."""
    from vdrp.sandbox.docker_runner import check_docker

    status = check_docker()
    if not status.available:
        print(f"check-docker failed: {status.error}")
        return 1
    print(f"Docker server: {status.server_version}")
    print(f"Sandbox image: {status.image} (present)")
    return 0


def _cmd_audit(script_path: str, spec_path: str) -> int:
    """Audit a standalone training script against a PaperSpec JSON file."""
    from vdrp.audit import audit_file
    from vdrp.config import load_config

    try:
        cfg = load_config()
        report = audit_file(script_path, spec_path, default_test_size=cfg.default_test_size)
    except Exception as exc:
        print(f"audit failed: {exc}")
        return 1

    if report.clean:
        print("Audit clean: no methodology issues detected.")
    else:
        for finding in report.findings:
            print(f"[{finding.rule_id}] ({finding.severity}) line {finding.line}: {finding.explanation}")
    print(f"Note: {report.limitation}")
    return 0


def _cmd_run(paper_path: str, mode: str, data_path: str | None) -> int:
    """Run the 9-stage VDRP pipeline from the CLI."""
    from vdrp.pipeline import start_run

    def _print_stage(stage: str, message: str) -> None:
        print(f"[{stage}] {message}")

    res = start_run(
        paper_path,
        mode=mode,  # type: ignore[arg-type]
        data_path=data_path,
        on_stage=_print_stage,
    )
    if res.status == "error":
        print(f"run failed: {res.error}")
        return 1
    if res.status == "awaiting_review":
        missing = ", ".join(res.gate.unresolved_blocking) if res.gate else "unknown"
        print(
            f"Run {res.run_id} paused for human review (missing/uncertain: {missing}). "
            "Use `streamlit run app.py` to review and supply missing facts, or re-run with --mode unattended."
        )
        return 0
    if res.verdict is not None:
        print(f"Verdict: {res.verdict.verdict} (rule {res.verdict.rule_fired})")
        print(f"Tokens: in={res.tokens_in}, out={res.tokens_out}, total={res.verdict.tokens_used}")
        print(f"Report: {res.artifact_paths.get('report_md', res.run_dir)}")
    return 0


def _cmd_experiment(name: str, papers_csv: str, reps: int) -> int:
    """Run experiment e1, e3, e4, or e5 with resumable CSV output."""
    from vdrp.experiments import run_experiment

    try:
        out = run_experiment(name, papers_csv, repetitions=reps)
    except Exception as exc:
        print(f"experiment failed: {exc}")
        return 1
    print(f"Experiment '{name}' results written to: {out}")
    return 0


def _cmd_export(fmt: str, out_path: str | None) -> int:
    """Export recorded SQLite runs to CSV or JSON."""
    from vdrp.config import load_config
    from vdrp.experiments import export_runs

    try:
        cfg = load_config()
        dest = out_path or f"runs/export.{fmt}"
        out = export_runs(cfg.db_path, dest, fmt=fmt)
    except Exception as exc:
        print(f"export failed: {exc}")
        return 1
    print(f"Exported runs to: {out}")
    return 0


def _not_implemented(command: str, phase: str) -> int:
    """Print a clear message when a CLI subcommand belongs to a later phase."""
    print(f"Command '{command}' is not implemented yet (scheduled for {phase}).")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m vdrp`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-llm":
        return _cmd_check_llm()
    if args.command == "check-docker":
        return _cmd_check_docker()
    if args.command == "run":
        return _cmd_run(args.paper, args.mode, args.data)
    if args.command == "audit":
        return _cmd_audit(args.script, args.spec)
    if args.command == "experiment":
        return _cmd_experiment(args.name, args.papers, args.reps)
    if args.command == "export":
        return _cmd_export(args.format, args.out)

    return _not_implemented(args.command, "unknown")


if __name__ == "__main__":
    sys.exit(main())
