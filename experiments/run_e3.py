from pathlib import Path
from vdrp.audit import audit_file

BASE = Path(__file__).resolve().parent

SCRIPTS = BASE / "results" / "E3" / "scripts"

SPEC = BASE.parent / "runs" / "run-cf77319503" / "spec.json"

for script in sorted(SCRIPTS.glob("*.py")):

    report = audit_file(
        script,
        spec_path=SPEC,
        default_test_size=0.3
    )

    print(f"\nScript: {script.name}")
    print(f"Clean: {report.clean}")

    for finding in report.findings:
        print(
            finding.rule_id,
            finding.severity,
            finding.line,
            finding.explanation
        )
