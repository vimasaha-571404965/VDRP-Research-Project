import csv
import json
from pathlib import Path

from vdrp.config import load_config
from vdrp.pipeline import start_run, continue_after_review
from vdrp.completeness import apply_human_edit

ROOT = Path(__file__).resolve().parent.parent

E4_DIR = ROOT / "experiments" / "results" / "E4"
CONFIG_DIR = E4_DIR / "configs"

PDF = ROOT / "runs" / "uploads" / "1-s2.0-S1877050924008974-main.pdf"
DATASET = ROOT / "runs" / "uploads" / "pd_speech_features.csv"

CONFIGS = [
    "full.yaml",
    "no_evidence.yaml",
    "no_audit.yaml",
    "no_repair.yaml",
]

CORRECTIONS = {
    "dataset_name": "Parkinson's Disease Speech Features",
    "target": "class",
    "model_family": "K-Nearest Neighbour",
    "split": "70:30",
    "primary_claim.value": 0.9852,
}


def run_experiment(config_name):
    cfg = load_config(CONFIG_DIR / config_name)

    print(f"\nRunning E4 configuration: {config_name}")

    result = start_run(
        pdf_path=PDF,
        data_path=DATASET,
        mode="interactive",
        config=cfg,
        experiment_mode=True,
    )

    if result.status == "awaiting_review":
        edited_spec = result.spec

        for field, value in CORRECTIONS.items():
            edited_spec = apply_human_edit(
                edited_spec,
                field,
                value,
            )

        result = continue_after_review(
            result,
            edited_spec,
            data_path=DATASET,
            config=cfg,
            experiment_mode=True,
        )

    return result


def main():
    E4_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for config_name in CONFIGS:
        result = run_experiment(config_name)

        record = {
            "configuration": config_name,
            "run_id": result.run_id,
            "status": result.status,
            "verdict": str(result.verdict) if result.verdict else "",
            "attempts": len(result.attempts),
            "error": result.error or "",
        }

        results.append(record)

        print(json.dumps(record, indent=2))

    output_file = E4_DIR / "e4_runs.csv"

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved E4 results to {output_file}")


if __name__ == "__main__":
    main()