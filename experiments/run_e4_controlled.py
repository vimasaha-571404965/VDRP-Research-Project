import csv
import json
from pathlib import Path

import vdrp.pipeline as pipeline

from vdrp.config import load_config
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


# Preserve original Stage 3 function
original_stage3 = pipeline._continue_from_stage3


def controlled_stage3(result, *, spec, **kwargs):

    edited_spec = spec

    # Apply identical corrections to every configuration
    for field, value in CORRECTIONS.items():
        edited_spec = apply_human_edit(
            edited_spec,
            field,
            value,
        )

    result.spec = edited_spec

    return original_stage3(
        result,
        spec=edited_spec,
        **kwargs,
    )


def run_experiment(config_name):

    cfg = load_config(CONFIG_DIR / config_name)

    print(f"\nRunning controlled E4: {config_name}")

    result = pipeline.start_run(
        pdf_path=PDF,
        data_path=DATASET,
        mode="interactive",
        config=cfg,
        experiment_mode=True,
    )

    return result


def main():

    if not PDF.is_file():
        raise FileNotFoundError(PDF)

    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)

    E4_DIR.mkdir(parents=True, exist_ok=True)

    # Apply corrections before Stage 3
    pipeline._continue_from_stage3 = controlled_stage3

    results = []

    try:

        for config_name in CONFIGS:

            result = run_experiment(config_name)

            verdict = result.verdict

            record = {
                "configuration": config_name,
                "run_id": result.run_id,
                "status": result.status,
                "verdict": verdict.verdict if verdict else "",
                "rule": verdict.rule_fired if verdict else "",
                "attempts": len(result.attempts),
                "tokens": verdict.tokens_used if verdict else "",
                "error": result.error or "",
            }

            results.append(record)

            print(json.dumps(record, indent=2))

    finally:
        # Restore original function
        pipeline._continue_from_stage3 = original_stage3

    output_file = E4_DIR / "e4_no_evidence_retry_2.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "configuration",
                "run_id",
                "status",
                "verdict",
                "rule",
                "attempts",
                "tokens",
                "error",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nControlled E4 results saved:")
    print(output_file)


if __name__ == "__main__":
    main()