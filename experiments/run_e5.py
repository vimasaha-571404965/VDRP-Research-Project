import csv
import json
from pathlib import Path

import vdrp.pipeline as pipeline

from vdrp.config import load_config
from vdrp.completeness import apply_human_edit


ROOT = Path(__file__).resolve().parent.parent

E5_DIR = ROOT / "experiments" / "results" / "e5"

GROUPS_FILE = E5_DIR / "e5_paper_groups.csv"

PDF = ROOT / "runs" / "uploads" / "1-s2.0-S1877050924008974-main.pdf"

DATASET = ROOT / "runs" / "uploads" / "pd_speech_features.csv"

CONFIG = (
    ROOT
    / "experiments"
    / "results"
    / "E4"
    / "configs"
    / "full.yaml"
)

CORRECTIONS = {
    "dataset_name": "Parkinson's Disease Speech Features",
    "target": "class",
    "model_family": "K-Nearest Neighbour",
    "split": "70:30",
    "primary_claim.value": 0.9852,
}

original_stage3 = pipeline._continue_from_stage3


def controlled_stage3(result, *, spec, **kwargs):

    edited_spec = spec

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


def main():

    E5_DIR.mkdir(parents=True, exist_ok=True)

    if not GROUPS_FILE.is_file():
        raise FileNotFoundError(GROUPS_FILE)

    with GROUPS_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        papers = list(csv.DictReader(file))

    if not papers:
        raise ValueError("No papers registered for E5")

    if not PDF.is_file():
        raise FileNotFoundError(PDF)

    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)

    if not CONFIG.is_file():
        raise FileNotFoundError(CONFIG)

    # This pilot runner supports P001 only.
    for paper in papers:

        if paper["paper_id"] != "P001":
            raise ValueError(
                "Only P001 is configured. "
                "Other papers require their own verified inputs."
            )

        if paper["group"] != "basic_ml":
            raise ValueError("Unexpected P001 group")

    cfg = load_config(CONFIG)

    results = []

    pipeline._continue_from_stage3 = controlled_stage3

    try:

        for paper in papers:

            print(
                "\nRunning E5:",
                paper["paper_id"],
                paper["group"],
            )

            try:

                result = pipeline.start_run(
                    pdf_path=PDF,
                    data_path=DATASET,
                    mode="interactive",
                    config=cfg,
                    experiment_mode=True,
                )

                verdict = result.verdict

                record = {
                    "paper_id": paper["paper_id"],
                    "group": paper["group"],
                    "run_id": result.run_id,
                    "status": result.status,
                    "verdict": (
                        verdict.verdict if verdict else ""
                    ),
                    "rule": (
                        verdict.rule_fired if verdict else ""
                    ),
                    "attempts": len(result.attempts),
                    "tokens": (
                        verdict.tokens_used if verdict else ""
                    ),
                    "error": result.error or "",
                }

            except Exception as exc:

                record = {
                    "paper_id": paper["paper_id"],
                    "group": paper["group"],
                    "run_id": "",
                    "status": "error",
                    "verdict": "",
                    "rule": "",
                    "attempts": 0,
                    "tokens": "",
                    "error": str(exc),
                }

            results.append(record)

            print(json.dumps(record, indent=2))

    finally:

        pipeline._continue_from_stage3 = original_stage3

    output = E5_DIR / "e5_pilot_runs.csv"

    with output.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "paper_id",
                "group",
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

    print("\nE5 pilot results saved:")
    print(output)


if __name__ == "__main__":
    main()