"""Trusted evaluation harness. The LLM never writes or edits this file.

It loads the dataset, splits it, asks model_code.build_pipeline(seed) for an
unfitted estimator, fits it, predicts on the test fold, and writes metrics.json.
Generated code cannot touch splitting or scoring.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA = os.environ.get("VDRP_DATA", "/data/data.csv")
CODE = os.environ.get("VDRP_CODE", "/code/model_code.py")
OUT = os.environ.get("VDRP_OUT", "/out/metrics.json")


def _load_model_module(code_path: str) -> Any:
    spec = importlib.util.spec_from_file_location("model_code", code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load model_code from {code_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "build_pipeline", None)):
        raise ValueError("Contract violation: model_code.py must define build_pipeline(seed).")
    return module


def _check_estimator_contract(model: Any) -> None:
    if not callable(getattr(model, "fit", None)) or not callable(getattr(model, "predict", None)):
        raise ValueError(
            "Contract violation: build_pipeline(seed) must return an estimator with fit() and predict()."
        )


def _compute_metrics(
    model: Any,
    X_test: Any,
    y_test: Any,
    y_pred: Any,
    averaging: str,
) -> dict[str, float]:
    values: dict[str, float] = {
        "accuracy": 100.0 * float(accuracy_score(y_test, y_pred)),
        "precision": 100.0 * float(precision_score(y_test, y_pred, average=averaging, zero_division=0)),
        "recall": 100.0 * float(recall_score(y_test, y_pred, average=averaging, zero_division=0)),
        "f1": 100.0 * float(f1_score(y_test, y_pred, average=averaging, zero_division=0)),
    }
    if callable(getattr(model, "predict_proba", None)):
        try:
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] == 2:
                values["auroc"] = 100.0 * float(roc_auc_score(y_test, proba[:, 1]))
            elif proba.ndim == 2 and proba.shape[1] > 2:
                values["auroc"] = 100.0 * float(
                    roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
                )
        except ValueError:
            pass
    return values


def _summarize(values: list[float]) -> dict[str, Any]:
    return {
        "scores": values,
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main(target: str) -> None:
    module = _load_model_module(CODE)
    seeds_raw = os.environ.get("VDRP_SEEDS", "0,1,2,3,4")
    seeds = [int(s.strip()) for s in seeds_raw.split(",") if s.strip()]
    test_size = float(os.environ.get("VDRP_TEST_SIZE", "0.2"))
    primary_metric = os.environ.get("VDRP_METRIC", "accuracy").strip().lower()
    averaging_env = os.environ.get("VDRP_AVERAGING", "").strip().lower()

    frame = pd.read_csv(DATA)
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' not found in dataset columns: {list(frame.columns)}")
    X = frame.drop(columns=[target])
    y = frame[target]

    n_classes = int(y.nunique(dropna=True))
    averaging = averaging_env if averaging_env else ("binary" if n_classes == 2 else "macro")

    per_metric: dict[str, list[float]] = {}
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        model = module.build_pipeline(seed)
        _check_estimator_contract(model)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        step_metrics = _compute_metrics(model, X_test, y_test, y_pred, averaging)
        for name, val in step_metrics.items():
            per_metric.setdefault(name, []).append(val)

    summary_by_metric = {name: _summarize(vals) for name, vals in per_metric.items()}
    chosen = summary_by_metric.get(primary_metric) or summary_by_metric["accuracy"]

    result = {
        "metric": primary_metric if primary_metric in summary_by_metric else "accuracy",
        "averaging": averaging,
        "seeds": seeds,
        "test_size": test_size,
        "scores": chosen["scores"],
        "mean": chosen["mean"],
        "std": chosen["std"],
        "metrics": summary_by_metric,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python /app/harness.py <target_column>")
    main(sys.argv[1])
