"""Trusted evaluation script. The LLM never writes or edits this file.

It loads the data, splits it, trains the model returned by build_pipeline(seed)
and scores it, so generated code cannot cheat on the evaluation.
"""
import importlib.util
import json
import os
import statistics
import sys

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA = os.environ.get("VDRP_DATA", "/data/data.csv")
CODE = os.environ.get("VDRP_CODE", "/code/model_code.py")
OUT = os.environ.get("VDRP_OUT", "/out/metrics.json")


def main(target: str) -> None:
    spec = importlib.util.spec_from_file_location("model_code", CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    frame = pd.read_csv(DATA)
    X, y = frame.drop(columns=[target]), frame[target]

    scores = []
    for seed in range(5):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        model = module.build_pipeline(seed)
        model.fit(X_train, y_train)
        scores.append(100 * accuracy_score(y_test, model.predict(X_test)))

    result = {"metric": "accuracy", "scores": scores,
              "mean": statistics.mean(scores), "std": statistics.stdev(scores)}
    with open(OUT, "w") as handle:
        json.dump(result, handle)
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1])
