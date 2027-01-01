"""Phase 7 tests: positive (buggy) and negative (clean) tests for every audit rule A1-A7."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from vdrp.audit import AUDITOR_LIMITATION, audit_script
from vdrp.models import Claim, Field, PaperSpec

REPO_ROOT = Path(__file__).resolve().parent.parent


def _spec(*, metric: str = "f1", averaging: str = "macro", split: str = "80/20") -> PaperSpec:
    return PaperSpec(
        title="Audit Test Spec",
        in_scope=True,
        dataset_name=Field(value="iris", status="CONFIRMED"),
        target=Field(value="species", status="CONFIRMED"),
        model_family=Field(value="LogisticRegression", status="CONFIRMED"),
        split=Field(value=split, status="CONFIRMED"),
        claims=[
            Claim(
                metric=metric,  # type: ignore[arg-type]
                value=Field(value=95.0, status="CONFIRMED"),
                averaging=Field(value=averaging, status="CONFIRMED"),
            )
        ],
    )


CLEAN_SCRIPT = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("iris.csv")
X = df.drop(columns=["species"])
y = df["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f1_score(y_test, y_pred, average="macro"))
"""


def _rules(report) -> set[str]:
    return {f.rule_id for f in report.findings}


def test_clean_script_has_no_findings_and_reports_limitation():
    report = audit_script(CLEAN_SCRIPT, _spec())
    assert report.clean is True
    assert report.limitation == AUDITOR_LIMITATION


def test_a1_fit_before_split_positive_and_negative():
    buggy = """
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=0)
"""
    assert "A1" in _rules(audit_script(buggy, _spec()))
    assert "A1" not in _rules(audit_script(CLEAN_SCRIPT, _spec()))


def test_a2_scoring_on_train_positive_and_negative():
    buggy_metric = """
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
preds = model.predict(X_train)
print(f1_score(y_train, preds, average="macro"))
"""
    assert "A2" in _rules(audit_script(buggy_metric, _spec()))

    buggy_score = """
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print(model.score(X_train, y_train))
"""
    assert "A2" in _rules(audit_script(buggy_score, _spec()))
    assert "A2" not in _rules(audit_script(CLEAN_SCRIPT, _spec()))


def test_a3_wrong_test_size_positive_and_negative():
    buggy = CLEAN_SCRIPT.replace("test_size=0.2", "test_size=0.4")
    assert "A3" in _rules(audit_script(buggy, _spec(split="80/20")))
    assert "A3" not in _rules(audit_script(CLEAN_SCRIPT, _spec(split="80/20")))


def test_a4_feature_selection_or_resampling_on_full_data():
    buggy_select = """
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import train_test_split
selector = SelectKBest(k=2)
X_sel = selector.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_sel, y, test_size=0.2, random_state=0)
"""
    assert "A4" in _rules(audit_script(buggy_select, _spec()))

    buggy_smote = """
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
sm = SMOTE(random_state=0)
X_res, y_res = sm.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=0)
"""
    assert "A4" in _rules(audit_script(buggy_smote, _spec()))

    clean_pipeline = """
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("sm", SMOTE(random_state=42)), ("clf", LogisticRegression(random_state=42))])
pipe.fit(X_train, y_train)
print(f1_score(y_test, pipe.predict(X_test), average="macro"))
"""
    assert "A4" not in _rules(audit_script(clean_pipeline, _spec()))


def test_a5_wrong_metric_or_averaging():
    wrong_metric = CLEAN_SCRIPT.replace("f1_score", "accuracy_score").replace(', average="macro"', "")
    assert "A5" in _rules(audit_script(wrong_metric, _spec(metric="f1", averaging="macro")))

    wrong_avg = CLEAN_SCRIPT.replace('average="macro"', 'average="micro"')
    assert "A5" in _rules(audit_script(wrong_avg, _spec(metric="f1", averaging="macro")))

    assert "A5" not in _rules(audit_script(CLEAN_SCRIPT, _spec(metric="f1", averaging="macro")))


def test_a6_target_column_leaked_into_features():
    buggy_list = CLEAN_SCRIPT.replace('X = df.drop(columns=["species"])', 'X = df[["a", "species"]]')
    assert "A6" in _rules(audit_script(buggy_list, _spec()))

    buggy_copy = CLEAN_SCRIPT.replace(
        'y = df["species"]',
        'y = df["species"]\nX["species_copy"] = df["species"]',
    )
    assert "A6" in _rules(audit_script(buggy_copy, _spec()))

    assert "A6" not in _rules(audit_script(CLEAN_SCRIPT, _spec()))


def test_a7_missing_seed_positive_and_negative():
    buggy = CLEAN_SCRIPT.replace(", random_state=42", "").replace("random_state=42", "")
    assert "A7" in _rules(audit_script(buggy, _spec()))
    assert "A7" not in _rules(audit_script(CLEAN_SCRIPT, _spec()))


def test_cli_audit_command_runs_cleanly(tmp_path: Path):
    script_file = tmp_path / "bad.py"
    script_file.write_text(CLEAN_SCRIPT.replace("test_size=0.2", "test_size=0.5"), encoding="utf-8")
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(_spec().model_dump_json(), encoding="utf-8")

    done = subprocess.run(
        [sys.executable, "-m", "vdrp", "audit", str(script_file), "--spec", str(spec_file)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0
    assert "[A3]" in done.stdout
    assert "static AST rules" in done.stdout
