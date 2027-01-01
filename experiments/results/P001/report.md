# VDRP Verification Report: Exploring Binary Classification Models for Parkinson’s Disease Detection

- **Run ID:** `run-cf77319503`
- **Mode:** `interactive`
- **Verdict:** **`INCONSISTENT`**
- **Rule fired:** `R7`
- **Reason:** 0 of 5 evaluated claim(s) are within 2.0 percentage points.
- **Human-assisted:** yes
- **Dataset source:** `local:pd_speech_features.csv`
- **Tokens used:** 16889 (in=16080, out=809, cached_calls=1)

## Claimed vs Obtained (percentage scale)

| Metric | Claimed (%) | Mean (%) | Std (%) | Diff (pp) | Within 1 pp | Within 2 pp | Within 5 pp |
|---|---|---|---|---|---|---|---|
| `accuracy` | 98.52 | 81.58 | 3.45 | -16.94 | no | no | no |
| `auroc` | 97.30 | 93.05 | 1.64 | -4.25 | no | no | yes |
| `precision` | 98.00 | 94.39 | 1.20 | -3.61 | no | no | yes |
| `recall` | 98.00 | 80.00 | 5.03 | -18.00 | no | no | no |
| `f1` | 97.00 | 86.52 | 2.93 | -10.48 | no | no | no |

## Why this verdict?

Rule **`R7`** fired on these inputs:

```json
{
  "tolerance_pp": 2.0,
  "evaluated_claims": 5,
  "matched_claims": 0,
  "metrics": [
    {
      "metric": "accuracy",
      "claimed_pct": 98.52,
      "reproduced_mean_pct": 81.57894736842105,
      "abs_diff_pct": 16.94105263157895,
      "within_tolerance": false
    },
    {
      "metric": "auroc",
      "claimed_pct": 97.3,
      "reproduced_mean_pct": 93.05423190378943,
      "abs_diff_pct": 4.24576809621057,
      "within_tolerance": false
    },
    {
      "metric": "precision",
      "claimed_pct": 98.0,
      "reproduced_mean_pct": 94.38875418606608,
      "abs_diff_pct": 3.61124581393392,
      "within_tolerance": false
    },
    {
      "metric": "recall",
      "claimed_pct": 98.0,
      "reproduced_mean_pct": 80.0,
      "abs_diff_pct": 18.0,
      "within_tolerance": false
    },
    {
      "metric": "f1",
      "claimed_pct": 97.0,
      "reproduced_mean_pct": 86.52288239117381,
      "abs_diff_pct": 10.47711760882619,
      "within_tolerance": false
    }
  ]
}
```

## Assumptions

- Hyperparameters not fully specified; using library defaults.
- Random seed unspecified; using default seeds [0, 1, 2, 3, 4].
- Preprocessing unspecified; applying only what is needed to run (impute/encode) inside the pipeline.
- Averaging unspecified for precision; using binary for 2 classes or macro otherwise.
- Averaging unspecified for recall; using binary for 2 classes or macro otherwise.
- Averaging unspecified for f1; using binary for 2 classes or macro otherwise.

## Repair Attempts

### Attempt 1
- **Diagnosis:** The dependency `imblearn` is not available in the environment, so the random oversampling step must be implemented directly using standard `scikit-learn` components.
```diff
--- model_code_v0.py
+++ model_code_v1.py
@@ -1,8 +1,9 @@
+import numpy as np
 import pandas as pd
-from imblearn.over_sampling import RandomOverSampler
-from imblearn.pipeline import Pipeline
+from sklearn.base import BaseEstimator, ClassifierMixin, clone
 from sklearn.impute import SimpleImputer
 from sklearn.neighbors import KNeighborsClassifier
+from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
 
 
@@ -12,14 +13,50 @@
     return X
 
 
+class OversampledClassifier(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, random_state=42):
+        self.estimator = estimator
+        self.random_state = random_state
+
+    def fit(self, X, y):
+        X = np.asarray(X)
+        y = np.asarray(y)
+        rng = np.random.RandomState(self.random_state)
+
+        classes, counts = np.unique(y, return_counts=True)
+        max_count = np.max(counts)
+
+        all_indices = []
+        for cls in classes:
+            cls_indices = np.where(y == cls)[0]
+            if len(cls_indices) < max_count:
+                extra = rng.choice(cls_indices, size=max_count - len(cls_indices), replace=True)
+                cls_indices = np.concatenate([cls_indices, extra])
+            all_indices.append(cls_indices)
+
+        indices = np.concatenate(all_indices)
+        X_resampled = X[indices]
+        y_resampled = y[indices]
+
+        self.estimator_ = clone(self.estimator) if self.estimator is not None else KNeighborsClassifier()
+        self.estimator_.fit(X_resampled, y_resampled)
+        self.classes_ = getattr(self.estimator_, "classes_", None)
+        return self
+
+    def predict(self, X):
+        return self.estimator_.predict(X)
+
+    def predict_proba(self, X):
+        return self.estimator_.predict_proba(X)
+
+
 def build_pipeline(seed: int = 42) -> Pipeline:
     pipeline = Pipeline(
         [
             ("drop_id", FunctionTransformer(_drop_id_column)),
             ("imputer", SimpleImputer(strategy="mean")),
             ("scaler", MinMaxScaler()),
-            ("oversampler", RandomOverSampler(random_state=seed)),
-            ("classifier", KNeighborsClassifier()),
+            ("classifier", OversampledClassifier(estimator=KNeighborsClassifier(), random_state=seed)),
         ]
     )
     return pipeline
```

## Disclaimers

- Consistent is evidence of agreement, not proof of correct reproduction.
- Inconsistent does not by itself mean the paper is wrong.
