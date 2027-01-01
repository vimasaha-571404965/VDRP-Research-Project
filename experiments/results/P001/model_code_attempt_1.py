import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler


def _drop_id_column(X):
    if isinstance(X, pd.DataFrame) and "id" in X.columns:
        return X.drop(columns=["id"])
    return X


class OversampledClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, random_state=42):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)

        classes, counts = np.unique(y, return_counts=True)
        max_count = np.max(counts)

        all_indices = []
        for cls in classes:
            cls_indices = np.where(y == cls)[0]
            if len(cls_indices) < max_count:
                extra = rng.choice(cls_indices, size=max_count - len(cls_indices), replace=True)
                cls_indices = np.concatenate([cls_indices, extra])
            all_indices.append(cls_indices)

        indices = np.concatenate(all_indices)
        X_resampled = X[indices]
        y_resampled = y[indices]

        self.estimator_ = clone(self.estimator) if self.estimator is not None else KNeighborsClassifier()
        self.estimator_.fit(X_resampled, y_resampled)
        self.classes_ = getattr(self.estimator_, "classes_", None)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def build_pipeline(seed: int = 42) -> Pipeline:
    pipeline = Pipeline(
        [
            ("drop_id", FunctionTransformer(_drop_id_column)),
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", MinMaxScaler()),
            ("classifier", OversampledClassifier(estimator=KNeighborsClassifier(), random_state=seed)),
        ]
    )
    return pipeline
