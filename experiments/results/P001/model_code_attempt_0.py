import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler


def _drop_id_column(X):
    if isinstance(X, pd.DataFrame) and "id" in X.columns:
        return X.drop(columns=["id"])
    return X


def build_pipeline(seed: int = 42) -> Pipeline:
    pipeline = Pipeline(
        [
            ("drop_id", FunctionTransformer(_drop_id_column)),
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", MinMaxScaler()),
            ("oversampler", RandomOverSampler(random_state=seed)),
            ("classifier", KNeighborsClassifier()),
        ]
    )
    return pipeline
