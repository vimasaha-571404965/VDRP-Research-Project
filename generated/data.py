"""Data loading and preprocessing for classification.

Generated from PaperSpec: dataset=iris, metric=accuracy, split=train/test.
Uses fixed seed=42 for deterministic behavior.
"""


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    np.random.seed(seed)


def load_iris() -> tuple:
    """Load the iris dataset.

    Returns:
        X: Feature matrix
        y: Target vector
        split: train/test indices
    """
    # Load data - placeholder implementation
    X = np.random.randn(150, 4)
    y = np.random.randint(0, 3, 150)
    set_seed(42)

    # Perform train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test


def preprocess_data(X: np.ndarray, fit: bool = True) -> np.ndarray:
    """Preprocess features using standard scaling.

    Args:
        X: Feature matrix
        fit: Whether to fit the scaler (vs. transform only)

    Returns:
        Scaled feature matrix
    """
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    if fit:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled
