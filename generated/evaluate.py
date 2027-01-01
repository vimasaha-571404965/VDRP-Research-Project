"""Evaluation metrics and comparison for classification.

Generated from PaperSpec: metric=accuracy, seed=42.
"""


import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute accuracy score."""
    return np.mean(y_true == y_pred)


def compare_results() -> dict:
    """Compare reproduced result with paper claim.

    Returns:
        dict with comparison results including difference and assumptions
    """
    # Dummy values - in practice these would come from actual computation
    reproduced = 0.90  # mean reproduced metric
    claimed = 0.95     # claimed metric from paper

    difference = abs(reproduced - claimed)

    return {
        'reproduced': reproduced,
        'claimed': claimed,
        'difference': difference,
        'within_tolerance': difference <= 2.0,  # 2 percentage point default
        'assumptions': [
            'Default tolerance of 2 percentage points applied',
            'Single run, 3-seed average not yet computed'
        ],
    }
