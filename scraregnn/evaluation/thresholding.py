"""Select classification threshold on validation set (never on test/query)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    criterion: str = "f1",
) -> float:
    """Choose operating threshold that maximises `criterion` on validation data.

    Parameters
    ----------
    y_true    : binary ground-truth labels
    y_score   : rare-class probability scores
    criterion : 'f1' | 'recall_at_fdr05'

    Returns
    -------
    threshold : float
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)

    if criterion == "f1":
        f1_scores = (2 * precision[:-1] * recall[:-1]
                     / (precision[:-1] + recall[:-1] + 1e-8))
        best_idx = int(np.argmax(f1_scores))
        return float(thresholds[best_idx])

    if criterion == "recall_at_fdr05":
        fdr = 0.05
        fdr_ok = (1.0 - precision[:-1]) <= fdr
        if not fdr_ok.any():
            return 0.5
        idx = np.where(fdr_ok)[0]
        best = idx[np.argmax(recall[idx])]
        return float(thresholds[best])

    raise ValueError(f"Unknown threshold criterion: {criterion}")
