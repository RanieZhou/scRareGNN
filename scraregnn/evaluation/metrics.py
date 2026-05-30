"""Evaluation metrics for rare cell detection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve."""
    if y_true.sum() == 0:
        return 0.0
    return float(average_precision_score(y_true, y_score))


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0 or (y_true == 0).all():
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def recall_at_fdr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fdr: float = 0.05,
) -> tuple[float, float]:
    """Recall at controlled False Discovery Rate.

    Returns
    -------
    recall    : recall value at the FDR threshold
    threshold : operating probability threshold
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # FDR = 1 - precision; find thresholds where FDR <= fdr
    fdr_ok = (1.0 - precision[:-1]) <= fdr
    if not fdr_ok.any():
        return 0.0, 1.0
    idx = np.where(fdr_ok)[0]
    best = idx[np.argmax(recall[idx])]
    return float(recall[best]), float(thresholds[best])


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    fdr: float = 0.05,
) -> dict[str, float]:
    """Compute all standard rare-cell detection metrics."""
    y_pred = (y_score >= threshold).astype(int)
    rec_fdr, _ = recall_at_fdr(y_true, y_score, fdr=fdr)

    return {
        "auprc": compute_auprc(y_true, y_score),
        "auroc": compute_auroc(y_true, y_score),
        f"recall_at_fdr{int(fdr*100)}": rec_fdr,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
