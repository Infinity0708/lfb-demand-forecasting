"""Validation threshold selection and transparent binary-classification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def positive_class_scores(estimator: object, features: pd.DataFrame) -> np.ndarray:
    """Return predicted probabilities for the positive high-demand class."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("The estimator must implement predict_proba().")
    probabilities = np.asarray(estimator.predict_proba(features))
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("Expected a two-column binary-class probability matrix.")
    return probabilities[:, 1]


def select_f1_threshold(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    """Choose an F1-maximising threshold using validation observations only."""
    truth = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    if truth.shape[0] != probabilities.shape[0]:
        raise ValueError("y_true and scores must contain the same number of rows.")
    if not np.isfinite(probabilities).all():
        raise ValueError("scores contain non-finite values.")

    precision, recall, thresholds = precision_recall_curve(truth, probabilities)
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best = int(np.argmax(f1_values))
    return float(thresholds[best]), float(f1_values[best])


def binary_metrics(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
    probability_scores: bool = True,
) -> dict[str, float | int]:
    """Calculate ranking and threshold metrics, including confusion-matrix counts."""
    truth = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    roc_auc = roc_auc_score(truth, probabilities) if np.unique(truth).size == 2 else np.nan
    return {
        "observations": int(truth.size),
        "positive_rate": float(truth.mean()),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "roc_auc": float(roc_auc),
        "brier": float(brier_score_loss(truth, probabilities)) if probability_scores else np.nan,
        "threshold": float(threshold),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
