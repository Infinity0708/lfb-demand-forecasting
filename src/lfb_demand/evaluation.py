"""Validation threshold selection and transparent binary-classification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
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

    score_quantiles = np.quantile(probabilities, np.linspace(0.01, 0.99, 99))
    candidates = np.unique(
        np.clip(np.concatenate(([0.0, 0.5, 1.0], score_quantiles)), 0.0, 1.0)
    )

    ranked: list[tuple[float, float, float]] = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        ranked.append(
            (
                f1_score(truth, predictions, zero_division=0),
                recall_score(truth, predictions, zero_division=0),
                float(threshold),
            )
        )
    best_f1, _, best_threshold = max(ranked, key=lambda item: (item[0], item[1], item[2]))
    return best_threshold, best_f1


def binary_metrics(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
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
        "threshold": float(threshold),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
