"""Metrics for a rare-failure classifier.

Accuracy is misleading here: about 3% of rows are failures, so predicting
"no failure" every time is about 97% accurate and catches nothing.
We judge models on the failure class instead.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ranking_metrics(y_true, proba) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC (average precision) is the main one."""
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def choose_threshold(y_true, proba, beta: float = 2.0) -> float:
    """Pick the probability cut-off that maximises F-beta.

    beta=2 weights recall twice as much as precision: a missed failure (unplanned
    downtime) is treated as costlier than a false alarm (an extra inspection).
    Ties go to the higher threshold, which gives fewer false alarms.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    candidates = np.unique(np.round(proba, 4))
    best_thr, best_score = 0.5, -1.0
    for thr in candidates:
        pred = (proba >= thr).astype(int)
        if pred.sum() == 0:
            continue
        score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if score > best_score or (score == best_score and thr > best_thr):
            best_thr, best_score = float(thr), float(score)
    return best_thr


def threshold_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Metrics for the failure class at a fixed cut-off."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(fbeta_score(y_true, pred, beta=1, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def always_no_failure(y_true) -> dict[str, float]:
    """The trivial baseline every model must beat."""
    y_true = np.asarray(y_true)
    return {
        "accuracy": float((y_true == 0).mean()),
        "recall": 0.0,
        # PR-AUC of a constant score equals the failure rate.
        "pr_auc": float(y_true.mean()),
    }
