"""Threshold-free and threshold-dependent classification metrics.

The positive class (at-risk) is a minority, so accuracy and F1 at a fixed 0.5
threshold are misleading. We report AUROC / AUPRC (threshold-free), Brier score
and calibration error, and F1 at a decision threshold chosen on validation data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

THRESHOLD_GRID = np.round(np.linspace(0.01, 0.99, 99), 2)


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> BinaryMetrics:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    return BinaryMetrics(
        accuracy=_safe_div(tp + tn, len(y_true)),
        precision=prec,
        recall=rec,
        f1=_safe_div(2 * prec * rec, prec + rec),
    )


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via the Mann-Whitney U statistic (ties count one half)."""
    y = np.asarray(y_true).astype(int)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (step-wise, as in scikit-learn)."""
    y = np.asarray(y_true).astype(int)
    pos = int(y.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    s, y = np.asarray(scores)[order], y[order]
    # Evaluate only at distinct thresholds so tied scores are treated as a block.
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs) - np.asarray(y_true)) ** 2))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y, p = np.asarray(y_true, dtype=float), np.asarray(probs, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def confusion_counts(y_true: np.ndarray, probs: np.ndarray,
                     thresholds: np.ndarray = THRESHOLD_GRID) -> np.ndarray:
    """Confusion counts at each threshold, shape (T, 4) = [tp, fp, fn, tn].

    These counts are the only thing a school needs to share for the server to
    pick a decision threshold federatedly: summing them across schools gives
    exactly the pooled confusion matrix at every threshold.
    """
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(probs)[None, :] >= np.asarray(thresholds)[:, None]
    tp = (pred & y).sum(axis=1)
    fp = (pred & ~y).sum(axis=1)
    fn = (~pred & y).sum(axis=1)
    tn = (~pred & ~y).sum(axis=1)
    return np.stack([tp, fp, fn, tn], axis=1)


def f1_from_counts(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros(len(counts)), where=denom > 0)


def select_threshold(counts: np.ndarray, thresholds: np.ndarray = THRESHOLD_GRID) -> float:
    """Threshold maximising F1 for the (summed) confusion counts."""
    return float(thresholds[int(np.argmax(f1_from_counts(counts)))])


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    m = binary_classification_metrics(y_true, (np.asarray(probs) >= threshold).astype(int))
    return {
        "auroc": roc_auc(y_true, probs),
        "auprc": average_precision(y_true, probs),
        "brier": brier_score(y_true, probs),
        "ece": expected_calibration_error(y_true, probs),
        "threshold": float(threshold),
        "accuracy": m.accuracy,
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "f1_at_0.5": binary_classification_metrics(
            y_true, (np.asarray(probs) >= 0.5).astype(int)).f1,
    }
