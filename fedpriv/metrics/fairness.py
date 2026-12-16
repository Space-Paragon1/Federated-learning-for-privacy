"""Fairness across schools (clients) and across student subgroups."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from fedpriv.metrics.classification import binary_classification_metrics, roc_auc


@dataclass(frozen=True)
class ClientFairness:
    worst_f1: float
    mean_f1: float
    best_f1: float
    std_f1: float
    worst_auroc: float
    mean_auroc: float
    best_auroc: float
    n_clients: int

    def to_dict(self) -> dict:
        return asdict(self)


def per_client_fairness(client_y: dict[int, np.ndarray], client_p: dict[int, np.ndarray],
                        threshold: float) -> ClientFairness:
    """Spread of per-school F1 and AUROC under one shared model and threshold."""
    f1s, aucs = [], []
    for cid, y in client_y.items():
        p = client_p[cid]
        f1s.append(binary_classification_metrics(y, (p >= threshold).astype(int)).f1)
        auc = roc_auc(y, p)
        if not np.isnan(auc):
            aucs.append(auc)
    if not f1s:
        return ClientFairness(*(0.0,) * 7, n_clients=0)
    aucs = aucs or [float("nan")]
    return ClientFairness(
        worst_f1=float(np.min(f1s)), mean_f1=float(np.mean(f1s)), best_f1=float(np.max(f1s)),
        std_f1=float(np.std(f1s)), worst_auroc=float(np.min(aucs)),
        mean_auroc=float(np.mean(aucs)), best_auroc=float(np.max(aucs)), n_clients=len(f1s),
    )


def subgroup_gaps(y_true: np.ndarray, probs: np.ndarray, groups: dict[str, np.ndarray],
                  threshold: float) -> dict[str, dict]:
    """Group fairness for each binary sensitive attribute.

    * ``equal_opportunity_gap`` – |TPR(group=1) − TPR(group=0)|: are at-risk
      students in both groups equally likely to be flagged for support?
    * ``fpr_gap`` – |FPR(1) − FPR(0)|: are students wrongly flagged equally often?
    * ``auroc`` per group – does the ranking work equally well for both groups?
    * ``calibration_gap`` – |(mean p − mean y)(1) − (mean p − mean y)(0)|: is the
      predicted risk over- or under-stated by the same amount for both groups?
    """
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(probs) >= threshold).astype(int)
    out: dict[str, dict] = {}
    for name, g in groups.items():
        g = np.asarray(g).astype(int)
        stats = {}
        for v in (0, 1):
            m = g == v
            pos, neg = m & (y == 1), m & (y == 0)
            stats[v] = {
                "n": int(m.sum()),
                "tpr": float(pred[pos].mean()) if pos.any() else float("nan"),
                "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
                "auroc": roc_auc(y[m], np.asarray(probs)[m]) if m.any() else float("nan"),
                "citl": float(np.asarray(probs)[m].mean() - y[m].mean()) if m.any()
                else float("nan"),
            }
        out[name] = {
            "equal_opportunity_gap": abs(stats[1]["tpr"] - stats[0]["tpr"]),
            "fpr_gap": abs(stats[1]["fpr"] - stats[0]["fpr"]),
            "calibration_gap": abs(stats[1]["citl"] - stats[0]["citl"]),
            "auroc_group0": stats[0]["auroc"],
            "auroc_group1": stats[1]["auroc"],
            "n_group1": stats[1]["n"],
        }
    return out
