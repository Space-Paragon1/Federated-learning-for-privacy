"""Membership inference attacks (MIA) and the ROC metrics used to score them.

Two attacks are provided:

* **Loss threshold** (Yeom et al., 2018): members tend to have lower loss.
  Cheap, but weak on well-regularised models.
* **LiRA**, the likelihood-ratio attack (Carlini et al., 2022): trains shadow
  models with and without each target record and runs a per-example
  hypothesis test on the target model's logit-scaled confidence. It is the
  standard strong attack in the privacy literature.

Following Carlini et al., the headline metric is the **TPR at a low FPR**
(1% and 0.1%), not AUC: an attack that confidently identifies a handful of
students is a real privacy failure even if its average-case AUC is ≈ 0.5.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

from fedpriv.metrics.classification import roc_auc
from fedpriv.models.base import Model, binary_cross_entropy


@dataclass(frozen=True)
class MIAResult:
    auc: float
    advantage: float        # max(TPR − FPR); 0 = no leakage
    accuracy: float         # best balanced attack accuracy
    tpr_at_fpr10: float     # TPR at FPR ≤ 10%
    tpr_at_fpr1: float      # TPR at FPR ≤ 1%
    tpr_at_fpr01: float     # TPR at FPR ≤ 0.1%
    n_members: int
    n_nonmembers: int
    attack: str = "loss"

    def to_dict(self) -> dict:
        return asdict(self)


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) at every distinct threshold; higher score = 'member'."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order].astype(int)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    pos, neg = max(1, y.sum()), max(1, len(y) - y.sum())
    return np.r_[0.0, fp / neg], np.r_[0.0, tp / pos]


def score_attack(member_scores: np.ndarray, nonmember_scores: np.ndarray,
                 attack: str) -> MIAResult:
    labels = np.r_[np.ones(len(member_scores)), np.zeros(len(nonmember_scores))]
    scores = np.r_[member_scores, nonmember_scores]
    fpr, tpr = roc_curve(labels, scores)

    def tpr_at(max_fpr: float) -> float:
        ok = fpr <= max_fpr
        return float(tpr[ok].max()) if ok.any() else 0.0

    return MIAResult(
        auc=roc_auc(labels, scores),
        advantage=float(np.max(tpr - fpr)),
        accuracy=float(np.max(0.5 * (tpr + 1.0 - fpr))),
        tpr_at_fpr10=tpr_at(0.10), tpr_at_fpr1=tpr_at(0.01), tpr_at_fpr01=tpr_at(0.001),
        n_members=len(member_scores), n_nonmembers=len(nonmember_scores), attack=attack,
    )


def _balanced_sample(rng: np.random.Generator, n_a: int, n_b: int, k: int):
    k = min(k, n_a, n_b)
    return rng.choice(n_a, size=k, replace=False), rng.choice(n_b, size=k, replace=False)


def loss_threshold_attack(model: Model, theta: np.ndarray, x_members: np.ndarray,
                          y_members: np.ndarray, x_nonmembers: np.ndarray,
                          y_nonmembers: np.ndarray, rng: np.random.Generator,
                          n_samples: int = 1000) -> MIAResult:
    """Yeom et al. (2018): score = −loss(x, y); members have lower loss."""
    i, j = _balanced_sample(rng, len(y_members), len(y_nonmembers), n_samples)
    s_in = -binary_cross_entropy(model.predict_proba(theta, x_members[i]), y_members[i])
    s_out = -binary_cross_entropy(model.predict_proba(theta, x_nonmembers[j]), y_nonmembers[j])
    return score_attack(s_in, s_out, "loss")


# Backwards-compatible name used by earlier scripts.
membership_inference_attack = loss_threshold_attack


def _logit_confidence(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(p_y / (1 − p_y)) — approximately Gaussian across shadow models."""
    p_true = np.clip(np.where(y == 1, p, 1.0 - p), 1e-9, 1.0 - 1e-9)
    return np.log(p_true) - np.log1p(-p_true)


def lira_attack(train_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray],
                model: Model, x_pool: np.ndarray, y_pool: np.ndarray,
                target_mask: np.ndarray, theta_target: np.ndarray,
                rng: np.random.Generator, n_shadow: int = 16) -> MIAResult:
    """Online LiRA (Carlini et al., 2022) over a candidate pool.

    ``train_fn(mask, rng)`` trains a model on the pool records where
    ``mask`` is True and returns its parameters, using the *same* training
    procedure as the target. Each shadow model includes every record
    independently with probability ½, which gives about ``n_shadow/2`` IN
    and OUT models per record. ``target_mask`` marks the pool records the
    target model was actually trained on.
    """
    n = len(y_pool)
    conf = np.empty((n_shadow, n))
    inc = np.empty((n_shadow, n), dtype=bool)
    for s in range(n_shadow):
        inc[s] = rng.random(n) < 0.5
        theta_s = train_fn(inc[s], rng)
        conf[s] = _logit_confidence(model.predict_proba(theta_s, x_pool), y_pool)

    target_conf = _logit_confidence(model.predict_proba(theta_target, x_pool), y_pool)
    scores = np.empty(n)
    for i in range(n):
        c_in, c_out = conf[inc[:, i], i], conf[~inc[:, i], i]
        mu_in = c_in.mean() if len(c_in) else conf[:, i].mean()
        mu_out = c_out.mean() if len(c_out) else conf[:, i].mean()
        # Global variances are more stable than per-example ones with few shadows.
        sd_in = max(np.std(c_in) if len(c_in) > 1 else 0.0, 1e-3)
        sd_out = max(np.std(c_out) if len(c_out) > 1 else 0.0, 1e-3)
        scores[i] = (norm.logpdf(target_conf[i], mu_in, sd_in)
                     - norm.logpdf(target_conf[i], mu_out, sd_out))
    return score_attack(scores[target_mask], scores[~target_mask], "lira")
