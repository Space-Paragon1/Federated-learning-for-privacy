"""LiRA membership inference against a *federated* model.

The question: given the final global model, can an attacker tell whether a
particular student's record was in some school's training data?

Setup. Every school marks ``per_school`` of its training students as
candidates; its other students are always used. The target run trains on a
random half of the candidates; ``n_shadow`` shadow runs each use their own
random half, with exactly the same federated procedure (rounds, sampling,
local steps, DP). LiRA then compares the target model's confidence on each
candidate with the IN and OUT confidence distributions from the shadow runs.
"""
from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from fedpriv.attacks.membership_inference import lira_attack, roc_curve
from fedpriv.data.dataset import ClientSplit, FederatedDataset
from fedpriv.fl.trainer import FLConfig, run_federated
from fedpriv.models import build_model


def candidate_pool(ds: FederatedDataset, per_school: int, rng: np.random.Generator):
    """Pick up to ``per_school`` training students per school as the MIA candidates."""
    owners, rows = [], []
    for cid in ds.client_ids:
        n = ds.clients[cid].n_train
        idx = rng.choice(n, size=min(per_school, n), replace=False)
        owners.extend([cid] * len(idx))
        rows.extend(idx.tolist())
    owners, rows = np.array(owners), np.array(rows)
    x = np.vstack([ds.clients[c].x_train[r] for c, r in zip(owners, rows)])
    y = np.array([ds.clients[c].y_train[r] for c, r in zip(owners, rows)])
    return owners, rows, x, y


def restrict(ds: FederatedDataset, owners: np.ndarray, rows: np.ndarray,
             mask: np.ndarray) -> FederatedDataset:
    """A copy of ``ds`` without the candidates whose ``mask`` entry is False."""
    clients = {}
    for cid, c in ds.clients.items():
        keep = np.ones(c.n_train, dtype=bool)
        keep[rows[(owners == cid) & ~mask]] = False
        clients[cid] = ClientSplit(c.x_train[keep], c.y_train[keep], c.x_val, c.y_val,
                                   c.x_test, c.y_test, c.groups_test)
    return FederatedDataset(clients, ds.feature_names, ds.name)


def roc_points(scores: np.ndarray, members: np.ndarray, n: int = 120) -> tuple[list, list]:
    """The attack ROC curve thinned to ~n points on a log-spaced FPR grid."""
    fpr, tpr = roc_curve(members.astype(float), scores)
    grid = np.unique(np.r_[0.0, np.logspace(-4, 0, n)])
    tpr_at = [float(tpr[fpr <= g].max()) if (fpr <= g).any() else 0.0 for g in grid]
    return grid.tolist(), tpr_at


def run_lira(ds: FederatedDataset, cfg: FLConfig, per_school: int, n_shadow: int,
             seed: int, progress: Callable[[str], None] | None = None) -> dict:
    rng = np.random.default_rng(seed)
    owners, rows, x, y = candidate_pool(ds, per_school, rng)
    model = build_model(cfg.model, ds.n_features, **cfg.model_kwargs)
    counter = iter(range(10_000))

    def fit(mask: np.ndarray):
        run_cfg = copy.deepcopy(cfg)
        run_cfg.seed = seed * 1000 + next(counter)
        run_cfg.eval_every = cfg.rounds
        res = run_federated(restrict(ds, owners, rows, mask), run_cfg, model=model)
        if progress:
            progress(".")
        return res

    target_mask = rng.random(len(y)) < 0.5
    target = fit(target_mask)
    result, scores = lira_attack(lambda mask, _rng: fit(mask).theta, model, x, y, target_mask,
                                 target.theta, rng, n_shadow=n_shadow, return_scores=True)
    fpr, tpr = roc_points(scores, target_mask)
    privacy = target.privacy
    return {**result.to_dict(), "roc_fpr": fpr, "roc_tpr": tpr, "n_shadow": n_shadow,
            "per_school": per_school, "n_candidates": len(y),
            "target_auroc": target.final["auroc"],
            "epsilon_school": privacy.get("epsilon"),
            "epsilon_student": privacy.get("student_level", {}).get("epsilon_max")}
