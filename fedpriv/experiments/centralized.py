"""Centralized baseline: one model trained on all schools' pooled data.

This is the utility upper bound that federated training is compared against.
It has no privacy protection at all: every student record is collected in one
place.
"""
from __future__ import annotations

import numpy as np

from fedpriv.data.dataset import FederatedDataset
from fedpriv.fl.trainer import evaluate_model
from fedpriv.models import build_model


def train_centralized(ds: FederatedDataset, model_name: str = "logreg", steps: int = 2500,
                      lr: float = 0.1, l2: float = 1e-3, seed: int = 0, model_kwargs=None):
    x, y = ds.pooled("train")
    model = build_model(model_name, ds.n_features, **(model_kwargs or {}))
    theta = model.init_params(np.random.default_rng(seed))
    for _ in range(steps):
        theta -= lr * model.grad(theta, x, y, l2)
    return model, theta


def run_centralized(ds: FederatedDataset, seed: int = 0, model_name: str = "logreg",
                    steps: int = 2500, lr: float = 0.1, l2: float = 1e-3) -> dict:
    model, theta = train_centralized(ds, model_name, steps, lr, l2, seed)
    final, threshold, groups = evaluate_model(model, theta, ds, with_subgroups=True)
    return {"final": final, "threshold": threshold, "subgroups": groups,
            "_model": model, "_theta": theta}
