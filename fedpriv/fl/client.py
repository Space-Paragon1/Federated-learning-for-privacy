"""Client-side local training.

A school receives the global parameters, trains locally, and returns only the
*update* Δ = θ_local − θ_global. Supported local objectives:

* FedAvg   – plain (mini-batch or full-batch) gradient descent
* FedProx  – adds (μ/2)·||θ − θ_global||² to curb client drift (Li et al., 2020)
* DP-SGD   – per-example clipping + Gaussian noise for *student-level* DP
             (Abadi et al., 2016); see ``fedpriv.privacy.dpsgd``
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fedpriv.models.base import Model


@dataclass
class DPSGDConfig:
    enabled: bool = False
    noise_multiplier: float = 1.0
    clip_norm: float = 1.0
    sample_rate: float = 0.1     # Poisson sampling rate of students per local step
    target_delta: float = 1e-5


@dataclass
class LocalTrainConfig:
    steps: int = 200
    lr: float = 0.05
    l2: float = 1e-3
    batch_size: int | None = None   # None = full-batch gradient descent
    fedprox_mu: float = 0.0
    dp_sgd: DPSGDConfig = field(default_factory=DPSGDConfig)


def local_update(model: Model, theta_global: np.ndarray, x: np.ndarray, y: np.ndarray,
                 cfg: LocalTrainConfig, rng: np.random.Generator) -> np.ndarray:
    """Run local training from ``theta_global`` and return the update Δ."""
    if cfg.dp_sgd.enabled:
        from fedpriv.privacy.dpsgd import dp_sgd_update

        return dp_sgd_update(model, theta_global, x, y, cfg, rng)

    theta = theta_global.copy()
    n = len(y)
    for _ in range(cfg.steps):
        if cfg.batch_size is not None and cfg.batch_size < n:
            idx = rng.choice(n, size=cfg.batch_size, replace=False)
            g = model.grad(theta, x[idx], y[idx], cfg.l2)
        else:
            g = model.grad(theta, x, y, cfg.l2)
        if cfg.fedprox_mu > 0.0:
            g = g + cfg.fedprox_mu * (theta - theta_global)
        theta -= cfg.lr * g
    return theta - theta_global
