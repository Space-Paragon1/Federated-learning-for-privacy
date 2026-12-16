"""Student-level differential privacy via local DP-SGD (Abadi et al., 2016).

School-level DP (``fedpriv.privacy.dp``) protects the participation of a whole
school, but the noise is added by the server, so a curious server still sees
every school's raw update. Here each school runs DP-SGD on its own students
before anything leaves the building:

1. Poisson-sample each student with probability ``q`` per local step,
2. clip each sampled student's gradient to L2 norm ``C``,
3. add N(0, σ²C²) noise to the sum and divide by the expected batch ``q·n``.

The guarantee is per *student* and holds even against the server. A student
belongs to exactly one school, so their privacy loss only grows in rounds where
that school takes part: a school that participated ``k`` times has run
``k · steps`` subsampled-Gaussian steps. We report the worst case over schools.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fedpriv.models.base import Model
from fedpriv.privacy.accountant import compute_epsilon


def dp_sgd_update(model: Model, theta_global: np.ndarray, x: np.ndarray, y: np.ndarray,
                  cfg, rng: np.random.Generator) -> np.ndarray:
    """Local DP-SGD from ``theta_global``; returns the update Δ.

    ``cfg`` is a :class:`fedpriv.fl.client.LocalTrainConfig` with ``dp_sgd`` enabled.
    The L2 and FedProx terms do not depend on any student's data, so they are
    added after the noisy, clipped data gradient without affecting privacy.
    """
    dp = cfg.dp_sgd
    theta = theta_global.copy()
    n = len(y)
    expected_batch = max(dp.sample_rate * n, 1.0)
    for _ in range(cfg.steps):
        mask = rng.random(n) < dp.sample_rate
        g = np.zeros_like(theta)
        if mask.any():
            per_ex = model.per_example_grads(theta, x[mask], y[mask])
            norms = np.linalg.norm(per_ex, axis=1, keepdims=True)
            per_ex = per_ex * np.minimum(1.0, dp.clip_norm / np.maximum(norms, 1e-12))
            g = per_ex.sum(axis=0)
        g = (g + rng.normal(0.0, dp.noise_multiplier * dp.clip_norm, size=theta.shape)) \
            / expected_batch
        g = g + model.l2_grad(theta, cfg.l2)
        if cfg.fedprox_mu > 0.0:
            g = g + cfg.fedprox_mu * (theta - theta_global)
        theta -= cfg.lr * g
    return theta - theta_global


def student_level_epsilon(cfg, participations: Mapping[str, int]) -> dict:
    """Worst-case and median student-level ε given how often each school took part."""
    dp = cfg.local.dp_sgd
    counts = np.array([participations.get(c, 0) for c in participations] or [0])
    unique = {int(k): compute_epsilon(dp.sample_rate, dp.noise_multiplier,
                                      int(k) * cfg.local.steps, dp.target_delta)
              for k in np.unique(counts)}
    eps = np.array([unique[int(k)] for k in counts])
    return {
        "unit": "student (record-level DP, holds against the server)",
        "epsilon_max": float(eps.max()),
        "epsilon_median": float(np.median(eps)),
        "delta": dp.target_delta,
        "noise_multiplier": dp.noise_multiplier,
        "clip_norm": dp.clip_norm,
        "sample_rate": dp.sample_rate,
        "local_steps": cfg.local.steps,
        "max_participations": int(counts.max()),
    }
