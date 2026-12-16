"""Client-level differential privacy: DP-FedAvg (McMahan et al., 2018).

Privacy unit
------------
The guarantee is **school-level**: the trained model is (ε, δ)-indistinguishable
from one trained without any single school's participation. That covers every
student in that school at once. Student-level (record-level) DP is a different,
complementary guarantee; see ``fedpriv.privacy.dpsgd``.

Mechanism (per round)
---------------------
1. Each school participates independently with probability q (Poisson sampling,
   which is what the accountant's privacy amplification assumes).
2. Each participant's model update Δ_i is clipped to L2 norm ≤ C.
3. The server releases  (Σ_i clip(Δ_i) + N(0, σ²C²·I)) / (qN).

Dividing by the *expected* number of participants qN (a fixed denominator)
instead of the realised count keeps the sensitivity of the sum at C. Noise is
calibrated to the sensitivity of the **sum**. The earlier version of this
project added σC noise to the *average*, which used ~10x more noise than the
reported ε required.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DPConfig:
    enabled: bool = False
    noise_multiplier: float = 1.0   # σ: noise std / clip norm
    clip_norm: float = 1.0          # C: L2 bound on each school's update
    target_delta: float = 1e-5      # δ
    target_epsilon: float | None = None  # if set, σ is calibrated to reach this ε


def clip_by_l2(v: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale ``v`` down so that ||v||_2 ≤ max_norm (no-op if already inside)."""
    norm = float(np.linalg.norm(v))
    if norm > max_norm > 0:
        return v * (max_norm / norm)
    return v


def clip_rows(mat: np.ndarray, max_norm: float) -> tuple[np.ndarray, np.ndarray]:
    """Clip each row to L2 norm ≤ max_norm. Returns (clipped, original_norms)."""
    norms = np.linalg.norm(mat, axis=1)
    scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
    return mat * scale[:, None], norms


def dp_fedavg_aggregate(deltas: np.ndarray, cfg: DPConfig, expected_clients: float,
                        rng: np.random.Generator, n_params: int | None = None) -> tuple[np.ndarray, dict]:
    """Clip, sum, add Gaussian noise, divide by the expected participant count.

    ``deltas`` may have zero rows (no school sampled this round); the server
    still releases pure noise, which is required for the guarantee to hold.
    """
    p = deltas.shape[1] if deltas.size else int(n_params or 0)
    if deltas.size:
        clipped, norms = clip_rows(deltas, cfg.clip_norm)
        total = clipped.sum(axis=0)
    else:
        norms = np.zeros(0)
        total = np.zeros(p)
    noise = rng.normal(0.0, cfg.noise_multiplier * cfg.clip_norm, size=p)
    info = {
        "frac_clipped": float((norms > cfg.clip_norm).mean()) if len(norms) else 0.0,
        "median_update_norm": float(np.median(norms)) if len(norms) else 0.0,
        "noise_std_on_average": cfg.noise_multiplier * cfg.clip_norm / expected_clients,
    }
    return (total + noise) / expected_clients, info
