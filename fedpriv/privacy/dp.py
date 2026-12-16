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

Mechanisms
----------
The ε above relies on *privacy amplification by sampling*: each school joins
a round by a coin flip that nobody else sees. Real federations rarely work
that way (schools join when they are available), so ``mechanism`` offers two
alternatives that assume nothing about sampling:

* ``poisson`` – the DP-FedAvg above, with amplification (the default).
* ``cyclic``  – DP-FedAvg on a fixed public rota (``fedpriv.fl.sampling.Rota``)
  with fresh noise every round and no amplification: a school that joins r
  times is protected by one Gaussian mechanism of sensitivity C·sqrt(r).
* ``tree``    – DP-FTRL (Kairouz et al. 2021) on the same rota: the server
  releases noisy *running sums* through tree aggregation
  (``fedpriv.privacy.tree``), so the noise on the model grows with log t
  rather than t.

For ``cyclic`` and ``tree`` neighbouring datasets differ in one school's data,
with that school's updates replaced by zeros (zero-out adjacency, as in
Kairouz et al. 2021). That is the fixed-schedule counterpart of the add/remove
notion the Poisson accountant uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fedpriv.privacy.accountant import RDPAccountant, gaussian_epsilon, rdp_gaussian, rdp_to_epsilon
from fedpriv.privacy.tree import ESTIMATORS, TreeAggregator, tree_sensitivity_sq

MECHANISMS = ("poisson", "cyclic", "tree")


@dataclass
class DPConfig:
    enabled: bool = False
    noise_multiplier: float = 1.0   # σ: noise std / clip norm
    clip_norm: float = 1.0          # C: L2 bound on each school's update
    target_delta: float = 1e-5      # δ
    target_epsilon: float | None = None  # if set, σ is calibrated to reach this ε
    mechanism: str = "poisson"      # poisson (DP-FedAvg) | cyclic (no amplification) | tree (DP-FTRL)
    tree_restart: int = 0           # tree: rounds per tree; 0 = least-noise period for the rota
    tree_estimator: str = "efficient"   # tree: efficient (Honaker) | plain

    def __post_init__(self) -> None:
        if self.mechanism not in MECHANISMS:
            raise ValueError(f"unknown DP mechanism {self.mechanism!r}; choose from {MECHANISMS}")
        if self.tree_estimator not in ESTIMATORS:
            raise ValueError(f"unknown tree estimator {self.tree_estimator!r}")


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


class DPRelease:
    """Turns each round's clipped sum into the released update, and tracks ε.

    ``release(total)`` takes Σ_i clip(Δ_i) for the round (already summed, so
    it works the same behind secure aggregation) and returns the update to
    hand to the server optimizer. ``participation`` is the rota's
    (rounds × schools) schedule; it is required for ``cyclic`` and ``tree``.
    """

    def __init__(self, dp: DPConfig, n_params: int, denominator: float,
                 rng: np.random.Generator, sampling_rate: float | None = None,
                 participation: np.ndarray | None = None):
        if dp.mechanism != "poisson" and participation is None:
            raise ValueError(f"the {dp.mechanism} mechanism needs the rota's participation")
        self.dp, self.n_params, self.denominator, self.rng = dp, n_params, denominator, rng
        self.q = sampling_rate
        self.participation = participation
        self.rounds = 0
        self.accountant = RDPAccountant() if dp.mechanism == "poisson" else None
        self.restart = dp.tree_restart if dp.mechanism == "tree" else 1
        self.tree = (TreeAggregator(n_params, dp.noise_multiplier * dp.clip_norm, rng,
                                    restart_every=dp.tree_restart,
                                    estimator=dp.tree_estimator)
                     if dp.mechanism == "tree" else None)
        self._released = np.zeros(n_params)

    def release(self, total: np.ndarray) -> np.ndarray:
        self.rounds += 1
        if self.tree is None:
            noise = self.rng.normal(0.0, self.dp.noise_multiplier * self.dp.clip_norm,
                                    size=self.n_params)
            if self.accountant is not None:
                self.accountant.step(self.q, self.dp.noise_multiplier)
            return (total + noise) / self.denominator
        running = self.tree.add(total)
        update, self._released = (running - self._released) / self.denominator, running
        return update

    def sensitivity_sq(self) -> float:
        """Σ n_v² for the rounds released so far (cyclic and tree)."""
        return tree_sensitivity_sq(self.participation[:self.rounds], self.restart)

    def epsilon_and_order(self) -> tuple[float, int]:
        if self.accountant is not None:
            return self.accountant.epsilon_and_order(self.dp.target_delta)
        return rdp_to_epsilon(rdp_gaussian(self.dp.noise_multiplier, self.sensitivity_sq()),
                              self.dp.target_delta)

    def epsilon(self) -> float:
        if self.accountant is not None:
            return self.accountant.epsilon(self.dp.target_delta)
        return gaussian_epsilon(self.dp.noise_multiplier, self.sensitivity_sq(),
                                self.dp.target_delta)
