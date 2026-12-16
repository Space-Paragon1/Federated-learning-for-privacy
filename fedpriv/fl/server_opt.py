"""Server-side optimizers for federated learning (Reddi et al., ICLR 2021).

The aggregated client update Δ̄ is treated as a pseudo-gradient step. Plain
FedAvg applies it directly (``sgd`` with lr 1). The adaptive variants keep
first and second moments of Δ̄ on the server, which helps when client updates
are noisy (DP) or point in inconsistent directions (heterogeneous schools).

All of them only post-process the aggregate, so they compose with secure
aggregation and keep the DP guarantee unchanged.

Following the paper, there is no bias correction, and τ controls adaptivity.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

OPTIMIZERS = ("sgd", "avgm", "adagrad", "adam", "yogi")


@dataclass
class ServerOptimizer:
    name: str = "sgd"
    lr: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.99
    tau: float = 1e-3
    _m: np.ndarray | None = field(default=None, repr=False)
    _v: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.name not in OPTIMIZERS:
            raise ValueError(f"unknown server optimizer {self.name!r}; choose from {OPTIMIZERS}")

    def step(self, theta: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Return the new global parameters given the aggregated update ``delta``."""
        if self.name == "sgd":
            return theta + self.lr * delta
        if self._m is None:
            self._m = np.zeros_like(delta)
            self._v = np.full_like(delta, self.tau ** 2)
        if self.name == "avgm":
            self._m = self.beta1 * self._m + delta
            return theta + self.lr * self._m
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * delta
        d2 = delta ** 2
        if self.name == "adagrad":
            self._v = self._v + d2
        elif self.name == "adam":
            self._v = self.beta2 * self._v + (1.0 - self.beta2) * d2
        else:  # yogi: additive, sign-controlled update keeps v from growing too fast
            self._v = self._v - (1.0 - self.beta2) * d2 * np.sign(self._v - d2)
        return theta + self.lr * self._m / (np.sqrt(self._v) + self.tau)
