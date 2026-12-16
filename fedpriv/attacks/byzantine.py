"""Byzantine (malicious-client) attacks on federated training.

A fixed subset of schools is compromised for the whole run. Each round, the
compromised schools that were sampled replace the update they would honestly
have sent. The trainer calls::

    attacker.poison_data(client_id, x, y) -> (x, y)      # before local training
    attacker.corrupt_round(client_ids, deltas, rng) -> deltas   # before aggregation

Attacks (all untargeted, i.e. they try to degrade the global model):

``sign_flip``    send −λ·Δ instead of Δ
``gaussian``     send pure noise with the same norm as a typical honest update
``scaling``      model replacement: send −m·Δ̄ so the plain average flips sign
``label_flip``   data poisoning: train honestly on 1 − y (no update tampering)
``alie``         "A Little Is Enough" (Baruch et al., 2019): μ − z·s per coordinate,
                 small enough to pass distance- and median-based filters
``ipm``          inner-product manipulation (Xie et al., 2020): −ε·μ

``alie`` and ``ipm`` assume an omniscient attacker that knows the mean and
spread of the honest updates in the round; this is the standard worst case in
the robust-aggregation literature.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

ATTACKS = ("none", "sign_flip", "gaussian", "scaling", "label_flip", "alie", "ipm")


@dataclass
class ByzantineAttacker:
    attack: str
    malicious: frozenset[str]
    scale: float = 1.0          # λ for sign_flip, ε for ipm
    n_total_per_round: int = 10  # expected clients per round, for the ALIE z-score
    _log: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.attack not in ATTACKS:
            raise ValueError(f"unknown attack {self.attack!r}; choose from {ATTACKS}")

    # --------------------------------------------------------------- hooks
    def poison_data(self, client_id: str, x: np.ndarray, y: np.ndarray):
        if self.attack == "label_flip" and client_id in self.malicious:
            return x, 1.0 - y
        return x, y

    def corrupt_round(self, client_ids, deltas: np.ndarray, rng: np.random.Generator):
        bad = np.array([c in self.malicious for c in client_ids], dtype=bool)
        self._log.append(int(bad.sum()))
        if not bad.any() or self.attack in ("none", "label_flip"):
            return deltas
        out = deltas.copy()
        honest = deltas[~bad] if (~bad).any() else deltas
        mu = honest.mean(axis=0)
        if self.attack == "sign_flip":
            out[bad] = -self.scale * deltas[bad]
        elif self.attack == "gaussian":
            typical = np.median(np.linalg.norm(honest, axis=1))
            noise = rng.normal(size=(int(bad.sum()), deltas.shape[1]))
            out[bad] = noise / np.linalg.norm(noise, axis=1, keepdims=True) * typical * 10
        elif self.attack == "scaling":
            out[bad] = -len(deltas) * mu
        elif self.attack == "alie":
            out[bad] = mu - self.alie_z(len(deltas), int(bad.sum())) * honest.std(axis=0)
        elif self.attack == "ipm":
            out[bad] = -self.scale * mu
        return out

    # --------------------------------------------------------------- helpers
    @staticmethod
    def alie_z(n: int, m: int) -> float:
        """z_max from Baruch et al. (2019): the largest shift that a majority still 'agrees' with."""
        s = n // 2 + 1 - m
        return float(norm.ppf(max(n - s, 1) / n)) if n > 0 else 0.0

    def describe(self) -> dict:
        return {"attack": self.attack, "n_malicious": len(self.malicious),
                "malicious": sorted(self.malicious), "scale": self.scale,
                "mean_malicious_per_round": float(np.mean(self._log)) if self._log else 0.0}


def make_attacker(attack: str, client_ids, frac_malicious: float, rng: np.random.Generator,
                  **kw) -> ByzantineAttacker:
    """Compromise ``round(frac · N)`` schools chosen uniformly at random."""
    ids = list(client_ids)
    k = int(round(frac_malicious * len(ids)))
    chosen = rng.choice(len(ids), size=k, replace=False) if k else []
    return ByzantineAttacker(attack, frozenset(ids[i] for i in chosen), **kw)
