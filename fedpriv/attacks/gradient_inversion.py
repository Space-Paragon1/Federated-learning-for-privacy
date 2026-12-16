"""Gradient / update inversion against logistic regression.

For one example (x, y) the logistic-regression gradient is
``g_w = x·r`` and ``g_b = r`` with residual ``r = σ(w·x + b) − y``, so
``x = g_w / g_b`` exactly (Zhu et al., 2019; Geiping et al., 2020). For an
update computed on a batch B over K local steps the same ratio gives a
residual-weighted *average* of the batch:

    x̂ = Δ_w / Δ_b ≈ Σ_i r_i x_i / Σ_i r_i

So the threat depends on what the server actually sees:

==========================  =====================================  ===============
Server sees                 Example                                Leakage
==========================  =====================================  ===============
one student's gradient      FedSGD, batch size 1                   exact record
one school's update         FedAvg without secure aggregation      weighted mean
sum over many schools       secure aggregation                     ~population mean
noised per-school update    local DP-SGD (student-level DP)        degraded
==========================  =====================================  ===============

Central DP-FedAvg (noise added by the server) does **not** protect against a
curious server, which sees each school's raw update before adding noise. It
protects the *released model*. Against the server you need secure aggregation
or noise added on the client.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from fedpriv.models.logistic import LogisticRegression


def invert_update(delta: np.ndarray) -> np.ndarray:
    """Analytical reconstruction x̂ = Δ_w / Δ_b for logistic regression."""
    db = float(delta[-1])
    return delta[:-1] / db if abs(db) > 1e-12 else delta[:-1].copy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


@dataclass(frozen=True)
class LeakageReport:
    batch_size: int
    local_steps: int
    noise_std: float
    mean_best_cosine: float        # cosine(x̂, closest record in the batch)
    frac_recovered: float          # share of trials with cosine ≥ 0.95 to some record
    mean_cosine_to_batch_mean: float
    n_trials: int

    @property
    def risk(self) -> str:
        if self.frac_recovered > 0.5:
            return "HIGH"
        return "MEDIUM" if self.mean_best_cosine > 0.7 else "LOW"

    def to_dict(self) -> dict:
        return {**asdict(self), "reconstruction_risk": self.risk}


def simulate_update(model: LogisticRegression, theta: np.ndarray, xb: np.ndarray,
                    yb: np.ndarray, local_steps: int, lr: float) -> np.ndarray:
    th = theta.copy()
    for _ in range(local_steps):
        th -= lr * model.grad(th, xb, yb, l2=0.0)
    return th - theta


def gradient_leakage(theta: np.ndarray, x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                     batch_size: int = 1, local_steps: int = 1, lr: float = 0.05,
                     noise_std: float = 0.0, n_trials: int = 50) -> LeakageReport:
    """Empirical reconstruction quality for a given protocol setting.

    ``noise_std`` is Gaussian noise added to the update *by the client* before
    upload (as in local DP-SGD). Server-side noise does not belong here.
    """
    model = LogisticRegression(x.shape[1])
    best, rec, to_mean = [], [], []
    for _ in range(n_trials):
        idx = rng.choice(len(y), size=min(batch_size, len(y)), replace=False)
        xb, yb = x[idx], y[idx]
        delta = simulate_update(model, theta, xb, yb, local_steps, lr)
        if noise_std > 0:
            delta = delta + rng.normal(0.0, noise_std, size=delta.shape)
        x_hat = invert_update(delta)
        sims = [cosine(x_hat, xi) for xi in xb]
        best.append(max(sims))
        rec.append(max(sims) >= 0.95)
        to_mean.append(cosine(x_hat, xb.mean(axis=0)))
    return LeakageReport(
        batch_size=int(batch_size), local_steps=int(local_steps), noise_std=float(noise_std),
        mean_best_cosine=float(np.mean(best)), frac_recovered=float(np.mean(rec)),
        mean_cosine_to_batch_mean=float(np.mean(to_mean)), n_trials=n_trials,
    )


def leakage_sweep(theta: np.ndarray, x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                  batch_sizes=(1, 4, 16, 64, 256), noise_levels=(0.0, 0.001, 0.01, 0.1),
                  steps_levels=(10, 100), steps_batches=(1, 16),
                  local_steps: int = 1, lr: float = 0.05, n_trials: int = 50) -> list[dict]:
    """Leakage vs batch size (no noise), client-side noise (batch 1), and the
    number of local steps (FedSGD's one step vs multi-step FedAvg)."""
    out = [gradient_leakage(theta, x, y, rng, b, local_steps, lr, 0.0, n_trials).to_dict()
           for b in batch_sizes]
    out += [gradient_leakage(theta, x, y, rng, 1, local_steps, lr, s, n_trials).to_dict()
            for s in noise_levels if s > 0]
    out += [gradient_leakage(theta, x, y, rng, b, k, lr, 0.0, n_trials).to_dict()
            for b in steps_batches for k in steps_levels if k != local_steps]
    return out
