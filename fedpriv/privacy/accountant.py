"""Rényi-DP accounting for the Poisson-subsampled Gaussian mechanism.

Both DP-FedAvg (sample each school with probability q, clip its update, add
Gaussian noise to the sum) and DP-SGD (sample each student with probability q,
clip per-example gradients, add noise) are compositions of the *sampled
Gaussian mechanism* (SGM). This module computes its exact RDP at integer
orders and converts the composed RDP into an (ε, δ) guarantee.

For integer α ≥ 2 the RDP of one SGM step is (Mironov, Talwar & Zhang 2019):

    A_α = Σ_{k=0..α} C(α,k) (1−q)^{α−k} q^k exp((k² − k) / (2σ²))
    RDP(α) = log(A_α) / (α − 1)

RDP composes additively over steps. Conversion to (ε, δ)-DP uses the bound of
Balle et al. (2020) / Canonne, Kamath & Steinke (2020):

    ε = min_α  RDP(α) + log((α−1)/α) − (log δ + log α) / (α − 1)

The implementation is cross-validated against Google's ``dp-accounting``
library in ``tests/test_accountant.py``.

Note: the previous version of this project used ``α q² / (2σ²)`` as the
per-step RDP. That expression is not an upper bound at the sampling rates used
here (q = 0.5) and under-reported ε by up to 2.2×.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, logsumexp

DEFAULT_ORDERS: tuple[int, ...] = tuple(range(2, 129)) + (160, 192, 256, 384, 512)


def _log_a_int(q: float, sigma: float, alpha: int) -> float:
    if q == 1.0:
        return alpha * (alpha - 1) / (2.0 * sigma ** 2)
    k = np.arange(alpha + 1)
    log_binom = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    terms = (log_binom + k * math.log(q) + (alpha - k) * math.log1p(-q)
             + (k * k - k) / (2.0 * sigma ** 2))
    return float(logsumexp(terms))


def rdp_sampled_gaussian(q: float, noise_multiplier: float, steps: int = 1,
                         orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    """RDP at each order after ``steps`` compositions of the SGM."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"sampling rate q must be in [0, 1], got {q}")
    if any(int(a) != a or a < 2 for a in orders):
        raise ValueError("only integer orders >= 2 are supported")
    if q == 0.0 or steps == 0:
        return np.zeros(len(orders))
    if noise_multiplier <= 0.0:
        return np.full(len(orders), np.inf)
    return np.array([steps * _log_a_int(q, noise_multiplier, int(a)) / (a - 1) for a in orders])


def rdp_to_epsilon(rdp: np.ndarray, delta: float,
                   orders: Sequence[int] = DEFAULT_ORDERS) -> tuple[float, int]:
    """Convert composed RDP to (ε, δ)-DP. Returns (ε, optimal order)."""
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    a = np.asarray(orders, dtype=float)
    rdp = np.asarray(rdp, dtype=float)
    if np.all(rdp == 0.0):
        return 0.0, int(a[-1])   # nothing data-dependent was released
    with np.errstate(invalid="ignore"):
        eps = rdp + np.log((a - 1) / a) - (math.log(delta) + np.log(a)) / (a - 1)
    if np.all(np.isinf(eps) | np.isnan(eps)):
        return float("inf"), int(a[0])
    i = int(np.nanargmin(eps))
    return max(0.0, float(eps[i])), int(a[i])


def compute_epsilon(q: float, noise_multiplier: float, steps: int, delta: float,
                    orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    """ε after ``steps`` rounds of the sampled Gaussian mechanism."""
    return rdp_to_epsilon(rdp_sampled_gaussian(q, noise_multiplier, steps, orders), delta,
                          orders)[0]


def calibrate_noise_multiplier(target_epsilon: float, q: float, steps: int, delta: float,
                               tol: float = 1e-3) -> float:
    """Smallest noise multiplier σ achieving ε ≤ target after ``steps`` rounds."""
    if target_epsilon <= 0:
        raise ValueError("target_epsilon must be positive")
    lo, hi = 0.0, 1.0
    while compute_epsilon(q, hi, steps, delta) > target_epsilon:
        lo, hi = hi, hi * 2
        if hi > 1e4:
            raise ValueError("target epsilon is unreachable")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if compute_epsilon(q, mid, steps, delta) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def rdp_gaussian(noise_multiplier: float, sensitivity_sq: float = 1.0,
                 orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    """RDP of one Gaussian mechanism: α·Δ²/(2σ²), with Δ² in units of the clip norm squared.

    Covers every release that is a single Gaussian mechanism over a fixed,
    public schedule (no sampling): per-round noise on a rota, and the whole
    tree of DP-FTRL, whose sensitivity comes from
    :func:`fedpriv.privacy.tree.tree_sensitivity_sq`.
    """
    if sensitivity_sq == 0.0:
        return np.zeros(len(orders))
    if noise_multiplier <= 0.0:
        return np.full(len(orders), np.inf)
    a = np.asarray(orders, dtype=float)
    return a * sensitivity_sq / (2.0 * noise_multiplier ** 2)


def gaussian_epsilon(noise_multiplier: float, sensitivity_sq: float, delta: float,
                     orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    """ε of a Gaussian mechanism with noise multiplier σ and squared sensitivity Δ²."""
    return rdp_to_epsilon(rdp_gaussian(noise_multiplier, sensitivity_sq, orders), delta,
                          orders)[0]


def calibrate_gaussian(target_epsilon: float, sensitivity_sq: float, delta: float) -> float:
    """Smallest σ with ε ≤ target for a Gaussian mechanism of squared sensitivity Δ².

    ε depends on σ only through σ/Δ, so this scales the unit-sensitivity
    answer (q = 1, one step of the sampled Gaussian) by Δ.
    """
    return math.sqrt(sensitivity_sq) * calibrate_noise_multiplier(target_epsilon, 1.0, 1, delta)


@dataclass
class RDPAccountant:
    """Stateful accountant that composes heterogeneous SGM steps."""

    orders: Sequence[int] = DEFAULT_ORDERS
    _rdp: np.ndarray = field(init=False, repr=False)
    steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._rdp = np.zeros(len(self.orders))

    def step(self, q: float, noise_multiplier: float, n: int = 1) -> None:
        self._rdp = self._rdp + rdp_sampled_gaussian(q, noise_multiplier, n, self.orders)
        self.steps += n

    def epsilon(self, delta: float) -> float:
        if self.steps == 0:
            return 0.0
        return rdp_to_epsilon(self._rdp, delta, self.orders)[0]

    def epsilon_and_order(self, delta: float) -> tuple[float, int]:
        return rdp_to_epsilon(self._rdp, delta, self.orders)
