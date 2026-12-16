"""Communication-efficient updates: QSGD quantisation and top-k sparsification.

QSGD (Alistarh et al., 2017) maps each coordinate of an update v to one of
``s + 1`` magnitude levels in [0, ||v||] with stochastic rounding, so that
E[Q(v)] = v. On the wire each coordinate costs log2(s+1) bits plus a sign bit,
plus one float32 for the norm.

With DP enabled the server clips *after* receiving the quantised update, so
quantisation never affects the privacy guarantee.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CompressionConfig:
    enabled: bool = False
    bits: int = 4   # bits per coordinate magnitude (levels = 2**bits)

    @property
    def num_levels(self) -> int:
        return 2 ** self.bits


def stochastic_quantize(vec: np.ndarray, num_levels: int, rng: np.random.Generator) -> np.ndarray:
    """Unbiased QSGD quantisation with ``num_levels`` magnitude levels."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12 or num_levels <= 1:
        return vec.copy()
    s = float(num_levels - 1)
    scaled = np.abs(vec) * s / norm
    lower = np.floor(scaled)
    levels = lower + (rng.random(vec.shape) < (scaled - lower))
    return norm * np.sign(vec) * levels / s


def top_k_sparsify(vec: np.ndarray, k_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Keep the k largest-magnitude coordinates. Returns (sparse_vec, indices)."""
    k = max(1, int(math.floor(len(vec) * k_frac)))
    idx = np.argsort(np.abs(vec))[-k:]
    out = np.zeros_like(vec)
    out[idx] = vec[idx]
    return out, idx


def dense_bytes(n_params: int) -> int:
    return 8 * n_params   # float64


def qsgd_bytes(n_params: int, bits: int) -> int:
    """Wire size of a QSGD-encoded vector: (bits + sign) per coordinate + float32 norm."""
    return math.ceil(n_params * (bits + 1) / 8) + 4


def quantisation_snr(original: np.ndarray, quantised: np.ndarray) -> float:
    """Signal-to-noise ratio of quantisation in dB."""
    signal = float(np.mean(original ** 2))
    noise = float(np.mean((original - quantised) ** 2))
    return float("inf") if noise < 1e-15 else 10.0 * math.log10(signal / noise)
