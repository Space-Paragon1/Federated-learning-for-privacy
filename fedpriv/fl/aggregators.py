"""Server-side aggregation of client updates.

Every aggregator maps an (n_clients, n_params) matrix of updates to a single
update vector. The robust rules are translation-equivariant, so aggregating
updates is equivalent to aggregating the resulting parameter vectors.

* ``fedavg``        – sample-weighted mean (McMahan et al., 2017)
* ``coord_median``  – coordinate-wise median (Yin et al., 2018)
* ``trimmed_mean``  – coordinate-wise β-trimmed mean (Yin et al., 2018)
* ``krum``          – the single update closest to its n−f−2 neighbours (Blanchard et al., 2017)
* ``multi_krum``    – average of the m best-scoring updates under Krum
* ``norm_bounded``  – weighted mean after clipping each update to a norm bound
                      (Sun et al., 2019, "Can you really backdoor FL?")
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def fedavg(deltas: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if len(deltas) == 0:
        raise ValueError("no updates to aggregate")
    w = np.ones(len(deltas)) if weights is None else np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("aggregation weights must sum to a positive value")
    return (w[:, None] * deltas).sum(axis=0) / w.sum()


def coord_median(deltas: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    return np.median(deltas, axis=0)


def trimmed_mean(deltas: np.ndarray, weights: np.ndarray | None = None,
                 trim_frac: float = 0.1) -> np.ndarray:
    n = len(deltas)
    k = int(np.floor(n * trim_frac))
    if n - 2 * k <= 0:
        return np.median(deltas, axis=0)
    return np.sort(deltas, axis=0)[k:n - k].mean(axis=0)


def _krum_scores(deltas: np.ndarray, n_byzantine: int) -> np.ndarray:
    n = len(deltas)
    k = max(1, min(n - n_byzantine - 2, n - 1))
    sq = (deltas ** 2).sum(axis=1)
    dists = sq[:, None] + sq[None, :] - 2.0 * deltas @ deltas.T
    np.fill_diagonal(dists, np.inf)
    return np.sort(dists, axis=1)[:, :k].sum(axis=1)


def krum(deltas: np.ndarray, weights: np.ndarray | None = None, n_byzantine: int = 1) -> np.ndarray:
    if len(deltas) <= 2:
        return np.median(deltas, axis=0)
    return deltas[int(np.argmin(_krum_scores(deltas, n_byzantine)))].copy()


def multi_krum(deltas: np.ndarray, weights: np.ndarray | None = None, n_byzantine: int = 1,
               m: int | None = None) -> np.ndarray:
    n = len(deltas)
    if n <= 2:
        return np.median(deltas, axis=0)
    m = m if m is not None else max(1, n - n_byzantine)
    chosen = np.argsort(_krum_scores(deltas, n_byzantine))[:m]
    return deltas[chosen].mean(axis=0)


def norm_bounded(deltas: np.ndarray, weights: np.ndarray | None = None,
                 max_norm: float | None = None) -> np.ndarray:
    norms = np.linalg.norm(deltas, axis=1)
    bound = float(np.median(norms)) if max_norm is None else max_norm
    scale = np.minimum(1.0, bound / np.maximum(norms, 1e-12))
    return fedavg(deltas * scale[:, None], weights)


AGGREGATORS: dict[str, Callable[..., np.ndarray]] = {
    "fedavg": fedavg,
    "coord_median": coord_median,
    "trimmed_mean": trimmed_mean,
    "krum": krum,
    "multi_krum": multi_krum,
    "norm_bounded": norm_bounded,
}


def aggregate(method: str, deltas: np.ndarray, weights: np.ndarray | None = None,
              **kwargs) -> np.ndarray:
    if method not in AGGREGATORS:
        raise ValueError(f"Unknown aggregation method '{method}'. "
                         f"Choose from: {', '.join(AGGREGATORS)}.")
    return AGGREGATORS[method](np.asarray(deltas, dtype=float), weights, **kwargs)
