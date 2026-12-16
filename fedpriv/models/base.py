"""Model interface.

A model is stateless: all learnable state lives in a flat float64 vector
``theta`` of length ``n_params``. That keeps every server-side operation
(averaging, clipping, noising, masking, quantising) a plain vector operation.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Model(Protocol):
    n_features: int
    n_params: int

    def init_params(self, rng: np.random.Generator) -> np.ndarray: ...

    def predict_proba(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray: ...

    def loss(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        """Mean binary cross-entropy plus (l2 / 2) * ||weights||^2."""
        ...

    def grad(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
        """Gradient of :meth:`loss`."""
        ...

    def l2_grad(self, theta: np.ndarray, l2: float) -> np.ndarray:
        """Gradient of the regulariser alone (weights only, never biases)."""
        ...

    def per_example_grads(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Per-example gradients of the *unregularised* loss, shape (n, n_params).

        Needed for record-level DP-SGD, which clips each example separately."""
        ...


def binary_cross_entropy(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
