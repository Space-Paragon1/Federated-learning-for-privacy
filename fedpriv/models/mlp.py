"""One-hidden-layer tanh MLP for binary classification, in pure NumPy.

Parameter layout in the flat vector: ``[W1 (h×d), b1 (h), w2 (h), b2]``.
Per-example gradients are computed in closed form (no autograd), which is
what record-level DP-SGD needs.
"""
from __future__ import annotations

import numpy as np

from fedpriv.models.base import binary_cross_entropy
from fedpriv.utils import sigmoid


class MLP:
    def __init__(self, n_features: int, hidden: int = 16) -> None:
        self.n_features = int(n_features)
        self.hidden = int(hidden)
        h, d = self.hidden, self.n_features
        self._shapes = [(h, d), (h,), (h,), ()]
        self._sizes = [h * d, h, h, 1]
        self.n_params = sum(self._sizes)

    def __repr__(self) -> str:
        return f"MLP(n_features={self.n_features}, hidden={self.hidden})"

    def unpack(self, theta: np.ndarray):
        out, i = [], 0
        for shape, size in zip(self._shapes, self._sizes):
            chunk = theta[i:i + size]
            out.append(chunk.reshape(shape) if shape else float(chunk[0]))
            i += size
        return out

    def init_params(self, rng: np.random.Generator) -> np.ndarray:
        h, d = self.hidden, self.n_features
        w1 = rng.normal(0.0, 1.0 / np.sqrt(d), size=(h, d))
        w2 = rng.normal(0.0, 1.0 / np.sqrt(h), size=h)
        return np.concatenate([w1.ravel(), np.zeros(h), w2, [0.0]])

    def _forward(self, theta: np.ndarray, x: np.ndarray):
        w1, b1, w2, b2 = self.unpack(theta)
        z = np.tanh(x @ w1.T + b1)
        return z, sigmoid(z @ w2 + b2), w1, w2

    def predict_proba(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._forward(theta, x)[1]

    def _weight_mask(self) -> np.ndarray:
        h, d = self.hidden, self.n_features
        return np.concatenate([np.ones(h * d), np.zeros(h), np.ones(h), [0.0]])

    def loss(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        p = self.predict_proba(theta, x)
        w = theta * self._weight_mask()
        return float(binary_cross_entropy(p, y).mean() + 0.5 * l2 * (w @ w))

    def _local_grads(self, theta, x, y):
        z, p, w1, w2 = self._forward(theta, x)
        r = p - y                                     # dL/dlogit, shape (n,)
        da = (r[:, None] * w2[None, :]) * (1.0 - z ** 2)   # (n, h)
        return z, r, da

    def grad(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
        z, r, da = self._local_grads(theta, x, y)
        n = len(y)
        g = np.concatenate([(da.T @ x / n).ravel(), da.mean(axis=0), z.T @ r / n, [r.mean()]])
        return g + l2 * theta * self._weight_mask()

    def l2_grad(self, theta: np.ndarray, l2: float) -> np.ndarray:
        return l2 * theta * self._weight_mask()

    def per_example_grads(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z, r, da = self._local_grads(theta, x, y)
        n = len(y)
        g_w1 = (da[:, :, None] * x[:, None, :]).reshape(n, -1)
        return np.hstack([g_w1, da, z * r[:, None], r[:, None]])
