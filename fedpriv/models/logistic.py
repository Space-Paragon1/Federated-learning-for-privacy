"""Binary logistic regression on a flat parameter vector ``theta = [w, b]``."""
from __future__ import annotations

import numpy as np

from fedpriv.models.base import binary_cross_entropy
from fedpriv.utils import sigmoid


class LogisticRegression:
    def __init__(self, n_features: int) -> None:
        self.n_features = int(n_features)
        self.n_params = self.n_features + 1

    def __repr__(self) -> str:
        return f"LogisticRegression(n_features={self.n_features})"

    def init_params(self, rng: np.random.Generator) -> np.ndarray:
        theta = np.zeros(self.n_params)
        theta[:-1] = rng.normal(0.0, 0.01, size=self.n_features)
        return theta

    def logits(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        return x @ theta[:-1] + theta[-1]

    def predict_proba(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(theta, x))

    def loss(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        p = self.predict_proba(theta, x)
        w = theta[:-1]
        return float(binary_cross_entropy(p, y).mean() + 0.5 * l2 * (w @ w))

    def grad(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
        residual = self.predict_proba(theta, x) - y
        g = np.empty(self.n_params)
        g[:-1] = x.T @ residual / len(y) + l2 * theta[:-1]
        g[-1] = residual.mean()
        return g

    def l2_grad(self, theta: np.ndarray, l2: float) -> np.ndarray:
        g = l2 * theta
        g[-1] = 0.0
        return g

    def per_example_grads(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        residual = self.predict_proba(theta, x) - y
        return np.hstack([x * residual[:, None], residual[:, None]])
