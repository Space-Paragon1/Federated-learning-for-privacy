from __future__ import annotations

import numpy as np
import pytest

from fedpriv.models import LogisticRegression, build_model


def _numeric_grad(f, theta, eps=1e-6):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta)
        e[i] = eps
        g[i] = (f(theta + e) - f(theta - e)) / (2 * eps)
    return g


@pytest.mark.parametrize("name", ["logreg", "mlp"])
def test_gradient_matches_finite_differences(name, small_xy, rng):
    x, y = small_xy
    model = build_model(name, x.shape[1])
    theta = model.init_params(rng) + 0.1 * rng.normal(size=model.n_params)
    analytic = model.grad(theta, x, y, l2=0.01)
    numeric = _numeric_grad(lambda t: model.loss(t, x, y, l2=0.01), theta)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", ["logreg", "mlp"])
def test_per_example_grads_average_to_batch_grad(name, small_xy, rng):
    x, y = small_xy
    model = build_model(name, x.shape[1])
    theta = model.init_params(rng)
    per_ex = model.per_example_grads(theta, x, y)
    assert per_ex.shape == (len(y), model.n_params)
    np.testing.assert_allclose(per_ex.mean(axis=0), model.grad(theta, x, y, l2=0.0), atol=1e-10)


def test_gradient_descent_reduces_loss(small_xy, rng):
    x, y = small_xy
    model = LogisticRegression(x.shape[1])
    theta = model.init_params(rng)
    before = model.loss(theta, x, y)
    for _ in range(100):
        theta -= 0.5 * model.grad(theta, x, y)
    assert model.loss(theta, x, y) < before * 0.5


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("transformer", 8)
