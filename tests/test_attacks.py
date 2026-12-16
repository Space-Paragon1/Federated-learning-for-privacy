from __future__ import annotations

import numpy as np
import pytest

from fedpriv.attacks.gradient_inversion import gradient_leakage, invert_update, simulate_update
from fedpriv.attacks.membership_inference import loss_threshold_attack, score_attack
from fedpriv.models import LogisticRegression


def test_single_sample_update_is_inverted_exactly(rng):
    model = LogisticRegression(5)
    theta = rng.normal(size=6)
    x = rng.normal(size=(1, 5))
    delta = simulate_update(model, theta, x, np.array([1.0]), local_steps=1, lr=0.1)
    np.testing.assert_allclose(invert_update(delta), x[0], rtol=1e-9)


def test_leakage_drops_with_batch_size_and_noise(rng):
    x = rng.normal(size=(500, 6))
    y = (rng.random(500) < 0.3).astype(float)
    theta = np.zeros(7)
    single = gradient_leakage(theta, x, y, rng, batch_size=1, n_trials=30)
    batch = gradient_leakage(theta, x, y, rng, batch_size=64, n_trials=30)
    noisy = gradient_leakage(theta, x, y, rng, batch_size=1, noise_std=1.0, n_trials=30)
    assert single.frac_recovered == 1.0 and single.risk == "HIGH"
    assert batch.frac_recovered < 0.2
    assert noisy.mean_best_cosine < 0.5


def test_score_attack_perfect_and_random(rng):
    perfect = score_attack(np.ones(100), np.zeros(100), "x")
    assert perfect.auc == 1.0 and perfect.tpr_at_fpr01 == 1.0 and perfect.advantage == 1.0
    random = score_attack(rng.random(2000), rng.random(2000), "x")
    assert abs(random.auc - 0.5) < 0.05
    assert random.tpr_at_fpr1 < 0.05


def test_loss_attack_detects_overfitting(rng):
    """A model that memorised its training set must be attackable."""
    model = LogisticRegression(30)
    x_in = rng.normal(size=(40, 30))
    y_in = (rng.random(40) < 0.5).astype(float)   # random labels: pure memorisation
    x_out = rng.normal(size=(40, 30))
    y_out = (rng.random(40) < 0.5).astype(float)
    theta = model.init_params(rng)
    for _ in range(3000):
        theta -= 0.5 * model.grad(theta, x_in, y_in)
    res = loss_threshold_attack(model, theta, x_in, y_in, x_out, y_out, rng)
    assert res.auc > 0.7 and res.advantage > 0.5


@pytest.mark.parametrize("n", [10, 50])
def test_attack_sample_counts(n, rng):
    model = LogisticRegression(3)
    x = rng.normal(size=(n, 3))
    y = np.ones(n)
    res = loss_threshold_attack(model, np.zeros(4), x, y, x, y, rng, n_samples=1000)
    assert res.n_members == res.n_nonmembers == n


def test_multi_step_update_of_one_record_still_inverts(rng):
    """Every logistic-regression step moves w along x and b by the same scalar,
    so Δw/Δb = x however many local steps run (without L2)."""
    x = rng.normal(size=(200, 6))
    y = (rng.random(200) < 0.4).astype(float)
    theta = rng.normal(0, 0.1, size=7)
    for steps in (1, 25):
        rep = gradient_leakage(theta, x, y, rng, batch_size=1, local_steps=steps, n_trials=20)
        assert rep.frac_recovered == 1.0
