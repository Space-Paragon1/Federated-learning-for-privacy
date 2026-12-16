import numpy as np
import pytest

from fedpriv.fl import FLConfig, run_federated
from fedpriv.fl.client import DPSGDConfig, LocalTrainConfig, local_update
from fedpriv.models import build_model
from fedpriv.privacy.accountant import compute_epsilon
from fedpriv.privacy.dpsgd import student_level_epsilon


@pytest.mark.parametrize("name", ["logreg", "mlp"])
def test_l2_grad_matches_full_gradient(name, small_xy, rng):
    x, y = small_xy
    model = build_model(name, x.shape[1])
    theta = model.init_params(rng) + rng.normal(size=model.n_params)
    diff = model.grad(theta, x, y, l2=0.3) - model.grad(theta, x, y, l2=0.0)
    np.testing.assert_allclose(diff, model.l2_grad(theta, 0.3), atol=1e-12)


def test_dp_sgd_without_noise_or_clipping_tracks_sgd(small_xy, rng):
    """σ = 0, huge C and q = 1 make DP-SGD ordinary full-batch gradient descent."""
    x, y = small_xy
    model = build_model("logreg", x.shape[1])
    theta0 = model.init_params(rng)
    plain = LocalTrainConfig(steps=30, lr=0.1)
    dp = LocalTrainConfig(steps=30, lr=0.1, dp_sgd=DPSGDConfig(
        enabled=True, noise_multiplier=0.0, clip_norm=1e9, sample_rate=1.0))
    a = local_update(model, theta0, x, y, plain, np.random.default_rng(0))
    b = local_update(model, theta0, x, y, dp, np.random.default_rng(0))
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_dp_sgd_clipping_bounds_each_students_influence(rng):
    """With one step, q = 1 and σ = 0, the update is lr · (Σ clipped grads) / n."""
    model = build_model("logreg", 3)
    x = rng.normal(size=(50, 3)) * 100.0
    y = (rng.random(50) < 0.5).astype(float)
    cfg = LocalTrainConfig(steps=1, lr=1.0, l2=0.0, dp_sgd=DPSGDConfig(
        enabled=True, noise_multiplier=0.0, clip_norm=0.5, sample_rate=1.0))
    delta = local_update(model, np.zeros(4), x, y, cfg, rng)
    assert np.linalg.norm(delta) <= 0.5 + 1e-9


def test_student_level_epsilon_uses_worst_school():
    cfg = FLConfig()
    cfg.local.steps = 10
    cfg.local.dp_sgd = DPSGDConfig(enabled=True, noise_multiplier=1.0, sample_rate=0.05)
    res = student_level_epsilon(cfg, {"a": 1, "b": 4, "c": 0})
    assert res["max_participations"] == 4
    assert res["epsilon_max"] == pytest.approx(compute_epsilon(0.05, 1.0, 40, 1e-5))
    assert res["epsilon_median"] == pytest.approx(compute_epsilon(0.05, 1.0, 10, 1e-5))


def test_trainer_reports_student_level_privacy(small_ds):
    cfg = FLConfig(rounds=3, client_frac=0.5)
    cfg.local.steps = 5
    cfg.local.dp_sgd = DPSGDConfig(enabled=True, noise_multiplier=1.0, sample_rate=0.2)
    res = run_federated(small_ds, cfg)
    sl = res.privacy["student_level"]
    assert 0 < sl["epsilon_max"] < np.inf
    assert 1 <= sl["max_participations"] <= 3
    assert np.isfinite(res.final["auroc"])
