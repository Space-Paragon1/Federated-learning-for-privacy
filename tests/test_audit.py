import numpy as np
import pytest

from fedpriv.fl import FLConfig, run_federated
from fedpriv.privacy.audit import (
    audit_dp_fedavg,
    audit_scores,
    epsilon_lower_bound,
    gdp_epsilon,
    random_canaries,
)
from fedpriv.privacy.dp import DPConfig


def test_gdp_epsilon_monotone_and_known_value():
    # μ = 1 GDP gives ε ≈ 4.4 at δ = 1e-5 (Dong, Roth & Su 2022, Fig. 1 regime).
    assert gdp_epsilon(0.0, 1e-5) == 0.0
    vals = [gdp_epsilon(mu, 1e-5) for mu in (0.25, 0.5, 1.0, 2.0)]
    assert vals == sorted(vals)
    assert 4.0 < gdp_epsilon(1.0, 1e-5) < 4.8


def test_lower_bound_zero_when_guessing_at_chance():
    assert epsilon_lower_bound(50, 100, 0.05) == 0.0


def test_lower_bound_grows_with_accuracy():
    lbs = [epsilon_lower_bound(c, 100, 0.05) for c in (70, 85, 95, 100)]
    assert lbs == sorted(lbs) and lbs[0] > 0


def test_lower_bound_is_valid_for_randomized_response(rng):
    """ε-DP randomized response: the 95% bound must stay below the true ε
    in (almost) every trial."""
    eps = 1.0
    p_truth = np.exp(eps) / (1 + np.exp(eps))
    violations = 0
    for _ in range(200):
        correct = rng.binomial(200, p_truth)
        violations += epsilon_lower_bound(correct, 200, 0.05) > eps
    assert violations <= 20          # ≤ 5% expected, allow slack


def test_audit_scores_detect_strong_signal(rng):
    joined = rng.random(1000) < 0.5
    scores = rng.normal(size=1000) + 4.0 * joined
    res = audit_scores(scores, joined, delta=1e-5)
    assert res.gdp_mu == pytest.approx(4.0, rel=0.15)
    assert res.epsilon_lower_bound > 1.5
    assert res.epsilon_estimate > res.epsilon_lower_bound


def test_canaries_are_unit_vectors(rng):
    c = random_canaries(20, 50, rng)
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1.0)


def test_canaries_require_dp(small_ds, rng):
    with pytest.raises(ValueError, match="Canaries"):
        run_federated(small_ds, FLConfig(rounds=1), canaries=random_canaries(3, 9, rng))


def test_audit_never_exceeds_the_accountant(small_ds):
    cfg = FLConfig(rounds=8, client_frac=0.5, seed=1, model="mlp",
                   model_kwargs={"hidden": 32}, eval_every=8)
    cfg.local.steps = 5
    cfg.dp = DPConfig(enabled=True, target_epsilon=4.0, clip_norm=1.0)
    out = audit_dp_fedavg(small_ds, cfg, 300, np.random.default_rng(0))
    assert out["epsilon_lower_bound"] <= out["epsilon_theory"]
    assert out["n_canaries"] == 300 and 100 < out["n_joined"] < 200
