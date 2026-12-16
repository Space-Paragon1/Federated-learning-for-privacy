"""DP-FTRL: tree aggregation, its sensitivity and accounting, and training on a rota."""
import math

import numpy as np
import pytest

from fedpriv.config import from_dict
from fedpriv.fl import FLConfig, run_federated
from fedpriv.fl.sampling import make_rota
from fedpriv.privacy.accountant import (
    calibrate_gaussian,
    compute_epsilon,
    gaussian_epsilon,
    rdp_gaussian,
)
from fedpriv.privacy.dp import DPConfig, DPRelease
from fedpriv.privacy.tree import (
    TreeAggregator,
    choose_restart,
    noise_profile,
    prefix_variances,
    released_blocks,
    tree_sensitivity_sq,
)

# ---------------------------------------------------------------------------- the tree

@pytest.mark.parametrize("restart", [None, 1, 3, 4])
@pytest.mark.parametrize("estimator", ["efficient", "plain"])
def test_noiseless_tree_returns_exact_running_sums(restart, estimator):
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(23, 5))
    agg = TreeAggregator(5, 0.0, rng, restart_every=restart, estimator=estimator)
    out = np.array([agg.add(x) for x in xs])
    np.testing.assert_allclose(out, np.cumsum(xs, axis=0), atol=1e-12)


@pytest.mark.parametrize("restart", [None, 4, 6])
@pytest.mark.parametrize("estimator", ["efficient", "plain"])
def test_tree_noise_matches_its_formula(restart, estimator):
    d, rounds = 40_000, 13
    agg = TreeAggregator(d, 1.0, np.random.default_rng(1), restart_every=restart,
                         estimator=estimator)
    measured = np.array([agg.add(np.zeros(d)).var() for _ in range(rounds)])
    np.testing.assert_allclose(measured, prefix_variances(rounds, restart, estimator), rtol=0.04)


def test_tree_noise_is_unbiased():
    d = 50_000
    agg = TreeAggregator(d, 1.0, np.random.default_rng(2), restart_every=5)
    for _ in range(11):
        out = agg.add(np.ones(d))
    assert abs(out.mean() - 11.0) < 0.05


def test_efficient_estimator_is_never_worse_and_logarithmic():
    eff, plain = prefix_variances(64, None, "efficient"), prefix_variances(64, None, "plain")
    assert np.all(eff <= plain + 1e-12)
    # plain: one unit per set bit of t; the efficient root of 64 leaves beats one unit
    assert [plain[t - 1] for t in (1, 3, 7, 64)] == [1, 2, 3, 1]
    assert eff[63] < 0.55
    # running-sum noise grows like log t, not like t
    assert plain.max() <= math.log2(64) + 1


def test_noise_profile_is_exact():
    running, step = noise_profile(30, 4)
    np.testing.assert_allclose(running ** 2, prefix_variances(30, 4))
    running, step = noise_profile(9, 1)          # per-round noise
    np.testing.assert_allclose(running, np.sqrt(np.arange(1, 10)))
    np.testing.assert_allclose(step, 1.0)


def test_released_blocks_are_the_complete_dyadic_blocks():
    assert len(released_blocks(8)) == 8 + 4 + 2 + 1
    assert len(released_blocks(8, 4)) == 2 * (4 + 2 + 1)
    assert released_blocks(3) == [(0, 1), (1, 2), (2, 3), (0, 2)]


# ------------------------------------------------------------------------- sensitivity

def test_sensitivity_counts_every_block_a_participation_touches():
    once = np.zeros((8, 1))
    once[5] = 1
    assert tree_sensitivity_sq(once) == 4                 # leaf + 3 ancestors
    every = np.ones((4, 1))
    assert tree_sensitivity_sq(every) == 4 * 1 + 2 * 4 + 1 * 16
    assert tree_sensitivity_sq(every, restart_every=1) == 4   # = participations


@pytest.mark.parametrize("frac,restart", [(0.5, None), (0.5, 4), (0.2, 3), (0.34, 5)])
def test_sensitivity_matches_what_the_tree_releases(frac, restart):
    """Zero out one school (all its updates the same unit vector, the worst
    case) and measure how far everything the tree released moves."""
    ids = list(range(10))
    rounds = 17
    part = make_rota(ids, frac, seed=3).participation(rounds)
    u = np.array([0.6, 0.8])

    def released(drop: int | None) -> np.ndarray:
        agg = TreeAggregator(2, 0.0, np.random.default_rng(0), restart_every=restart,
                             record=True)
        for t in range(rounds):
            members = [c for c in ids if part[t, c] and c != drop]
            agg.add(len(members) * u)
        return np.concatenate(agg.released)

    full = released(None)
    worst = max(float(np.sum((full - released(c)) ** 2)) for c in ids)
    assert worst == pytest.approx(tree_sensitivity_sq(part, restart))


def test_rota_gives_every_school_one_turn_per_period():
    rota = make_rota(list(range(22)), 0.5, seed=0)
    assert rota.period == 2 and rota.mean_cohort == 11
    part = rota.participation(30)
    assert np.all(part.sum(axis=0) == 15)
    assert np.all(part[:2].sum(axis=0) == 1)


def test_choose_restart_never_does_worse_than_per_round_noise():
    part = make_rota(list(range(20)), 0.1, seed=0).participation(30)
    r = choose_restart(part)
    cost = lambda k: tree_sensitivity_sq(part, k) * prefix_variances(30, k).mean()  # noqa: E731
    assert cost(r) <= cost(1)
    assert r > 1                                   # sparse turns: the tree helps
    full = make_rota(list(range(20)), 1.0, seed=0).participation(30)
    assert choose_restart(full) == 1               # every school every round: it does not


# ---------------------------------------------------------------------------- accounting

def test_gaussian_accounting_is_the_unit_gaussian_rescaled():
    for sigma, s2 in [(2.0, 1.0), (5.0, 9.0), (12.0, 58.0)]:
        assert gaussian_epsilon(sigma, s2, 1e-5) == pytest.approx(
            compute_epsilon(1.0, sigma / math.sqrt(s2), 1, 1e-5), rel=1e-9)


def test_calibrate_gaussian_hits_the_target():
    for target, s2 in [(4.0, 15.0), (1.0, 58.0), (0.5, 4.0)]:
        sigma = calibrate_gaussian(target, s2, 1e-5)
        eps = gaussian_epsilon(sigma, s2, 1e-5)
        assert target - 0.01 < eps <= target


def test_gaussian_rdp_matches_google_dp_accounting():
    dpa = pytest.importorskip("dp_accounting")
    from dp_accounting import rdp

    orders = [2, 4, 8, 16, 32, 64]
    for sigma, s2 in [(3.0, 15.0), (8.8, 58.0)]:
        acc = rdp.RdpAccountant(orders)
        acc.compose(dpa.GaussianDpEvent(sigma / math.sqrt(s2)))
        np.testing.assert_allclose(rdp_gaussian(sigma, s2, orders), acc._rdp, rtol=1e-9)


def test_unknown_mechanism_is_rejected():
    with pytest.raises(ValueError, match="mechanism"):
        DPConfig(mechanism="shuffle")
    with pytest.raises(ValueError, match="mechanism"):
        from_dict(FLConfig, {"dp": {"enabled": True, "mechanism": "nope"}})


def test_rota_mechanisms_need_the_schedule():
    with pytest.raises(ValueError, match="participation"):
        DPRelease(DPConfig(enabled=True, mechanism="tree"), 3, 1.0, np.random.default_rng(0))


# ------------------------------------------------------------------------------ training

def _cfg(**dp):
    cfg = FLConfig(rounds=8, client_frac=0.5, seed=1, eval_every=8)
    cfg.local.steps = 20
    cfg.dp = DPConfig(enabled=True, clip_norm=1.0, **dp)
    return cfg


@pytest.mark.parametrize("mechanism", ["cyclic", "tree"])
def test_rota_mechanisms_report_the_target_epsilon(small_ds, mechanism):
    res = run_federated(small_ds, _cfg(mechanism=mechanism, target_epsilon=2.0))
    pr = res.privacy
    assert pr["mechanism"] == mechanism and pr["sampling_rate"] is None
    assert 1.99 < pr["epsilon"] <= 2.0
    assert res.config["sampling"] == "rota"
    eps = [r["epsilon"] for r in res.per_round]
    assert eps == sorted(eps)
    if mechanism == "tree":
        assert pr["tree_restart"] >= 1
        assert pr["tree_blocks_released"] == len(released_blocks(8, pr["tree_restart"]))


def test_tree_and_per_round_release_agree_without_noise(small_ds):
    """With σ → 0 the tree's increments telescope to the same model as plain
    per-round release on the same rota."""
    a = run_federated(small_ds, _cfg(mechanism="cyclic", noise_multiplier=1e-12))
    b = run_federated(small_ds, _cfg(mechanism="tree", noise_multiplier=1e-12))
    np.testing.assert_allclose(a.theta, b.theta, atol=1e-8)


def test_tree_runs_behind_secure_aggregation_unchanged(small_ds):
    cfg = _cfg(mechanism="tree", target_epsilon=4.0)
    plain = run_federated(small_ds, cfg)
    cfg.secure_agg = True
    secure = run_federated(small_ds, cfg)
    np.testing.assert_allclose(secure.theta, plain.theta, atol=1e-6)
    assert secure.privacy["epsilon"] == plain.privacy["epsilon"]


def test_canary_audit_refuses_rota_mechanisms(small_ds):
    cfg = _cfg(mechanism="tree", target_epsilon=4.0)
    with pytest.raises(ValueError, match="Poisson"):
        run_federated(small_ds, cfg, canaries=np.zeros((2, small_ds.n_features + 1)))
