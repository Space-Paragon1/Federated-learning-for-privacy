from __future__ import annotations

import numpy as np
import pytest

from fedpriv.fl.client import LocalTrainConfig, local_update
from fedpriv.fl.sampling import sample_clients, schedule_round
from fedpriv.fl.trainer import FLConfig, run_federated
from fedpriv.models import LogisticRegression
from fedpriv.privacy.accountant import compute_epsilon
from fedpriv.privacy.compression import CompressionConfig
from fedpriv.privacy.dp import DPConfig


def test_fedavg_learns(small_ds):
    res = run_federated(small_ds, FLConfig(rounds=5, seed=0))
    assert res.final["auroc"] > 0.7
    assert len(res.per_round) == 5
    assert res.privacy == {"enabled": False}
    assert 0.0 < res.threshold < 1.0


def test_runs_are_deterministic(small_ds):
    a = run_federated(small_ds, FLConfig(rounds=3, seed=7))
    b = run_federated(small_ds, FLConfig(rounds=3, seed=7))
    np.testing.assert_array_equal(a.theta, b.theta)


def test_dp_reports_accountant_epsilon(small_ds):
    cfg = FLConfig(rounds=4, client_frac=0.5, seed=0,
                   dp=DPConfig(enabled=True, noise_multiplier=1.3, clip_norm=0.5))
    res = run_federated(small_ds, cfg)
    assert res.config["sampling"] == "poisson"
    assert res.privacy["epsilon"] == pytest.approx(compute_epsilon(0.5, 1.3, 4, 1e-5))
    assert res.privacy["unit"].startswith("school")


def test_dp_target_epsilon_is_met(small_ds):
    cfg = FLConfig(rounds=6, seed=0, dp=DPConfig(enabled=True, target_epsilon=3.0))
    res = run_federated(small_ds, cfg)
    assert res.privacy["epsilon"] <= 3.0
    assert res.privacy["epsilon"] > 2.9


def test_dp_requires_sum_aggregation(small_ds):
    cfg = FLConfig(rounds=2, aggregator="krum", dp=DPConfig(enabled=True))
    with pytest.raises(ValueError, match="sum aggregation"):
        run_federated(small_ds, cfg)


def test_compression_reduces_upload(small_ds):
    dense = run_federated(small_ds, FLConfig(rounds=3, seed=0))
    comp = run_federated(small_ds, FLConfig(rounds=3, seed=0,
                                            compression=CompressionConfig(enabled=True, bits=2)))
    assert comp.system["total_upload_bytes"] < dense.system["total_upload_bytes"] / 5


def test_fedprox_limits_drift(small_xy, rng):
    x, y = small_xy
    model = LogisticRegression(x.shape[1])
    theta0 = np.zeros(model.n_params)
    plain = local_update(model, theta0, x, y, LocalTrainConfig(steps=300, lr=0.2), rng)
    prox = local_update(model, theta0, x, y,
                        LocalTrainConfig(steps=300, lr=0.2, fedprox_mu=0.5), rng)
    assert np.linalg.norm(prox) < np.linalg.norm(plain)


def test_sampling_modes(rng):
    ids = list(range(100))
    assert len(sample_clients(rng, ids, 0.3, "fixed")) == 30
    sizes = [len(sample_clients(rng, ids, 0.3, "poisson")) for _ in range(300)]
    assert 27 < np.mean(sizes) < 33 and np.std(sizes) > 1
    sched = schedule_round(rng, ids, 0.5, dropout=1.0)
    assert sched.survivors == []
    with pytest.raises(ValueError):
        sample_clients(rng, ids, 0.5, "bogus")


def test_mlp_trains_federatedly(small_ds):
    res = run_federated(small_ds, FLConfig(rounds=5, model="mlp", seed=0,
                                           local=LocalTrainConfig(steps=50, lr=0.1)))
    assert res.final["auroc"] > 0.65
