import numpy as np
import pytest

from fedpriv.data.dataset import dataset_from_frame
from fedpriv.data.synthetic import SyntheticConfig, generate
from fedpriv.fl import FLConfig, run_federated
from fedpriv.fl.server_opt import ServerOptimizer
from fedpriv.fl.trainer import _qffl
from fedpriv.models import build_model
from fedpriv.privacy.dp import DPConfig

# --------------------------------------------------------------------------- server optimizers

def test_sgd_server_is_plain_fedavg_step():
    opt = ServerOptimizer("sgd", lr=0.5)
    np.testing.assert_allclose(opt.step(np.ones(3), np.array([1.0, -2.0, 0.0])),
                               [1.5, 0.0, 1.0])


def test_avgm_accumulates_momentum():
    opt = ServerOptimizer("avgm", lr=1.0, beta1=0.5)
    theta = opt.step(np.zeros(1), np.ones(1))           # m = 1
    theta = opt.step(theta, np.ones(1))                 # m = 1.5
    assert theta[0] == pytest.approx(2.5)


@pytest.mark.parametrize("name", ["adam", "yogi", "adagrad"])
def test_adaptive_steps_move_along_update_with_bounded_size(name):
    opt = ServerOptimizer(name, lr=0.1)
    delta = np.array([1e-4, 1.0, -50.0])
    step = opt.step(np.zeros(3), delta)
    assert np.all(np.sign(step) == np.sign(delta))
    assert np.all(np.abs(step) <= 0.1 + 1e-9)           # per-coordinate step ≤ lr


def test_unknown_server_optimizer():
    with pytest.raises(ValueError):
        ServerOptimizer("rmsprop")


@pytest.mark.parametrize("opt,lr", [("adam", 0.05), ("yogi", 0.05), ("avgm", 0.1)])
def test_adaptive_federated_training_learns(small_ds, opt, lr):
    cfg = FLConfig(rounds=10, client_frac=1.0, seed=0, server_opt=opt, server_lr=lr)
    cfg.local.steps = 20
    assert run_federated(small_ds, cfg).final["auroc"] > 0.7


def test_server_optimizer_composes_with_dp(small_ds):
    cfg = FLConfig(rounds=3, seed=0, server_opt="adam", server_lr=0.05,
                   dp=DPConfig(enabled=True, noise_multiplier=1.0))
    cfg.local.steps = 5
    res = run_federated(small_ds, cfg)
    assert res.privacy["epsilon"] > 0


# --------------------------------------------------------------------------- SCAFFOLD

@pytest.fixture(scope="module")
def skewed():
    df = generate(SyntheticConfig(n_clients=8, students_per_client=150, concept_shift=2.0,
                                  seed=5))
    return dataset_from_frame(df, seed=0)


def _excess_loss(ds, **kw):
    model = build_model("logreg", ds.n_features)
    x, y = ds.pooled("train")
    opt = np.zeros(model.n_params)
    for _ in range(3000):
        opt -= 0.5 * model.grad(opt, x, y, 1e-3)
    cfg = FLConfig(rounds=25, client_frac=1.0, seed=0, eval_every=25, **kw)
    cfg.local.steps, cfg.local.lr = 100, 0.1
    res = run_federated(ds, cfg, model=model)
    return model.loss(res.theta, x, y, 1e-3) - model.loss(opt, x, y, 1e-3)


def test_scaffold_removes_client_drift(skewed):
    fedavg, scaffold = _excess_loss(skewed), _excess_loss(skewed, algorithm="scaffold")
    assert scaffold < 0.2 * fedavg


def test_scaffold_rejects_dp(small_ds):
    with pytest.raises(ValueError, match="SCAFFOLD"):
        run_federated(small_ds, FLConfig(rounds=1, algorithm="scaffold",
                                         dp=DPConfig(enabled=True, noise_multiplier=1.0)))


# --------------------------------------------------------------------------- q-FFL and Ditto

def test_qffl_with_q0_is_unweighted_average(rng):
    mat = rng.normal(size=(5, 4))
    np.testing.assert_allclose(_qffl(mat, rng.uniform(0.1, 1, 5), q=0.0, lipschitz=10.0),
                               mat.mean(axis=0))


def test_qffl_upweights_high_loss_schools():
    mat = np.array([[1.0], [-1.0]])
    step = _qffl(mat, np.array([0.1, 1.0]), q=2.0, lipschitz=10.0)
    assert step[0] < 0                                   # follows the high-loss school


def test_qffl_training_runs(small_ds):
    cfg = FLConfig(rounds=5, client_frac=1.0, aggregator="qffl", aggregator_kwargs={"q": 1.0})
    cfg.local.steps = 20
    assert run_federated(small_ds, cfg).final["auroc"] > 0.65


def test_ditto_reports_personal_models(small_ds):
    cfg = FLConfig(rounds=4, client_frac=1.0, personalization="ditto", ditto_lambda=0.1)
    cfg.local.steps = 20
    res = run_federated(small_ds, cfg)
    assert res.personalized["n_personal_models"] == len(small_ds.client_ids)
    assert 0 <= res.personalized["worst_f1"] <= 1
    assert "personalized" in res.to_dict()


def test_ditto_with_strong_anchor_matches_global(small_ds):
    cfg = FLConfig(rounds=3, client_frac=1.0, personalization="ditto", ditto_lambda=1e4)
    cfg.local.steps, cfg.local.lr = 10, 1e-4      # lr·λ < 2 keeps the anchor stable
    res = run_federated(small_ds, cfg)
    assert res.personalized["auroc"] == pytest.approx(res.final["auroc"], abs=0.01)
