import numpy as np

from fedpriv.experiments.lira import candidate_pool, restrict, roc_points, run_lira
from fedpriv.fl import FLConfig


def test_restrict_drops_only_excluded_candidates(small_ds, rng):
    owners, rows, x, y = candidate_pool(small_ds, 10, rng)
    mask = rng.random(len(y)) < 0.5
    sub = restrict(small_ds, owners, rows, mask)
    for cid, c in small_ds.clients.items():
        dropped = ((owners == cid) & ~mask).sum()
        assert sub.clients[cid].n_train == c.n_train - dropped
        np.testing.assert_array_equal(sub.clients[cid].y_test, c.y_test)


def test_roc_points_on_log_grid():
    scores = np.r_[np.ones(50), np.zeros(50)]
    members = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    fpr, tpr = roc_points(scores, members)
    assert fpr[0] == 0.0 and fpr[-1] == 1.0
    assert tpr[0] == 1.0                       # perfect attack: TPR 1 at FPR 0


def test_run_lira_end_to_end(small_ds):
    cfg = FLConfig(rounds=2, client_frac=1.0, seed=0)
    cfg.local.steps = 5
    out = run_lira(small_ds, cfg, per_school=10, n_shadow=2, seed=0)
    assert 0.0 <= out["auc"] <= 1.0
    assert out["n_candidates"] == 60 and out["n_members"] + out["n_nonmembers"] == 60
    assert len(out["roc_fpr"]) == len(out["roc_tpr"])
