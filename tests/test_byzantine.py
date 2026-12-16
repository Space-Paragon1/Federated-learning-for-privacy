import numpy as np
import pytest

from fedpriv.attacks.byzantine import ATTACKS, ByzantineAttacker, make_attacker
from fedpriv.fl import FLConfig, run_federated
from fedpriv.fl.aggregators import aggregate


def _round(rng, n=10, d=6):
    honest_dir = np.ones(d)
    return honest_dir + 0.1 * rng.normal(size=(n, d)), [f"c{i}" for i in range(n)]


def test_unknown_attack_rejected():
    with pytest.raises(ValueError):
        ByzantineAttacker("nope", frozenset())


@pytest.mark.parametrize("attack", [a for a in ATTACKS if a not in ("none", "label_flip")])
def test_only_malicious_rows_change(attack, rng):
    deltas, ids = _round(rng)
    att = ByzantineAttacker(attack, frozenset({"c1", "c4"}))
    out = att.corrupt_round(ids, deltas, rng)
    changed = ~np.all(np.isclose(out, deltas), axis=1)
    assert set(np.array(ids)[changed]) <= {"c1", "c4"}
    assert changed[[1, 4]].all()


def test_scaling_attack_flips_plain_average(rng):
    deltas, ids = _round(rng)
    att = ByzantineAttacker("scaling", frozenset({"c0"}))
    out = att.corrupt_round(ids, deltas, rng)
    assert aggregate("fedavg", out) @ np.ones(6) < 0          # mean now points the wrong way
    assert aggregate("coord_median", out) @ np.ones(6) > 0    # median shrugs it off


def test_alie_stays_close_to_honest_mean(rng):
    deltas, ids = _round(rng)
    att = ByzantineAttacker("alie", frozenset({"c0", "c1"}))
    out = att.corrupt_round(ids, deltas, rng)
    mu, sd = deltas[2:].mean(0), deltas[2:].std(0)
    assert np.all(np.abs(out[0] - mu) <= 3 * sd + 1e-12)     # within the honest spread
    assert ByzantineAttacker.alie_z(10, 2) > 0


def test_label_flip_poisons_only_malicious_data():
    att = ByzantineAttacker("label_flip", frozenset({"bad"}))
    x, y = np.zeros((3, 2)), np.array([0.0, 1.0, 1.0])
    assert np.array_equal(att.poison_data("bad", x, y)[1], 1 - y)
    assert np.array_equal(att.poison_data("good", x, y)[1], y)


def test_make_attacker_picks_fraction(rng):
    att = make_attacker("sign_flip", [f"s{i}" for i in range(20)], 0.2, rng)
    assert len(att.malicious) == 4


def test_scaling_attack_breaks_fedavg_but_not_median(small_ds):
    def run(agg):
        cfg = FLConfig(rounds=5, client_frac=1.0, aggregator=agg, seed=0)
        cfg.local.steps = 50
        att = make_attacker("scaling", small_ds.client_ids, 0.34, np.random.default_rng(1))
        return run_federated(small_ds, cfg, attacker=att)

    broken, robust = run("fedavg"), run("coord_median")
    assert robust.final["auroc"] > broken.final["auroc"] + 0.1
    assert broken.config["attack"]["n_malicious"] == 2
