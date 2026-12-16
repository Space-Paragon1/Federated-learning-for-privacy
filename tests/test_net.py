"""The networked server and school clients, run in-process over real HTTP."""
import threading

import numpy as np
import pytest

from fedpriv.data.dataset import FederatedDataset, federated_standardize
from fedpriv.data.synthetic import SyntheticConfig, generate
from fedpriv.fl import FLConfig, run_federated
from fedpriv.metrics.classification import roc_auc
from fedpriv.net.client import SchoolClient
from fedpriv.net.launch import local_split
from fedpriv.net.protocol import auroc_from_histograms, decode, encode, score_histograms
from fedpriv.net.server import Coordinator, serve


@pytest.fixture(scope="module")
def schools():
    df = generate(SyntheticConfig(n_clients=5, students_per_client=300, seed=3))
    return {str(int(c)): local_split(g, seed=int(c)) for c, g in df.groupby("client_id")}


def _run(cfg, schools, round_timeout=10.0, straggle=None):
    logs = []
    coord = Coordinator(cfg, schools["0"].x_train.shape[1], list(schools),
                        round_timeout=round_timeout, log=logs.append)
    httpd, port = serve(coord, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{port}"
    clients = [SchoolClient(url, cid, s, seed=int(cid),
                            straggle_s=(straggle or {}).get(cid, 0.0))
               for cid, s in schools.items()]
    threads = [threading.Thread(target=c.run, daemon=True) for c in clients]
    for t in threads:
        t.start()
    result = coord.run()
    for t in threads:
        t.join(timeout=30)
    httpd.shutdown()
    return result, logs, coord


def test_encode_roundtrip_is_bit_exact():
    v = np.random.default_rng(0).normal(size=37) * 1e6
    assert np.array_equal(decode(encode(v)), v)


def test_histogram_auroc_matches_exact():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    p = 1 / (1 + np.exp(-(1.5 * y + rng.normal(size=4000))))
    pos, neg = score_histograms(y, p)
    assert auroc_from_histograms(np.array(pos), np.array(neg)) == pytest.approx(
        roc_auc(y, p), abs=1e-3)


def test_network_run_matches_the_simulator(schools):
    """Same data, full participation, full-batch local steps: the networked
    FedAvg must land on the simulator's parameters."""
    cfg = FLConfig(rounds=4, client_frac=1.0, seed=7)
    cfg.local.batch_size = None
    cfg.local.steps = 10
    result, logs, _ = _run(cfg, schools)

    ds = federated_standardize(FederatedDataset(
        clients={int(c): s for c, s in schools.items()}, feature_names=["f"] * schools["0"].x_train.shape[1], name="t"))
    sim = run_federated(ds, cfg)
    np.testing.assert_allclose(decode(result["theta"]), sim.theta, rtol=1e-9, atol=1e-12)
    assert result["auroc"] == pytest.approx(sim.final["auroc"], abs=2e-3)
    assert [r["arrived"] for r in logs if r["event"] == "round"] == [5, 5, 5, 5]


def test_straggler_is_dropped_and_run_finishes(schools):
    # Generous deadline so slow CI runners never drop an honest school; the
    # straggler sleeps past it in every round.
    cfg = FLConfig(rounds=2, client_frac=1.0, seed=0)
    result, logs, _ = _run(cfg, schools, round_timeout=1.5, straggle={"2": 2.0})
    rounds = [r for r in logs if r["event"] == "round"]
    assert all(r["arrived"] == 4 and r["stragglers"] == ["2"] for r in rounds)
    assert result["n_evaluated"] == 5 and result["auroc"] > 0.6


def test_dp_run_reports_epsilon(schools):
    cfg = FLConfig(rounds=3, client_frac=0.6, seed=0)
    cfg.dp.enabled = True
    cfg.dp.noise_multiplier = 1.0
    result, logs, _ = _run(cfg, schools)
    eps = [r["epsilon"] for r in logs if r["event"] == "round"]
    assert eps == sorted(eps) and result["epsilon"] == pytest.approx(eps[-1])


def test_stale_and_duplicate_updates_are_ignored(schools):
    coord = Coordinator(FLConfig(rounds=1, client_frac=1.0), 8, ["a", "b"], log=lambda r: None)
    coord.phase, coord.round, coord.selected = "training", 3, {"a"}
    z = encode(np.zeros(coord.model.n_params))
    assert coord.submit_update("a", 2, z, 10)["reason"] == "stale"
    assert coord.submit_update("b", 3, z, 10)["reason"] == "stale"
    assert coord.submit_update("a", 3, z, 10)["accepted"]
    assert coord.submit_update("a", 3, z, 10)["reason"] == "duplicate"
    assert coord.register("zzz", 1, 1, [0.0] * 8, [0.0] * 8)["ok"] is False


# ---------------------------------------------------------------------- secure aggregation

def _protocol(n=6, never_share=(), drop_after_share=()):
    from fedpriv.net.secagg import SecAggClient, SecAggServer

    rng = np.random.default_rng(0)
    ids = [str(i) for i in range(n)]
    xs = {c: rng.normal(size=20) for c in ids}
    cl = {c: SecAggClient(c, 1) for c in ids}
    srv = SecAggServer()
    for c in ids:
        srv.keys[c] = cl[c].advertise()
    peers = srv.peers()
    for c in ids:
        if c not in never_share:
            srv.cts[c] = cl[c].share_keys(peers, srv.t)
    u2 = srv.u2()
    for c in u2:
        if c not in drop_after_share:
            srv.masked[c] = cl[c].masked_input(xs[c], u2, srv.inbox(c))
    return xs, cl, srv


def test_wire_secagg_recovers_survivor_sum_with_dropouts():
    xs, cl, srv = _protocol(never_share={"5"}, drop_after_share={"2"})
    u3 = srv.u3()
    assert u3 == ["0", "1", "3", "4"]
    for c in u3:
        srv.reveals[c] = cl[c].unmask(u3)
    np.testing.assert_allclose(srv.finish(), sum(xs[c] for c in u3), atol=1e-6)
    # what the server saw for one school is nowhere near that school's update
    from fedpriv.privacy.secure_aggregation import FixedPoint
    assert not np.allclose(FixedPoint().decode(srv.masked["0"]), xs["0"], atol=1.0)


def test_wire_secagg_clients_refuse_unsafe_unmask_requests():
    from fedpriv.privacy.secure_aggregation import SecAggAbort

    _, cl, srv = _protocol()
    with pytest.raises(SecAggAbort):          # fewer than t survivors claimed
        cl["0"].unmask(["0", "1"])
    with pytest.raises(SecAggAbort):          # a school that never shared keys
        cl["0"].unmask(["0", "1", "2", "3", "99"])


def test_wire_secagg_rejects_tampered_shares():
    from cryptography.exceptions import InvalidTag

    from fedpriv.net.secagg import SecAggClient, SecAggServer, b64, unb64

    cl = {c: SecAggClient(c, 1) for c in "abc"}
    srv = SecAggServer()
    for c in cl:
        srv.keys[c] = cl[c].advertise()
    peers = srv.peers()
    for c in cl:
        srv.cts[c] = cl[c].share_keys(peers, srv.t)
    blob = bytearray(unb64(srv.cts["b"]["a"]))
    blob[-1] ^= 1
    srv.cts["b"]["a"] = b64(bytes(blob))
    with pytest.raises(InvalidTag):
        cl["a"].masked_input(np.zeros(3), srv.u2(), srv.inbox("a"))


def test_networked_secure_aggregation_matches_plain_fedavg(schools):
    cfg = FLConfig(rounds=3, client_frac=1.0, seed=7)
    cfg.local.batch_size = None
    plain, _, _ = _run(cfg, schools)
    cfg.secure_agg = True
    secure, logs, _ = _run(cfg, schools)
    np.testing.assert_allclose(decode(secure["theta"]), decode(plain["theta"]), atol=1e-6)
    rounds = [r for r in logs if r["event"] == "round"]
    assert all(r["secure_agg"]["u3"] == 5 and not r["secure_agg"]["aborted"] for r in rounds)


def test_networked_secure_aggregation_recovers_a_dropout(schools):
    # One round: school 2 shares its keys, then stalls past the masked-input
    # deadline, so its pairwise masks must be rebuilt from Shamir shares.
    cfg = FLConfig(rounds=1, client_frac=1.0, seed=0, secure_agg=True)
    result, logs, _ = _run(cfg, schools, round_timeout=1.5, straggle={"2": 2.5})
    (rnd,) = [r for r in logs if r["event"] == "round"]
    assert rnd["secure_agg"]["u2"] == 5 and rnd["secure_agg"]["recovered"] == ["2"]
    assert rnd["arrived"] == 4 and not rnd["secure_agg"]["aborted"]
    assert result["auroc"] > 0.6


def test_secure_aggregation_refuses_robust_aggregators():
    with pytest.raises(ValueError, match="Secure aggregation"):
        Coordinator(FLConfig(secure_agg=True, aggregator="krum"), 8, ["a"], log=lambda r: None)


def test_networked_dp_ftrl_matches_the_simulator(schools):
    """DP-FTRL over HTTP: same rota, same tree noise, same parameters as simulated."""
    cfg = FLConfig(rounds=5, client_frac=0.6, seed=4)
    cfg.local.batch_size = None
    cfg.local.steps = 10
    cfg.dp.enabled, cfg.dp.mechanism, cfg.dp.target_epsilon = True, "tree", 4.0
    result, logs, _ = _run(cfg, schools)

    ds = federated_standardize(FederatedDataset(
        clients={int(c): s for c, s in schools.items()}, feature_names=["f"] * schools["0"].x_train.shape[1], name="t"))
    sim = run_federated(ds, cfg)
    np.testing.assert_allclose(decode(result["theta"]), sim.theta, rtol=1e-9, atol=1e-12)
    assert result["mechanism"] == "tree"
    assert result["epsilon"] == pytest.approx(sim.privacy["epsilon"])
    assert [r["arrived"] for r in logs if r["event"] == "round"] == [3, 2, 3, 2, 3]
