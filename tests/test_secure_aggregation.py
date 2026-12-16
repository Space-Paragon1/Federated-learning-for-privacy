import secrets

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fedpriv.privacy.secure_aggregation import (
    FixedPoint,
    SecAggAbort,
    SecureAggregator,
    prg,
    shamir_reconstruct,
    shamir_share,
)


def _updates(rng, n=6, d=9, scale=1.0):
    return {f"school_{i:02d}": scale * rng.normal(size=d) for i in range(n)}


@pytest.mark.parametrize("bits,frac", [(64, 24), (32, 16)])
def test_fixed_point_round_trip(bits, frac, rng):
    fp = FixedPoint(bits, frac)
    x = rng.uniform(-100, 100, size=50)
    np.testing.assert_allclose(fp.decode(fp.encode(x)), x, atol=2.0 ** -frac)


def test_fixed_point_overflow_is_loud():
    with pytest.raises(OverflowError):
        FixedPoint(32, 16).encode(np.array([40000.0]))


@settings(max_examples=25, deadline=None)
@given(t=st.integers(2, 6), extra=st.integers(0, 4))
def test_shamir_any_t_shares_rebuild_secret(t, extra):
    secret = secrets.token_bytes(32)
    shares = shamir_share(secret, t, list(range(1, t + extra + 1)))
    subset = dict(list(shares.items())[extra:])         # the *last* t+... shares
    assert shamir_reconstruct(subset, t) == secret


def test_shamir_too_few_shares_aborts():
    shares = shamir_share(b"\x01" * 32, 3, [1, 2, 3])
    with pytest.raises(SecAggAbort):
        shamir_reconstruct({1: shares[1], 2: shares[2]}, 3)


def test_prg_is_deterministic_and_seed_sensitive():
    a, b = prg(b"\x00" * 32, 100), prg(b"\x00" * 32, 100)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, prg(b"\x01" + b"\x00" * 31, 100))


def test_sum_is_exact_without_dropout(rng):
    ups = _updates(rng)
    agg = SecureAggregator()
    total, tr = agg.aggregate(ups)
    fp = agg.fp
    exact = fp.decode(sum(fp.encode(u) for u in ups.values()))
    np.testing.assert_array_equal(total, exact)          # bit-exact in the ring
    np.testing.assert_allclose(total, sum(ups.values()), atol=1e-5)
    assert tr.dropped == [] and tr.n_survivors == 6


def test_sum_recovers_after_dropout(rng):
    ups = _updates(rng, n=8)
    gone = {"school_02", "school_05"}
    total, tr = SecureAggregator().aggregate(ups, drop_after_sharing=gone)
    expected = sum(u for k, u in ups.items() if k not in gone)
    np.testing.assert_allclose(total, expected, atol=1e-5)
    assert sorted(tr.dropped) == sorted(gone)


def test_too_many_dropouts_abort(rng):
    ups = _updates(rng, n=6)                              # threshold = 4
    with pytest.raises(SecAggAbort):
        SecureAggregator().aggregate(ups, drop_after_sharing={"school_00", "school_01",
                                                              "school_02"})


def test_server_view_reveals_nothing_about_one_update(rng):
    """A single masked input is (pseudo)uniform: decoding it gives garbage of huge
    magnitude that is uncorrelated with the school's real update."""
    ups = _updates(rng, n=5, d=2000)
    _, tr = SecureAggregator().aggregate(ups)
    for pid, y in tr.masked_inputs.items():
        bits = np.unpackbits(y.view(np.uint8))
        assert abs(bits.mean() - 0.5) < 0.01              # balanced bits
        decoded = FixedPoint().decode(y)
        assert np.median(np.abs(decoded)) > 1e6           # not near the true scale of ~1
        assert abs(np.corrcoef(decoded, ups[pid])[0, 1]) < 0.1


# --------------------------------------------------------------------------- in training

def _cfg(**kw):
    from fedpriv.fl import FLConfig

    kw.setdefault("client_frac", 0.5)
    cfg = FLConfig(rounds=4, seed=7, **kw)
    cfg.local.steps = 20
    return cfg


@pytest.mark.parametrize("weighted,dropout", [(True, 0.0), (False, 0.0), (True, 0.2)])
def test_secure_fedavg_matches_plain_fedavg(small_ds, weighted, dropout):
    """SecAgg changes what the server can see, not what it computes, even when
    schools drop out after key sharing."""
    from fedpriv.fl import run_federated

    kw = {"weighted": weighted, "dropout": dropout, "client_frac": 1.0}
    plain = run_federated(small_ds, _cfg(**kw))
    secure = run_federated(small_ds, _cfg(**kw, secure_agg=True))
    np.testing.assert_allclose(secure.theta, plain.theta, atol=1e-5)
    assert secure.privacy["secure_aggregation"]["aborted_rounds"] == 0


def test_secure_dp_fedavg_matches_central_dp(small_ds):
    from fedpriv.fl import run_federated
    from fedpriv.privacy.dp import DPConfig

    dp = DPConfig(enabled=True, noise_multiplier=1.0, clip_norm=0.5)
    plain = run_federated(small_ds, _cfg(dp=dp))
    secure = run_federated(small_ds, _cfg(dp=DPConfig(**vars(dp)), secure_agg=True))
    np.testing.assert_allclose(secure.theta, plain.theta, atol=1e-5)
    assert secure.privacy["epsilon"] == pytest.approx(plain.privacy["epsilon"])


def test_secure_agg_skips_round_below_threshold(small_ds):
    from fedpriv.fl import run_federated

    res = run_federated(small_ds, _cfg(client_frac=0.5, dropout=0.9, secure_agg=True))
    assert res.privacy["secure_aggregation"]["aborted_rounds"] >= 1


def test_secure_agg_rejects_robust_aggregators(small_ds):
    from fedpriv.fl import run_federated

    with pytest.raises(ValueError, match="Secure aggregation"):
        run_federated(small_ds, _cfg(aggregator="coord_median", secure_agg=True))
