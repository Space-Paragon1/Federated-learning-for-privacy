from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fedpriv.privacy.dp import DPConfig, clip_by_l2, clip_rows, dp_fedavg_aggregate

finite = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)


@given(arrays(np.float64, st.integers(1, 20), elements=finite), st.floats(0.01, 10.0))
@settings(max_examples=200, deadline=None)
def test_clip_bounds_norm_and_preserves_direction(v, c):
    out = clip_by_l2(v, c)
    assert np.linalg.norm(out) <= c * (1 + 1e-9)
    if np.linalg.norm(v) <= c:
        np.testing.assert_array_equal(out, v)
    elif np.linalg.norm(v) > 1e-9:
        cos = out @ v / (np.linalg.norm(out) * np.linalg.norm(v))
        assert cos == pytest.approx(1.0)


def test_clip_rows(rng):
    mat = rng.normal(0, 5, size=(10, 6))
    clipped, norms = clip_rows(mat, 1.0)
    assert np.all(np.linalg.norm(clipped, axis=1) <= 1.0 + 1e-12)
    np.testing.assert_allclose(norms, np.linalg.norm(mat, axis=1))


def test_noise_is_calibrated_to_the_sum(rng):
    """Noise std on the released average must be σ·C / (q·N)."""
    cfg = DPConfig(enabled=True, noise_multiplier=2.0, clip_norm=0.5)
    zeros = np.zeros((4, 3))
    samples = np.array([dp_fedavg_aggregate(zeros, cfg, expected_clients=10.0, rng=rng)[0]
                        for _ in range(4000)])
    assert samples.std() == pytest.approx(2.0 * 0.5 / 10.0, rel=0.05)


def test_sensitivity_of_one_client_is_bounded(rng):
    """Without noise, adding one client moves the sum by at most C."""
    cfg = DPConfig(enabled=True, noise_multiplier=0.0, clip_norm=1.0)
    base = rng.normal(0, 3, size=(5, 4))
    extra = rng.normal(0, 100, size=(1, 4))
    a, _ = dp_fedavg_aggregate(base, cfg, 1.0, rng)
    b, _ = dp_fedavg_aggregate(np.vstack([base, extra]), cfg, 1.0, rng)
    assert np.linalg.norm(b - a) <= 1.0 + 1e-9


def test_empty_round_releases_pure_noise(rng):
    cfg = DPConfig(enabled=True, noise_multiplier=1.0, clip_norm=1.0)
    out, info = dp_fedavg_aggregate(np.zeros((0, 5)), cfg, 2.0, rng, n_params=5)
    assert out.shape == (5,)
    assert np.any(out != 0)
    assert info["frac_clipped"] == 0.0
