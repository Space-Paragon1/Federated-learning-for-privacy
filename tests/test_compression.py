from __future__ import annotations

import numpy as np
import pytest

from fedpriv.privacy.compression import (
    dense_bytes,
    qsgd_bytes,
    quantisation_snr,
    stochastic_quantize,
    top_k_sparsify,
)


def test_qsgd_is_unbiased(rng):
    v = rng.normal(size=9)
    mean = np.mean([stochastic_quantize(v, 4, rng) for _ in range(20000)], axis=0)
    np.testing.assert_allclose(mean, v, atol=0.05 * np.linalg.norm(v))


def test_qsgd_values_lie_on_the_grid(rng):
    v = rng.normal(size=50)
    q = stochastic_quantize(v, 16, rng)
    levels = np.abs(q) / np.linalg.norm(v) * 15
    np.testing.assert_allclose(levels, np.round(levels), atol=1e-9)
    assert np.all((np.sign(q) == np.sign(v)) | (q == 0))


def test_more_bits_means_less_error(rng):
    v = rng.normal(size=200)
    assert quantisation_snr(v, stochastic_quantize(v, 256, rng)) > \
        quantisation_snr(v, stochastic_quantize(v, 4, rng))


def test_wire_sizes():
    assert dense_bytes(9) == 72
    assert qsgd_bytes(9, 4) == 6 + 4      # 9 coords * 5 bits = 45 bits -> 6 bytes, + norm
    assert qsgd_bytes(1000, 1) < dense_bytes(1000) / 30


def test_top_k(rng):
    v = np.array([0.1, -5.0, 0.2, 3.0])
    sparse, idx = top_k_sparsify(v, 0.5)
    assert set(idx.tolist()) == {1, 3}
    assert sparse.tolist() == [0.0, -5.0, 0.0, 3.0]


def test_zero_vector_passthrough(rng):
    assert np.all(stochastic_quantize(np.zeros(4), 16, rng) == 0)
    assert quantisation_snr(np.ones(3), np.ones(3)) == pytest.approx(float("inf"))
