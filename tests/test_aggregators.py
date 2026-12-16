from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fedpriv.fl.aggregators import (
    AGGREGATORS,
    aggregate,
    coord_median,
    fedavg,
    krum,
    multi_krum,
    norm_bounded,
    trimmed_mean,
)


def test_fedavg_weighted_mean():
    d = np.array([[1.0, 0.0], [3.0, 2.0]])
    np.testing.assert_allclose(fedavg(d, np.array([1, 1])), [2.0, 1.0])
    np.testing.assert_allclose(fedavg(d, np.array([3, 1])), [1.5, 0.5])


def test_fedavg_rejects_bad_input():
    with pytest.raises(ValueError):
        fedavg(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        fedavg(np.ones((2, 3)), np.zeros(2))


@pytest.mark.parametrize("method", ["coord_median", "trimmed_mean", "krum", "multi_krum",
                                    "norm_bounded"])
def test_robust_rules_resist_one_outlier(method, rng):
    honest = 1.0 + 0.05 * rng.normal(size=(9, 4))
    outlier = np.full((1, 4), 1e3)
    out = aggregate(method, np.vstack([honest, outlier]),
                    **({"trim_frac": 0.2} if method == "trimmed_mean" else {}))
    assert np.all(np.abs(out - 1.0) < 0.5), method


def test_fedavg_is_not_robust(rng):
    d = np.vstack([np.ones((9, 2)), np.full((1, 2), 1e3)])
    assert np.all(fedavg(d) > 50)


def test_krum_returns_a_client_update(rng):
    d = rng.normal(size=(7, 5))
    out = krum(d)
    assert any(np.allclose(out, row) for row in d)


def test_multi_krum_with_m_one_equals_krum(rng):
    d = rng.normal(size=(8, 3))
    np.testing.assert_allclose(multi_krum(d, m=1), krum(d))


def test_norm_bounded_clips_to_median_norm(rng):
    d = rng.normal(size=(6, 3))
    d[0] *= 100
    med = np.median(np.linalg.norm(d, axis=1))
    out = norm_bounded(d)
    assert np.linalg.norm(out) <= med + 1e-9


@given(arrays(np.float64, st.tuples(st.integers(3, 12), st.integers(1, 6)),
              elements=st.floats(-100, 100, allow_nan=False)))
@settings(max_examples=150, deadline=None)
def test_coordinatewise_rules_stay_in_range(d):
    lo, hi = d.min(axis=0) - 1e-9, d.max(axis=0) + 1e-9
    for out in (coord_median(d), trimmed_mean(d, trim_frac=0.2)):
        assert np.all(out >= lo) and np.all(out <= hi)


def test_dispatcher(rng):
    d = rng.normal(size=(6, 4))
    for method in AGGREGATORS:
        assert aggregate(method, d).shape == (4,)
    with pytest.raises(ValueError, match="Unknown aggregation method"):
        aggregate("nonexistent", d)
