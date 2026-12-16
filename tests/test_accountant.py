"""The RDP accountant must agree with Google's dp-accounting library."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fedpriv.privacy.accountant import (
    DEFAULT_ORDERS,
    RDPAccountant,
    calibrate_noise_multiplier,
    compute_epsilon,
    rdp_sampled_gaussian,
)

CASES = [
    (0.5, 0.5, 30, 1e-5),
    (0.5, 1.1, 30, 1e-5),
    (0.5, 2.0, 30, 1e-5),
    (0.5, 3.0, 30, 1e-5),
    (0.1, 1.0, 100, 1e-5),
    (0.01, 1.1, 1000, 1e-6),
    (1.0, 2.0, 10, 1e-5),
]


@pytest.mark.parametrize("q,sigma,steps,delta", CASES)
def test_matches_google_dp_accounting(q, sigma, steps, delta):
    dpa = pytest.importorskip("dp_accounting")
    from dp_accounting import rdp

    ref = rdp.RdpAccountant(orders=list(DEFAULT_ORDERS))
    event = dpa.GaussianDpEvent(sigma)
    if q < 1.0:
        event = dpa.PoissonSampledDpEvent(q, event)
    ref.compose(dpa.SelfComposedDpEvent(event, steps))
    assert compute_epsilon(q, sigma, steps, delta) == pytest.approx(ref.get_epsilon(delta),
                                                                     rel=1e-6)


def test_unsampled_gaussian_closed_form():
    # Without subsampling, RDP(α) of the Gaussian mechanism is α / (2σ²) per step.
    sigma, steps = 1.7, 5
    rdp = rdp_sampled_gaussian(1.0, sigma, steps, orders=[2, 8, 32])
    np.testing.assert_allclose(rdp, [steps * a / (2 * sigma ** 2) for a in (2, 8, 32)])


def test_legacy_bound_under_reported_epsilon():
    """Regression test for the bug fixed in v0.2: α q²/(2σ²) is not an upper bound."""
    q, sigma, steps, delta = 0.5, 0.5, 30, 1e-5
    orders = np.array(DEFAULT_ORDERS, dtype=float)
    legacy_rdp = steps * orders * q ** 2 / (2 * sigma ** 2)
    legacy_eps = np.min(legacy_rdp + math.log(1 / delta) / (orders - 1))
    assert compute_epsilon(q, sigma, steps, delta) > 2 * legacy_eps


def test_epsilon_monotonic():
    assert compute_epsilon(0.5, 1.0, 10, 1e-5) < compute_epsilon(0.5, 1.0, 20, 1e-5)
    assert compute_epsilon(0.5, 2.0, 10, 1e-5) < compute_epsilon(0.5, 1.0, 10, 1e-5)
    assert compute_epsilon(0.1, 1.0, 10, 1e-5) < compute_epsilon(0.5, 1.0, 10, 1e-5)


def test_degenerate_cases():
    assert compute_epsilon(0.0, 1.0, 10, 1e-5) == 0.0
    assert math.isinf(compute_epsilon(0.5, 0.0, 10, 1e-5))
    with pytest.raises(ValueError):
        rdp_sampled_gaussian(1.5, 1.0)
    with pytest.raises(ValueError):
        compute_epsilon(0.5, 1.0, 10, 0.0)


@pytest.mark.parametrize("target", [0.5, 1.0, 4.0, 16.0])
def test_calibration_round_trip(target):
    sigma = calibrate_noise_multiplier(target, q=0.5, steps=30, delta=1e-5)
    assert compute_epsilon(0.5, sigma, 30, 1e-5) <= target
    assert compute_epsilon(0.5, sigma * 0.99, 30, 1e-5) > target * 0.97


def test_stateful_accountant_composes():
    acc = RDPAccountant()
    for _ in range(30):
        acc.step(0.5, 1.1)
    assert acc.steps == 30
    assert acc.epsilon(1e-5) == pytest.approx(compute_epsilon(0.5, 1.1, 30, 1e-5))
    acc2 = RDPAccountant()
    acc2.step(0.5, 1.1, n=30)
    assert acc2.epsilon(1e-5) == pytest.approx(acc.epsilon(1e-5))
