from __future__ import annotations

import numpy as np
import pytest

from fedpriv.metrics.classification import (
    THRESHOLD_GRID,
    average_precision,
    binary_classification_metrics,
    brier_score,
    confusion_counts,
    evaluate_predictions,
    expected_calibration_error,
    f1_from_counts,
    roc_auc,
    select_threshold,
)
from fedpriv.metrics.fairness import per_client_fairness, subgroup_gaps
from fedpriv.metrics.stats import mean_ci, summarize_dicts


def _brute_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


def test_roc_auc_matches_pairwise_definition(rng):
    y = (rng.random(300) < 0.3).astype(int)
    s = np.round(rng.random(300) + 0.3 * y, 2)   # rounding creates ties
    assert roc_auc(y, s) == pytest.approx(_brute_auc(y, s))


def test_roc_auc_edge_cases():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert np.isnan(roc_auc(np.ones(5), np.linspace(0, 1, 5)))


def test_average_precision_hand_example():
    # Ranked: 1 (pos), 2 (neg), 3 (pos): AP = 1/2 * 1 + 1/2 * 2/3
    y = np.array([1, 0, 1])
    s = np.array([0.9, 0.8, 0.7])
    assert average_precision(y, s) == pytest.approx(0.5 + 1 / 3)


def test_basic_metrics():
    m = binary_classification_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (m.accuracy, m.precision, m.recall, m.f1) == (0.5, 0.5, 0.5, 0.5)
    assert brier_score(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0
    assert expected_calibration_error(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0


def test_federated_threshold_equals_pooled(rng):
    """Summing per-school confusion counts must equal counts on pooled data."""
    ys = [(rng.random(n) < 0.3).astype(int) for n in (40, 70, 25)]
    ps = [np.clip(0.3 * y + rng.random(len(y)) * 0.7, 0, 1) for y in ys]
    summed = sum(confusion_counts(y, p) for y, p in zip(ys, ps))
    pooled = confusion_counts(np.concatenate(ys), np.concatenate(ps))
    np.testing.assert_array_equal(summed, pooled)
    assert summed.sum(axis=1).tolist() == [135] * len(THRESHOLD_GRID)
    t = select_threshold(summed)
    assert f1_from_counts(summed).max() == pytest.approx(
        evaluate_predictions(np.concatenate(ys), np.concatenate(ps), t)["f1"])


def test_fairness_and_subgroups(rng):
    y = {0: np.array([1, 0, 1, 0]), 1: np.array([1, 1, 0, 0])}
    p = {0: np.array([0.9, 0.1, 0.8, 0.2]), 1: np.array([0.2, 0.3, 0.7, 0.9])}
    fair = per_client_fairness(y, p, 0.5)
    assert fair.best_f1 == 1.0 and fair.worst_f1 == 0.0 and fair.n_clients == 2

    yy = np.array([1, 1, 1, 1, 0, 0])
    pp = np.array([0.9, 0.9, 0.1, 0.1, 0.2, 0.2])
    g = np.array([0, 0, 1, 1, 0, 1])
    gaps = subgroup_gaps(yy, pp, {"group": g}, 0.5)["group"]
    assert gaps["equal_opportunity_gap"] == pytest.approx(1.0)
    assert gaps["fpr_gap"] == pytest.approx(0.0)
    # group 0 is calibrated in the large; group 1 under-predicts risk by 0.533
    assert gaps["calibration_gap"] == pytest.approx(0.8 / 1.5)


def test_mean_ci():
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(2.4841, rel=1e-3)
    assert mean_ci([5.0]) == (5.0, 0.0)
    means, cis = summarize_dicts([{"a": 1.0, "b": "x"}, {"a": 3.0, "b": "y"}])
    assert means == {"a": 2.0} and "b" not in cis
