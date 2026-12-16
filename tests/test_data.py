from __future__ import annotations

import numpy as np

from fedpriv.data.dataset import federated_standardize, split_by_client
from fedpriv.data.synthetic import FEATURES, LABEL, SyntheticConfig, generate


def test_generator_shape_and_prevalence():
    df = generate(SyntheticConfig(n_clients=10, students_per_client=200, seed=1))
    assert df["client_id"].nunique() == 10
    assert abs(df[LABEL].mean() - 0.27) < 0.03
    assert set(FEATURES) <= set(df.columns)
    assert {"gender", "low_income", "disability"} <= set(df.columns)


def test_heterogeneity_knobs():
    homo = generate(SyntheticConfig(n_clients=12, quantity_skew=0, label_skew=0,
                                    covariate_shift=0, concept_shift=0, seed=5))
    het = generate(SyntheticConfig(n_clients=12, quantity_skew=1.0, label_skew=1.5, seed=5))
    assert homo.groupby("client_id").size().nunique() == 1
    assert het.groupby("client_id").size().std() > 50
    assert het.groupby("client_id")[LABEL].mean().std() > \
        2 * homo.groupby("client_id")[LABEL].mean().std()


def test_split_is_disjoint_stratified_and_deterministic(small_df):
    ds1 = split_by_client(small_df, FEATURES, seed=0)
    ds2 = split_by_client(small_df, FEATURES, seed=0)
    for cid, c in ds1.clients.items():
        n = len(c.y_train) + len(c.y_val) + len(c.y_test)
        assert n == (small_df["client_id"] == cid).sum()
        assert abs(c.y_test.mean() - c.y_train.mean()) < 0.1
        np.testing.assert_array_equal(c.x_test, ds2.clients[cid].x_test)


def test_federated_standardisation_equals_pooled(small_df):
    raw = split_by_client(small_df, FEATURES, seed=0)
    pooled_train, _ = raw.pooled("train")
    mu, sd = pooled_train.mean(axis=0), pooled_train.std(axis=0)
    fed = federated_standardize(raw)
    x_fed, _ = fed.pooled("train")
    np.testing.assert_allclose(x_fed, (pooled_train - mu) / (sd + 1e-8), atol=1e-9)
    x_test_fed, _ = fed.pooled("test")
    x_test_raw, _ = raw.pooled("test")
    np.testing.assert_allclose(x_test_fed, (x_test_raw - mu) / (sd + 1e-8), atol=1e-9)


def test_groups_align_with_pooled_test(small_ds):
    _, y = small_ds.pooled("test")
    groups = small_ds.pooled_groups()
    assert all(len(g) == len(y) for g in groups.values())
