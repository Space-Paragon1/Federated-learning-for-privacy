"""Shared pytest fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fedpriv.data.dataset import FederatedDataset, federated_standardize, split_by_client
from fedpriv.data.synthetic import FEATURES, SyntheticConfig, generate


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def small_xy(rng) -> tuple[np.ndarray, np.ndarray]:
    """200 linearly separable-ish samples with 8 features."""
    x = rng.normal(size=(200, 8))
    w = rng.normal(size=8)
    y = (x @ w + 0.3 * rng.normal(size=200) > 0).astype(float)
    return x, y


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    return generate(SyntheticConfig(n_clients=6, students_per_client=120, seed=3))


@pytest.fixture(scope="session")
def small_ds(small_df) -> FederatedDataset:
    return federated_standardize(split_by_client(small_df, FEATURES, seed=0))
