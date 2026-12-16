"""Federated dataset container, per-school splits and federated standardisation."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fedpriv.data.synthetic import CLIENT, FEATURES, LABEL, SENSITIVE


@dataclass
class ClientSplit:
    """One school's data. Raw records never leave this object during training."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    groups_test: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.y_train)


@dataclass
class FederatedDataset:
    clients: dict[int, ClientSplit]
    feature_names: list[str]
    name: str = "synthetic"

    @property
    def client_ids(self) -> list[int]:
        return sorted(self.clients)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def pooled(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate one split across schools (evaluation only)."""
        xs = [getattr(self.clients[c], f"x_{split}") for c in self.client_ids]
        ys = [getattr(self.clients[c], f"y_{split}") for c in self.client_ids]
        return np.vstack(xs), np.concatenate(ys)

    def pooled_groups(self) -> dict[str, np.ndarray]:
        keys = self.clients[self.client_ids[0]].groups_test.keys()
        return {k: np.concatenate([self.clients[c].groups_test[k] for c in self.client_ids])
                for k in keys}

    def summary(self) -> str:
        sizes = [self.clients[c].n_train for c in self.client_ids]
        rates = [self.clients[c].y_train.mean() for c in self.client_ids]
        return (f"{self.name}: {len(self.clients)} schools, {sum(sizes)} training students "
                f"(per school {min(sizes)}-{max(sizes)}), base rate {min(rates):.2f}-{max(rates):.2f}")


def _stratified_indices(y: np.ndarray, val_frac: float, test_frac: float,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train, val, test = [], [], []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_frac))
        n_val = int(round(len(idx) * val_frac))
        test.append(idx[:n_test])
        val.append(idx[n_test:n_test + n_val])
        train.append(idx[n_test + n_val:])
    return np.concatenate(train), np.concatenate(val), np.concatenate(test)


def split_by_client(df: pd.DataFrame, features: list[str], seed: int,
                    val_frac: float = 0.1, test_frac: float = 0.2,
                    name: str = "synthetic") -> FederatedDataset:
    """Each school holds out its own stratified validation and test sets."""
    rng = np.random.default_rng(seed)
    clients: dict[int, ClientSplit] = {}
    sensitive = [c for c in SENSITIVE if c in df.columns]
    for cid, g in df.groupby(CLIENT, sort=True):
        x = g[features].to_numpy(dtype=float)
        y = g[LABEL].to_numpy(dtype=float)
        tr, va, te = _stratified_indices(y, val_frac, test_frac, rng)
        clients[int(cid)] = ClientSplit(
            x_train=x[tr], y_train=y[tr], x_val=x[va], y_val=y[va],
            x_test=x[te], y_test=y[te],
            groups_test={s: g[s].to_numpy()[te] for s in sensitive},
        )
    return FederatedDataset(clients=clients, feature_names=list(features), name=name)


def federated_standardize(ds: FederatedDataset) -> FederatedDataset:
    """Standardise features using global statistics computed *federatedly*.

    Each school reports only (n, sum x, sum x^2) of its training split; the
    server combines them into the global mean and variance. This is the same
    arithmetic as pooling the data, but no school reveals a single record, and
    the sums could themselves be protected with secure aggregation.
    """
    n = sum(c.n_train for c in ds.clients.values())
    s1 = sum(c.x_train.sum(axis=0) for c in ds.clients.values())
    s2 = sum((c.x_train ** 2).sum(axis=0) for c in ds.clients.values())
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0)) + 1e-8

    def z(x: np.ndarray) -> np.ndarray:
        return (x - mean) / std

    clients = {
        cid: ClientSplit(z(c.x_train), c.y_train, z(c.x_val), c.y_val, z(c.x_test), c.y_test,
                         c.groups_test)
        for cid, c in ds.clients.items()
    }
    return FederatedDataset(clients=clients, feature_names=ds.feature_names, name=ds.name)


DEFAULT_CSV = Path("data/synthetic/students.csv")


def dataset_from_frame(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.1,
                       test_frac: float = 0.2, name: str = "synthetic",
                       features: list[str] | None = None) -> FederatedDataset:
    """Split an in-memory student table per school and standardise it federatedly."""
    features = features or [f for f in FEATURES if f in df.columns]
    ds = split_by_client(df, features, seed=seed, val_frac=val_frac, test_frac=test_frac,
                         name=name)
    return federated_standardize(ds)


def load_dataset(path: Path | str | None = None, seed: int = 42, val_frac: float = 0.1,
                 test_frac: float = 0.2, generate_if_missing: bool = True) -> FederatedDataset:
    """Load a student CSV (generating the default synthetic set if needed),
    split it per school and standardise it federatedly."""
    path = Path(path) if path is not None else DEFAULT_CSV
    if not path.exists():
        if not generate_if_missing or path != DEFAULT_CSV:
            raise FileNotFoundError(path)
        from fedpriv.data.synthetic import SyntheticConfig, write

        write(SyntheticConfig(), path.parent)
    meta_path = path.parent / "meta.json"
    features = None
    if meta_path.exists():                 # e.g. OULAD declares its own feature list
        features = json.loads(meta_path.read_text()).get("features")
    name = path.parent.name if path.stem == "students" else path.stem
    return dataset_from_frame(pd.read_csv(path), seed, val_frac, test_frac, name=name,
                              features=features)
