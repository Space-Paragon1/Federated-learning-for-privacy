"""Personalisation by local fine-tuning (Yu et al., 2020, "Salvaging FL by local adaptation").

After federated training each school fine-tunes the global model for k local
steps on its own data, with no extra communication, and keeps the result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fedpriv.data.dataset import FederatedDataset
from fedpriv.fl.client import LocalTrainConfig, local_update
from fedpriv.metrics.classification import binary_classification_metrics, roc_auc
from fedpriv.models.base import Model


@dataclass
class PersonalizationReport:
    fine_tune_steps: int
    per_client: list[dict]

    def _mean(self, key: str) -> float:
        vals = [c[key] for c in self.per_client if not np.isnan(c[key])]
        return float(np.mean(vals)) if vals else float("nan")

    def to_dict(self) -> dict:
        g = [c["global_f1"] for c in self.per_client]
        p = [c["personal_f1"] for c in self.per_client]
        return {
            "fine_tune_steps": self.fine_tune_steps,
            "mean_global_f1": float(np.mean(g)),
            "mean_personal_f1": float(np.mean(p)),
            "mean_improvement": float(np.mean(np.subtract(p, g))),
            "worst_global_f1": float(np.min(g)),
            "worst_personal_f1": float(np.min(p)),
            "mean_global_auroc": self._mean("global_auroc"),
            "mean_personal_auroc": self._mean("personal_auroc"),
            "pct_clients_improved": float(np.mean(np.subtract(p, g) > 0)),
            "per_client": self.per_client,
        }


def evaluate_personalization(model: Model, theta: np.ndarray, ds: FederatedDataset,
                             threshold: float, fine_tune_steps: int = 10, lr: float = 0.05,
                             l2: float = 1e-3, seed: int = 0) -> PersonalizationReport:
    rng = np.random.default_rng(seed)
    cfg = LocalTrainConfig(steps=fine_tune_steps, lr=lr, l2=l2)
    rows = []
    for cid in ds.client_ids:
        c = ds.clients[cid]
        theta_p = theta + local_update(model, theta, c.x_train, c.y_train, cfg, rng)
        p_g = model.predict_proba(theta, c.x_test)
        p_p = model.predict_proba(theta_p, c.x_test)
        f1_g = binary_classification_metrics(c.y_test, (p_g >= threshold).astype(int)).f1
        f1_p = binary_classification_metrics(c.y_test, (p_p >= threshold).astype(int)).f1
        rows.append({
            "client_id": cid, "global_f1": f1_g, "personal_f1": f1_p,
            "improvement": f1_p - f1_g,
            "global_auroc": roc_auc(c.y_test, p_g), "personal_auroc": roc_auc(c.y_test, p_p),
        })
    return PersonalizationReport(fine_tune_steps=fine_tune_steps, per_client=rows)
