"""System metrics: communication, wall-clock time, participation, convergence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RoundSystemMetrics:
    round_num: int
    wall_time_s: float
    bytes_broadcast: int    # server -> selected clients
    bytes_uploaded: int     # surviving clients -> server
    n_selected: int
    n_returned: int

    @property
    def total_bytes(self) -> int:
        return self.bytes_broadcast + self.bytes_uploaded

    @property
    def participation_rate(self) -> float:
        return self.n_returned / self.n_selected if self.n_selected else 0.0


def compute_system_summary(rounds: list[RoundSystemMetrics], metric_per_round: list[float],
                           target_fraction: float = 0.99) -> dict:
    """Aggregate per-round system metrics.

    ``rounds_to_target`` is the first round whose metric reaches
    ``target_fraction`` of the best value seen in the run.
    """
    cumulative = np.cumsum([r.total_bytes for r in rounds]).tolist() if rounds else []
    rounds_to_target = -1
    finite = [m for m in metric_per_round if m is not None and not np.isnan(m)]
    if finite:
        target = target_fraction * max(finite)
        for i, m in enumerate(metric_per_round):
            if m is not None and not np.isnan(m) and m >= target:
                rounds_to_target = i + 1
                break
    return {
        "total_wall_time_s": float(sum(r.wall_time_s for r in rounds)),
        "total_comm_bytes": int(cumulative[-1]) if cumulative else 0,
        "total_upload_bytes": int(sum(r.bytes_uploaded for r in rounds)),
        "cumulative_bytes_per_round": cumulative,
        "avg_participation_rate": float(np.mean([r.participation_rate for r in rounds]))
        if rounds else 0.0,
        "avg_clients_per_round": float(np.mean([r.n_returned for r in rounds])) if rounds else 0.0,
        "rounds_to_convergence": rounds_to_target,
    }
