"""Per-round client selection and dropout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoundSchedule:
    selected: list[int]    # clients asked to participate
    survivors: list[int]   # clients whose update actually arrived


def sample_clients(rng: np.random.Generator, client_ids: list[int], frac: float,
                   mode: str = "fixed") -> list[int]:
    """Select participants for one round.

    * ``fixed``   – exactly max(1, ⌊frac·N⌋) clients without replacement
    * ``poisson`` – each client independently with probability ``frac``. This is
      the sampling scheme assumed by the DP accountant; the round may be empty.
    """
    if mode == "fixed":
        m = max(1, int(len(client_ids) * frac))
        return sorted(int(c) for c in rng.choice(client_ids, size=m, replace=False))
    if mode == "poisson":
        mask = rng.random(len(client_ids)) < frac
        return [int(c) for c, keep in zip(client_ids, mask) if keep]
    raise ValueError(f"unknown sampling mode '{mode}'")


def apply_dropout(rng: np.random.Generator, selected: list[int], rate: float) -> list[int]:
    if rate <= 0:
        return list(selected)
    return [c for c in selected if rng.random() >= rate]


def schedule_round(rng: np.random.Generator, client_ids: list[int], frac: float,
                   dropout: float, mode: str = "fixed") -> RoundSchedule:
    selected = sample_clients(rng, client_ids, frac, mode)
    return RoundSchedule(selected=selected, survivors=apply_dropout(rng, selected, dropout))
