"""Per-round client selection and dropout."""
from __future__ import annotations

import math
from collections.abc import Sequence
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


@dataclass(frozen=True)
class Rota:
    """A fixed, public participation schedule: the schools are split once into
    ⌈N/k⌉ cohorts of about k, and round r uses cohort (r − 1) mod ⌈N/k⌉.

    No randomness is involved after the split, which is what DP-FTRL and the
    no-amplification DP-FedAvg baseline assume: every school takes part
    exactly once every ⌈N/k⌉ rounds and anyone may know when.
    """

    client_ids: tuple
    cohorts: tuple[tuple, ...]

    @property
    def period(self) -> int:
        return len(self.cohorts)

    @property
    def mean_cohort(self) -> float:
        return len(self.client_ids) / self.period

    def cohort(self, round_num: int) -> list:
        return list(self.cohorts[(round_num - 1) % self.period])

    def participation(self, n_rounds: int) -> np.ndarray:
        """(n_rounds × schools) 0/1 matrix: who takes part in which round."""
        index = {c: i for i, c in enumerate(self.client_ids)}
        out = np.zeros((n_rounds, len(self.client_ids)))
        for r in range(n_rounds):
            out[r, [index[c] for c in self.cohort(r + 1)]] = 1.0
        return out


def make_rota(client_ids: Sequence, frac: float, seed: int) -> Rota:
    """Split the schools into cohorts of max(1, ⌊frac·N⌋) using a public seed."""
    ids = list(client_ids)
    k = max(1, int(len(ids) * frac))
    order = np.random.default_rng((seed, 1)).permutation(len(ids))
    groups = np.array_split(order, math.ceil(len(ids) / k))
    return Rota(tuple(ids), tuple(tuple(sorted(ids[i] for i in g)) for g in groups))
