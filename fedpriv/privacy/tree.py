"""Tree aggregation: noisy running sums for DP-FTRL (Kairouz et al., ICML 2021).

DP-FTRL never relies on random sampling. Schools join on a fixed, public
schedule and the server releases *running sums* of the clipped updates
through the binary-tree mechanism (Dwork et al. 2010; Chan, Shi & Song 2011).
The tree has a leaf per round. When a dyadic block of rounds
[j·2^h, (j+1)·2^h) is complete, the server releases that block's sum plus
fresh Gaussian noise N(0, s²·I). The running sum after t rounds adds up the
≤ log₂ t completed blocks that tile [0, t), so its noise grows with log t
instead of with t as it does when every round gets its own noise.

**Restarts.** A school that joins every b rounds lands in many blocks of a
long tree. DP-FTRL restarts the tree every ``restart_every`` rounds (one
pass over the schools by default), which caps how many blocks each
participation touches.

**Estimators.** ``plain`` sums the noisy blocks of the decomposition.
``efficient`` (Honaker 2015) also uses each block's children. A block's
estimate is the inverse-variance-weighted mean of its own noisy sum and the
sum of its children's estimates, which is never worse and helps more the
taller the tree. Both are post-processing of the released blocks and cost no
privacy.

**Privacy.** Every released block is a Gaussian mechanism on a sum of
clipped updates. A school that took part n_v times among the rounds under
block v moves that block's sum by at most n_v·C (C = clip norm), so the
whole release is one Gaussian mechanism with L2 sensitivity
C·sqrt(Σ_v n_v²) (zero-out adjacency: one school's updates replaced by
zeros). ``tree_sensitivity_sq`` computes Σ_v n_v² exactly from the public
schedule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ESTIMATORS = ("efficient", "plain")


@dataclass
class _Block:
    level: int
    total: np.ndarray | float   # exact sum of the leaves under the block (server side)
    est: np.ndarray | float     # released estimate of that sum
    var: float                  # variance of est per coordinate, in units of s²


def _combine(own: float, children: float) -> float:
    """Variance after inverse-variance weighting an own estimate with the children's."""
    return 1.0 / (1.0 / own + 1.0 / children)


class TreeAggregator:
    """Online binary-tree aggregation with optional restarts.

    ``add(x)`` takes round t's sum and returns the released estimate of the
    sum of every round so far (across restarts). With ``noise_std = 0`` that
    is the exact running sum. ``record=True`` keeps every released noisy
    block in ``released``, which the tests use to check the sensitivity.
    """

    def __init__(self, dim: int, noise_std: float, rng: np.random.Generator,
                 restart_every: int | None = None, estimator: str = "efficient",
                 record: bool = False):
        if estimator not in ESTIMATORS:
            raise ValueError(f"unknown estimator {estimator!r}; choose from {ESTIMATORS}")
        if restart_every is not None and restart_every < 1:
            raise ValueError("restart_every must be a positive number of rounds")
        self.dim, self.noise_std, self.rng = dim, noise_std, rng
        self.restart_every, self.estimator = restart_every, estimator
        self._stack: list[_Block] = []
        self._base = np.zeros(dim)
        self._leaves = 0
        self.blocks_released = 0
        self.released: list[np.ndarray] | None = [] if record else None

    def _release(self, level: int, total: np.ndarray, children=None) -> _Block:
        noisy = total + self.rng.normal(0.0, self.noise_std, size=self.dim)
        self.blocks_released += 1
        if self.released is not None:
            self.released.append(noisy)
        if children is None or self.estimator == "plain":
            return _Block(level, total, noisy, 1.0)
        left, right = children
        cvar = left.var + right.var
        var = _combine(1.0, cvar)
        est = var * (noisy + (left.est + right.est) / cvar)
        return _Block(level, total, est, var)

    def add(self, x: np.ndarray) -> np.ndarray:
        self._stack.append(self._release(0, np.asarray(x, dtype=float)))
        while len(self._stack) >= 2 and self._stack[-1].level == self._stack[-2].level:
            right, left = self._stack.pop(), self._stack.pop()
            self._stack.append(self._release(left.level + 1, left.total + right.total,
                                             (left, right)))
        self._leaves += 1
        running = self._base + sum(b.est for b in self._stack)
        if self.restart_every and self._leaves == self.restart_every:
            self._base, self._stack, self._leaves = running, [], 0
        return running


def prefix_variances(n_rounds: int, restart_every: int | None = None,
                     estimator: str = "efficient") -> np.ndarray:
    """Variance per coordinate of the running sum after each round, in units of s².

    Runs the same block bookkeeping as :class:`TreeAggregator` on variances only.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator {estimator!r}")
    out = np.empty(n_rounds)
    base, stack, leaves = 0.0, [], 0
    for t in range(n_rounds):
        stack.append((0, 1.0))
        while len(stack) >= 2 and stack[-1][0] == stack[-2][0]:
            (_, rv), (lvl, lv) = stack.pop(), stack.pop()
            stack.append((lvl + 1, _combine(1.0, lv + rv) if estimator == "efficient" else 1.0))
        out[t] = base + sum(v for _, v in stack)
        leaves += 1
        if restart_every and leaves == restart_every:
            base, stack, leaves = out[t], [], 0
    return out


def prefix_variance(t: int, restart_every: int | None = None,
                    estimator: str = "efficient") -> float:
    """Variance of the running sum after ``t`` rounds, in units of s²."""
    return float(prefix_variances(t, restart_every, estimator)[-1]) if t else 0.0


def released_blocks(n_rounds: int, restart_every: int | None = None) -> list[tuple[int, int]]:
    """[start, end) round ranges of every block released over ``n_rounds`` rounds."""
    window = restart_every or max(n_rounds, 1)
    blocks = []
    for w0 in range(0, n_rounds, window):
        length = min(window, n_rounds - w0)
        size = 1
        while size <= length:
            blocks += [(w0 + j * size, w0 + (j + 1) * size) for j in range(length // size)]
            size *= 2
    return blocks


def tree_sensitivity_sq(participation: np.ndarray, restart_every: int | None = None) -> float:
    """max over schools of Σ_blocks n_v², for a (rounds × schools) 0/1 schedule.

    Multiply by C² for the squared L2 sensitivity of everything the tree
    releases. With ``restart_every=1`` every round is its own tree, which is
    plain per-round noise: the result is the most rounds any school joined.
    """
    p = np.asarray(participation, dtype=float)
    if p.ndim != 2:
        raise ValueError("participation must be a (rounds, schools) matrix")
    if p.shape[0] == 0:
        return 0.0
    cum = np.vstack([np.zeros(p.shape[1]), np.cumsum(p, axis=0)])
    total = np.zeros(p.shape[1])
    for a, b in released_blocks(p.shape[0], restart_every):
        total += (cum[b] - cum[a]) ** 2
    return float(total.max())


def choose_restart(participation: np.ndarray, estimator: str = "efficient") -> int:
    """Restart period with the least noise on the model, averaged over training.

    For each candidate period R the noise needed for a fixed ε scales with
    sqrt(Σ n_v²), and the running sum then carries prefix_variances(·, R)
    units of that noise. Picks the R minimising Σ n_v² × mean variance. Only
    the public schedule goes in, so choosing R costs no privacy. R = 1 is
    plain per-round noise, so the tree is never noisier than the rota alone.
    """
    n_rounds = np.asarray(participation).shape[0]
    if n_rounds == 0:
        return 1
    cost = {r: tree_sensitivity_sq(participation, r)
            * float(prefix_variances(n_rounds, r, estimator).mean())
            for r in range(1, n_rounds + 1)}
    return min(cost, key=lambda r: (cost[r], r))


class _UnitNoise:
    """Stands in for the RNG: draw j is s·e_j, so every released estimate
    becomes its exact coefficient vector over the independent block noises."""

    def __init__(self, n: int):
        self.n, self.j = n, 0

    def normal(self, loc: float, scale: float, size: int) -> np.ndarray:
        v = np.zeros(self.n)
        v[self.j] = scale
        self.j += 1
        return v


def noise_profile(n_rounds: int, restart_every: int | None = None,
                  estimator: str = "efficient") -> tuple[np.ndarray, np.ndarray]:
    """Exact noise std per coordinate, in units of s, after each round.

    Returns (running, step): the noise on the running sum, which is what
    the model carries if every update is applied as is, and the noise on each
    round's increment (running_t − running_{t−1}), which is what a plain
    server step applies in that round. Per-round noise (``restart_every=1``)
    gives running = sqrt(t) and step = 1.
    """
    n_blocks = len(released_blocks(n_rounds, restart_every))
    agg = TreeAggregator(n_blocks, 1.0, _UnitNoise(n_blocks), restart_every, estimator)
    prev, running, step = np.zeros(n_blocks), [], []
    for _ in range(n_rounds):
        cur = agg.add(np.zeros(n_blocks))
        running.append(np.linalg.norm(cur))
        step.append(np.linalg.norm(cur - prev))
        prev = cur
    return np.array(running), np.array(step)
