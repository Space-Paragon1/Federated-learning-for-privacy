"""Aggregate repeated runs (different seeds) into means and confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mean_ci(values, confidence: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of a Student-t confidence interval (NaNs ignored)."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    half = stats.t.ppf(0.5 + confidence / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def summarize_dicts(dicts: list[dict], confidence: float = 0.95) -> tuple[dict, dict]:
    """Average numeric fields across a list of flat dicts; return (means, ci_half_widths)."""
    keys = [k for k, v in dicts[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    means, cis = {}, {}
    for k in keys:
        means[k], cis[k] = mean_ci([d.get(k) for d in dicts], confidence)
    return means, cis


def average_rounds(per_round_runs: list[list[dict]]) -> list[dict]:
    """Average per-round records across seeds (rounds aligned by index)."""
    n_rounds = min(len(r) for r in per_round_runs)
    out = []
    for i in range(n_rounds):
        rows = [run[i] for run in per_round_runs]
        means, _ = summarize_dicts(rows)
        out.append(means)
    return out
