"""Empirical privacy auditing of DP-FedAvg with canary clients, in one training run.

The accountant gives an *upper* bound on ε. An audit measures how much a
real attacker can actually distinguish, which checks that the implementation
does what the proof assumes. A bug such as forgetting to clip, or adding the
noise in the wrong place, shows up as an empirical ε above the bound.

Procedure (white-box, last iterate):

1. Draw ``m`` random unit vectors ("canary clients"). Flip a fair coin for
   each one: heads, it joins the population; tails, it never does.
2. Train with DP-FedAvg. A joined canary is Poisson-sampled like any school
   and always uploads ``C · c_i``, the largest update clipping allows.
3. Score each canary by ``⟨θ_T − θ_0, c_i⟩``. Joined canaries should score higher.

Two numbers come out of the scores:

* **Lower bound** (Steinke, Nasr & Jagielski, 2023). Guess "joined" for the
  ``k`` highest scores and "not joined" for the ``k`` lowest. Under (ε, δ)-DP the
  number of correct guesses is stochastically dominated by
  Binomial(2k, e^ε / (1 + e^ε)), up to an additive ``2mδ`` in probability. The
  largest ε that this rules out at confidence 1 − β is a valid lower bound.
  ``k`` is chosen from a small grid with a Bonferroni correction.
* **Estimate** (Andrew et al., 2024). Fit Gaussians to the joined and
  not-joined scores, read off the Gaussian-DP parameter μ = Δmean / sd, and
  convert μ to ε at the same δ. This is not a bound, but it is a much tighter
  picture of the leakage of the final model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, norm

K_GRID_FRACS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def random_canaries(m: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    c = rng.normal(size=(m, dim))
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def gdp_epsilon(mu: float, delta: float) -> float:
    """ε such that μ-Gaussian DP implies (ε, δ)-DP (Dong, Roth & Su, 2022)."""
    if mu <= 0:
        return 0.0

    def gap(eps: float) -> float:
        return norm.cdf(-eps / mu + mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2) - delta

    if gap(0.0) <= 0:
        return 0.0
    hi = 1.0
    while gap(hi) > 0:
        hi *= 2
    return float(brentq(gap, 0.0, hi))


def epsilon_lower_bound(correct: int, guesses: int, beta: float) -> float:
    """Largest ε with P[Binomial(guesses, e^ε/(1+e^ε)) ≥ correct] ≤ β, else 0."""
    if guesses == 0 or binom.sf(correct - 1, guesses, 0.5) > beta:
        return 0.0

    def tail(eps: float) -> float:
        p = 1.0 / (1.0 + np.exp(-eps))
        return binom.sf(correct - 1, guesses, p) - beta

    hi = 1.0
    while tail(hi) < 0 and hi < 64:
        hi *= 2
    return float(brentq(tail, 0.0, hi)) if tail(hi) >= 0 else hi


@dataclass(frozen=True)
class AuditResult:
    epsilon_lower_bound: float
    epsilon_estimate: float
    gdp_mu: float
    best_k: int
    correct: int
    n_canaries: int
    n_joined: int
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


def audit_scores(scores: np.ndarray, joined: np.ndarray, delta: float,
                 beta: float = 0.05) -> AuditResult:
    """Turn canary scores and true membership into the two ε figures."""
    m = len(scores)
    order = np.argsort(-scores)
    ks = sorted({max(1, int(f * m / 2)) for f in K_GRID_FRACS})
    beta_each = (beta - 2 * m * delta) / len(ks)     # δ slack, then Bonferroni over k
    if beta_each <= 0:
        raise ValueError("too many canaries for this δ; lower m or δ")
    best = None
    for k in ks:
        correct = int(joined[order[:k]].sum() + (~joined[order[-k:]]).sum())
        lb = epsilon_lower_bound(correct, 2 * k, beta_each)
        if best is None or lb > best[0]:
            best = (lb, k, correct)

    s_in, s_out = scores[joined], scores[~joined]
    sd = np.sqrt(0.5 * (s_in.var(ddof=1) + s_out.var(ddof=1)))
    mu = float((s_in.mean() - s_out.mean()) / sd) if sd > 0 else float("inf")
    return AuditResult(
        epsilon_lower_bound=best[0], epsilon_estimate=gdp_epsilon(mu, delta), gdp_mu=mu,
        best_k=best[1], correct=best[2], n_canaries=m, n_joined=int(joined.sum()),
        confidence=1 - beta,
    )


def audit_dp_fedavg(ds, cfg, n_canaries: int, rng: np.random.Generator,
                    beta: float = 0.05) -> dict:
    """Train once with canary clients and audit the result. ``cfg`` must enable DP."""
    from fedpriv.fl.trainer import run_federated
    from fedpriv.models import build_model

    model = build_model(cfg.model, ds.n_features, **cfg.model_kwargs)
    canaries = random_canaries(n_canaries, model.n_params, rng)
    joined = rng.random(n_canaries) < 0.5
    res = run_federated(ds, cfg, model=model, canaries=canaries[joined])
    scores = canaries @ (res.theta - res.theta0)
    out = audit_scores(scores, joined, cfg.dp.target_delta, beta).to_dict()
    out.update({"epsilon_theory": res.privacy["epsilon"],
                "noise_multiplier": res.privacy["noise_multiplier"],
                "model_params": model.n_params})
    return out
