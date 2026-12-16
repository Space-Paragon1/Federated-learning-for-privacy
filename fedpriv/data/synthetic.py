"""Synthetic, privacy-safe student records with controllable heterogeneity.

Each client is a school. Heterogeneity across schools is controlled by four
independent knobs so that experiments can isolate their effects:

* ``quantity_skew``   – log-normal spread of school sizes (0 = equal sizes)
* ``label_skew``      – spread of school-level at-risk base rates (0 = identical)
* ``covariate_shift`` – scale of school-level shifts in feature distributions
* ``concept_shift``   – per-school perturbation of the true risk coefficients

The label comes from a logistic model with a non-linear interaction term
(students who are both low-attendance *and* low-scoring are at extra risk),
so higher-capacity models have something to learn beyond a linear fit.

Demographic attributes (``gender``, ``low_income``, ``disability``) are
generated for *subgroup fairness evaluation only*. They are not model
features. ``low_income`` students are concentrated in high-deprivation schools
and have slightly lower engagement features, which mirrors the structural
pattern that makes subgroup fairness non-trivial in real educational data.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from fedpriv.utils import sigmoid

FEATURES = [
    "attendance_rate",
    "avg_quiz_score",
    "assignment_completion",
    "lms_activity",
    "study_hours",
    "prior_gpa",
    "late_submissions",
    "support_requests",
]
SENSITIVE = ["gender", "low_income", "disability"]
LABEL = "at_risk"
CLIENT = "client_id"

# Population-level effect of each standardised feature on the risk logit.
_COEFS = np.array([-0.70, -0.60, -0.50, -0.20, -0.25, -0.55, 0.45, 0.30])


@dataclass(frozen=True)
class SyntheticConfig:
    n_clients: int = 20
    students_per_client: int = 300
    quantity_skew: float = 0.5
    label_skew: float = 0.6
    covariate_shift: float = 1.0
    concept_shift: float = 0.2
    signal: float = 1.0
    noise: float = 0.5
    base_rate: float = 0.27
    seed: int = 42


def _school(rng: np.random.Generator, cid: int, n: int, cfg: SyntheticConfig) -> pd.DataFrame:
    cov = cfg.covariate_shift
    deprivation = rng.uniform()
    low_income = (rng.uniform(size=n) < 0.10 + 0.50 * deprivation).astype(int)
    gender = (rng.uniform(size=n) < 0.5).astype(int)
    disability = (rng.uniform(size=n) < 0.08).astype(int)

    attendance = np.clip(
        rng.beta(7, 2, size=n) + cov * rng.normal(0, 0.06) - 0.04 * low_income, 0, 1
    )
    quiz = np.clip(rng.normal(75, 12, size=n) + cov * rng.normal(0, 6) - 3.0 * low_income, 0, 100)
    assignment = np.clip(rng.beta(6, 2.2, size=n) + rng.normal(0, 0.05, size=n), 0, 1)
    lms = np.clip(
        rng.lognormal(1.2 + cov * rng.normal(0, 0.25) - 0.15 * low_income, 0.5, size=n), 0, 50
    )
    study = np.clip(rng.normal(10, 4, size=n) - 1.5 * low_income, 0, 25)
    gpa = np.clip(rng.normal(3.0, 0.45, size=n) + cov * rng.normal(0, 0.1), 0, 4.0)
    late = np.clip(rng.poisson(1.3 + 0.4 * disability), 0, 12)
    support = np.clip(rng.poisson(0.6 + 0.6 * disability), 0, 10)

    z = np.column_stack([
        (attendance - 0.78) / 0.14,
        (quiz - 75.0) / 12.0,
        (assignment - 0.73) / 0.15,
        (np.log1p(lms) - 1.45) / 0.40,
        (study - 10.0) / 4.0,
        (gpa - 3.0) / 0.45,
        (late - 1.3) / 1.15,
        (support - 0.6) / 0.80,
    ])
    coefs = _COEFS * (1.0 + cfg.concept_shift * rng.normal(size=_COEFS.shape))
    interaction = 0.6 * np.maximum(-z[:, 0], 0) * np.maximum(-z[:, 1], 0)
    school_offset = cfg.label_skew * rng.normal()
    logit_wo_intercept = (
        cfg.signal * (z @ coefs + interaction) + school_offset + rng.normal(0, cfg.noise, size=n)
    )

    return pd.DataFrame({
        CLIENT: cid,
        "attendance_rate": attendance,
        "avg_quiz_score": quiz,
        "assignment_completion": assignment,
        "lms_activity": lms,
        "study_hours": study,
        "prior_gpa": gpa,
        "late_submissions": late,
        "support_requests": support,
        "gender": gender,
        "low_income": low_income,
        "disability": disability,
        "_logit": logit_wo_intercept,
    })


def generate(cfg: SyntheticConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)

    if cfg.quantity_skew > 0:
        sizes = rng.lognormal(0.0, cfg.quantity_skew, size=cfg.n_clients)
        sizes = sizes / sizes.mean() * cfg.students_per_client
    else:
        sizes = np.full(cfg.n_clients, cfg.students_per_client, dtype=float)
    sizes = np.maximum(60, np.round(sizes)).astype(int)

    df = pd.concat([_school(rng, cid, int(n), cfg) for cid, n in enumerate(sizes)],
                   ignore_index=True)

    # One global intercept so that overall prevalence matches base_rate while
    # school-level base rates still vary with label_skew.
    logits = df.pop("_logit").to_numpy()
    intercept = brentq(lambda b: sigmoid(logits + b).mean() - cfg.base_rate, -20, 20)
    df[LABEL] = (rng.uniform(size=len(df)) < sigmoid(logits + intercept)).astype(int)
    return df


def write(cfg: SyntheticConfig, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate(cfg)
    csv_path = out_dir / "students.csv"
    df.to_csv(csv_path, index=False)
    by_school = df.groupby(CLIENT)[LABEL]
    meta = {
        **asdict(cfg),
        "n_rows": len(df),
        "prevalence": float(df[LABEL].mean()),
        "school_sizes": by_school.size().tolist(),
        "school_base_rates": by_school.mean().round(3).tolist(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return csv_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate the synthetic student dataset")
    defaults = SyntheticConfig()
    for name, val in asdict(defaults).items():
        p.add_argument(f"--{name.replace('_', '-')}", type=type(val), default=val)
    p.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    args = p.parse_args(argv)
    cfg = SyntheticConfig(**{k: getattr(args, k) for k in asdict(defaults)})
    path = write(cfg, args.out_dir)
    df = pd.read_csv(path)
    print(f"Saved {path} ({len(df)} students, {df[CLIENT].nunique()} schools, "
          f"prevalence {df[LABEL].mean():.3f})")


if __name__ == "__main__":
    main()
