"""Open University Learning Analytics Dataset (OULAD) → federated student table.

OULAD (Kuzilek, Hlosta & Zdrahal, *Scientific Data* 2017; CC BY 4.0) covers
32,593 students across 7 modules and 22 course presentations. Each
presentation is treated as one client, a natural federated split: different
cohorts, course designs and assessment schedules.

The task is the same early-warning question as the synthetic data: using only
what is known **``cutoff_days`` days into the course**, predict whether a
student will withdraw or fail (``final_result`` ∈ {Withdrawn, Fail}). Students
who already unregistered before the cutoff are dropped, because flagging them
would be trivial and useless.

This module does not download anything. Get the archive from the UCI
Machine Learning Repository (dataset 349,
https://archive.ics.uci.edu/dataset/349), unzip it, then run::

    fedpriv oulad --raw-dir path/to/unzipped --out-dir data/oulad
    fedpriv train --data data/oulad/students.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedpriv.data.synthetic import CLIENT, LABEL

REQUIRED = ("studentInfo.csv", "studentRegistration.csv", "studentVle.csv",
            "studentAssessment.csv", "assessments.csv")
FEATURES = [
    "clicks_log", "active_days", "click_trend", "early_score", "early_submitted",
    "late_submissions", "registration_lead", "prev_attempts", "studied_credits",
]
LOW_INCOME_BANDS = {"0-10%", "10-20", "10-20%", "20-30%"}
KEY = ["code_module", "code_presentation", "id_student"]


def _read(raw_dir: Path, name: str, **kw) -> pd.DataFrame:
    path = raw_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see the fedpriv.data.oulad docstring")
    # OULAD writes missing values as "?" (exam dates, scores, unregistration dates).
    return pd.read_csv(path, na_values=["?"], **kw)


def build(raw_dir: Path | str, cutoff_days: int = 28) -> tuple[pd.DataFrame, dict]:
    """Return (student table, metadata) from the unzipped OULAD CSVs."""
    raw_dir = Path(raw_dir)
    info = _read(raw_dir, "studentInfo.csv")
    reg = _read(raw_dir, "studentRegistration.csv")
    vle = _read(raw_dir, "studentVle.csv", usecols=[*KEY, "date", "sum_click"])
    sub = _read(raw_dir, "studentAssessment.csv")
    asm = _read(raw_dir, "assessments.csv")

    df = info.merge(reg, on=KEY, how="left")
    unreg = pd.to_numeric(df["date_unregistration"], errors="coerce")
    df = df[~(unreg <= cutoff_days)].copy()          # still enrolled at the cutoff

    early = vle[vle["date"] <= cutoff_days]
    clicks = early.groupby(KEY)["sum_click"].sum().rename("clicks")
    days = early.groupby(KEY)["date"].nunique().rename("active_days")
    half = cutoff_days / 2
    late_clicks = early[early["date"] > half].groupby(KEY)["sum_click"].sum()
    first_clicks = early[early["date"] <= half].groupby(KEY)["sum_click"].sum()
    trend = (np.log1p(late_clicks).sub(np.log1p(first_clicks), fill_value=0.0)
             .rename("click_trend"))

    sub = sub.merge(asm[["id_assessment", "code_module", "code_presentation", "date"]],
                    on="id_assessment", how="left")
    sub = sub[sub["date_submitted"] <= cutoff_days]
    sub["late"] = (sub["date_submitted"] > sub["date"]).astype(float)
    sub["score"] = pd.to_numeric(sub["score"], errors="coerce")
    g = sub.groupby(KEY)
    scores = g["score"].mean().rename("early_score")
    n_sub = g.size().rename("early_submitted")
    late = g["late"].sum().rename("late_submissions")

    for s in (clicks, days, trend, scores, n_sub, late):
        df = df.merge(s, left_on=KEY, right_index=True, how="left")
    out = pd.DataFrame({
        "clicks_log": np.log1p(df["clicks"].fillna(0.0)),
        "active_days": df["active_days"].fillna(0.0),
        "click_trend": df["click_trend"].fillna(0.0),
        # No early assessment is common; impute the cohort median and let the
        # count feature carry the "nothing submitted" signal.
        "early_score": df["early_score"].fillna(df["early_score"].median()),
        "early_submitted": df["early_submitted"].fillna(0.0),
        "late_submissions": df["late_submissions"].fillna(0.0),
        "registration_lead": -pd.to_numeric(df["date_registration"], errors="coerce")
        .fillna(0.0),
        "prev_attempts": df["num_of_prev_attempts"].astype(float),
        "studied_credits": df["studied_credits"].astype(float),
        "gender": (df["gender"] == "F").astype(int),
        "low_income": df["imd_band"].isin(LOW_INCOME_BANDS).astype(int),
        "disability": (df["disability"] == "Y").astype(int),
        LABEL: df["final_result"].isin(["Withdrawn", "Fail"]).astype(int),
    })
    presentations = sorted((df["code_module"] + "-" + df["code_presentation"]).unique())
    index = {p: i for i, p in enumerate(presentations)}
    out[CLIENT] = (df["code_module"] + "-" + df["code_presentation"]).map(index).to_numpy()
    out = out.reset_index(drop=True)
    meta = {
        "source": "OULAD (Kuzilek et al. 2017), CC BY 4.0",
        "features": FEATURES,
        "cutoff_days": cutoff_days,
        "clients": presentations,
        "n_rows": len(out),
        "prevalence": float(out[LABEL].mean()),
        "client_sizes": out.groupby(CLIENT).size().tolist(),
    }
    return out, meta


def write(raw_dir: Path | str, out_dir: Path | str, cutoff_days: int = 28) -> Path:
    df, meta = build(raw_dir, cutoff_days)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "students.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir / "students.csv"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="fedpriv oulad",
                                description="Build the federated OULAD early-warning table")
    p.add_argument("--raw-dir", type=Path, required=True, help="folder with the OULAD CSVs")
    p.add_argument("--out-dir", type=Path, default=Path("data/oulad"))
    p.add_argument("--cutoff-days", type=int, default=28)
    args = p.parse_args(argv)
    path = write(args.raw_dir, args.out_dir, args.cutoff_days)
    meta = json.loads((args.out_dir / "meta.json").read_text())
    print(f"Saved {path}: {meta['n_rows']} students, {len(meta['clients'])} presentations, "
          f"prevalence {meta['prevalence']:.3f}")
