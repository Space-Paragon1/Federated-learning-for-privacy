"""The OULAD builder on a tiny hand-made extract with the real file layout."""
import json

import numpy as np
import pandas as pd
import pytest

from fedpriv.cli import main
from fedpriv.data import load_dataset
from fedpriv.data.oulad import FEATURES, build


@pytest.fixture
def raw_dir(tmp_path):
    rng = np.random.default_rng(0)
    pres = [("AAA", "2013J"), ("BBB", "2014B"), ("CCC", "2014J")]
    rows, reg, vle, asm, sub = [], [], [], [], []
    sid = 0
    for m, p in pres:
        for k in (1, 2):
            asm.append({"code_module": m, "code_presentation": p, "id_assessment": len(asm),
                        "assessment_type": "TMA", "date": 14 * k, "weight": 10})
        # the real files leave final-exam dates blank ("?")
        asm.append({"code_module": m, "code_presentation": p, "id_assessment": len(asm),
                    "assessment_type": "Exam", "date": np.nan, "weight": 100})
        for _ in range(40):
            sid += 1
            result = rng.choice(["Pass", "Distinction", "Fail", "Withdrawn"])
            rows.append({"code_module": m, "code_presentation": p, "id_student": sid,
                         "gender": rng.choice(["M", "F"]), "region": "X",
                         "highest_education": "A Level", "imd_band": rng.choice(
                             ["0-10%", "20-30%", "50-60%", "90-100%", np.nan]),
                         "age_band": "0-35", "num_of_prev_attempts": int(rng.integers(0, 2)),
                         "studied_credits": 60, "disability": rng.choice(["Y", "N"]),
                         "final_result": result})
            unreg = 10 if sid % 17 == 0 else np.nan          # some leave before the cutoff
            reg.append({"code_module": m, "code_presentation": p, "id_student": sid,
                        "date_registration": -int(rng.integers(5, 60)),
                        "date_unregistration": unreg})
            for d in rng.choice(np.arange(-5, 60), size=8, replace=False):
                vle.append({"code_module": m, "code_presentation": p, "id_student": sid,
                            "id_site": 1, "date": int(d), "sum_click": int(rng.integers(1, 9))})
            for a in asm[-3:-1]:
                if rng.random() < 0.7:
                    score = np.nan if sid % 11 == 0 else float(rng.integers(30, 100))
                    sub.append({"id_assessment": a["id_assessment"], "id_student": sid,
                                "date_submitted": a["date"] + int(rng.integers(-3, 4)),
                                "is_banked": 0, "score": score})
            if rng.random() < 0.2:                       # an exam sat early, date unknown
                sub.append({"id_assessment": asm[-1]["id_assessment"], "id_student": sid,
                            "date_submitted": 20, "is_banked": 0, "score": 50.0})
    for name, data in [("studentInfo", rows), ("studentRegistration", reg),
                       ("studentVle", vle), ("assessments", asm), ("studentAssessment", sub)]:
        pd.DataFrame(data).to_csv(tmp_path / f"{name}.csv", index=False, na_rep="?")
    return tmp_path


def test_build_schema_and_leakage_guard(raw_dir):
    df, meta = build(raw_dir, cutoff_days=28)
    assert meta["features"] == FEATURES
    assert set(FEATURES + ["gender", "low_income", "disability", "at_risk", "client_id"]) \
        <= set(df.columns)
    assert df["client_id"].nunique() == 3 and len(meta["clients"]) == 3
    assert len(df) == 120 - sum(1 for s in range(1, 121) if s % 17 == 0)
    assert not df[FEATURES].isna().any().any()
    assert set(df["at_risk"].unique()) <= {0, 1}


def test_missing_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="studentInfo"):
        build(tmp_path)


def test_cli_build_then_train(raw_dir, tmp_path, capsys):
    out = tmp_path / "oulad"
    main(["oulad", "--raw-dir", str(raw_dir), "--out-dir", str(out)])
    assert "presentations" in capsys.readouterr().out
    assert json.loads((out / "meta.json").read_text())["n_rows"] > 100
    ds = load_dataset(out / "students.csv", seed=0)
    assert ds.feature_names == FEATURES and ds.name == "oulad"
    main(["train", "--data", str(out / "students.csv"), "--rounds", "2",
          "--client-frac", "1.0", "--local-steps", "5"])
    assert "AUROC" in capsys.readouterr().out
