from __future__ import annotations

import json
from pathlib import Path

import pytest

from fedpriv.cli import main
from fedpriv.config import from_dict, load_config, set_dotted
from fedpriv.fl.trainer import FLConfig

CONFIGS = sorted(Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_shipped_config_loads(path):
    cfg = load_config(path)
    assert isinstance(cfg, FLConfig)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="noise_multipler"):
        from_dict(FLConfig, {"dp": {"noise_multipler": 1.0}})


def test_set_dotted_coerces_types():
    cfg = FLConfig()
    set_dotted(cfg, "dp.noise_multiplier", "2")
    set_dotted(cfg, "local.batch_size", "null")
    set_dotted(cfg, "dp.enabled", "true")
    assert cfg.dp.noise_multiplier == 2.0 and isinstance(cfg.dp.noise_multiplier, float)
    assert cfg.local.batch_size is None and cfg.dp.enabled is True
    with pytest.raises(ValueError):
        set_dotted(cfg, "dp.bogus", 1)


def test_cli_train_writes_results(tmp_path, small_df, capsys):
    csv = tmp_path / "students.csv"
    small_df.to_csv(csv, index=False)
    out = tmp_path / "run.json"
    main(["train", "--data", str(csv), "--rounds", "2", "--target-epsilon", "5",
          "--set", "local.steps=20", "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["privacy"]["epsilon"] <= 5.0
    assert result["config"]["local"]["steps"] == 20
    assert "school-level DP" in capsys.readouterr().out


def test_cli_privacy_calculator(capsys):
    main(["privacy", "--sigma", "1.1", "--q", "0.5", "--rounds", "30"])
    assert "ε = 18.48" in capsys.readouterr().out
    main(["privacy", "--target-epsilon", "4"])
    assert "noise multiplier" in capsys.readouterr().out
