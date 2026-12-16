"""Static results dashboard (GitHub Pages) built from ``experiment_results.json``.

    python -m fedpriv.viz.dashboard docs/results/experiment_results.json docs/index.html

The page is a single self-contained HTML file: the results it needs are
inlined as JSON, and the privacy-budget explorer runs the same exact RDP
accountant as ``fedpriv.privacy.accountant``, ported to JavaScript (a test
checks the two agree).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("dashboard.html")
NAMES = {
    "none": "no attack", "sign_flip": "sign flip", "gaussian": "Gaussian noise",
    "scaling": "model replacement", "label_flip": "label flip", "alie": "ALIE", "ipm": "IPM",
    "fedavg": "FedAvg", "coord_median": "median", "trimmed_mean": "trimmed mean",
    "krum": "Krum", "multi_krum": "Multi-Krum", "norm_bounded": "norm bound",
}


def extract(res: dict) -> dict:
    """The subset of the results the page needs."""
    sweep = res["dp_fedavg_sweep"]
    cfg = sweep[0]["config"]
    n_clients = res["fedavg"]["system"]["avg_clients_per_round"] / cfg["client_frac"]
    byz = res["byzantine_matrix"]
    robust = [a for a in byz["aggregators"] if a != "fedavg"]
    return {
        "meta": {k: res["meta"][k] for k in ("fedpriv_version", "git_revision")},
        "reference": {"n_clients": round(n_clients), "k": round(cfg["client_frac"] * n_clients),
                      "rounds": cfg["rounds"], "delta": sweep[0]["privacy"]["delta"]},
        "sweep": [{"eps": e["privacy"]["epsilon"], "sigma": e["privacy"]["noise_multiplier"],
                   "auroc": e["final"]["auroc"], "ci": e["final_ci"]["auroc"],
                   "f1": e["final"]["f1"]} for e in sweep],
        "tiles": {
            "fedavg_auroc": res["fedavg"]["final"]["auroc"],
            "central_auroc": res["centralized"]["final"]["auroc"],
            "eps4_auroc": min(sweep, key=lambda e: abs(e["privacy"]["epsilon"] - 4))
            ["final"]["auroc"],
            "lira_max_tpr": max(r["tpr_at_fpr1"] for r in res["lira"]["rows"]),
            "scaling_fedavg": byz["auroc"]["scaling"]["fedavg"],
            "scaling_robust": min(byz["auroc"]["scaling"][a] for a in robust),
        },
        "audit": [{k: r[k] for k in ("epsilon_theory", "epsilon_estimate", "epsilon_lower_bound")}
                  for r in res["privacy_audit"]["rows"]],
        "byzantine": {k: byz[k] for k in ("attacks", "aggregators", "auroc")},
        "names": NAMES,
    }


def build(results: dict, out: Path) -> Path:
    data = json.dumps(extract(results), separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    src = Path(argv[0] if argv else "docs/results/experiment_results.json")
    out = Path(argv[1] if len(argv) > 1 else "docs/index.html")
    print(f"wrote {build(json.loads(src.read_text()), out)}")


if __name__ == "__main__":
    main()
