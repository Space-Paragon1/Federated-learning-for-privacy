"""README tables generated from ``experiment_results.json``.

    python -m fedpriv.viz.tables docs/results/experiment_results.json README.md

Each table lives between ``<!-- table:NAME -->`` and ``<!-- /table:NAME -->``
markers. ``NAME`` is a table from ``TABLES``, or ``SOURCE_NAME`` for a
second results set: ``oulad_headline`` renders the headline table from
``docs/results/oulad/experiment_results.json``. Only those blocks are rewritten, so the prose around them stays
hand-written while every number comes from the results file. A test fails
if the README and the committed results disagree.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path


def _pm(mean: float, ci: float | None) -> str:
    return f"{mean:.3f} ± {ci:.3f}" if ci is not None else f"{mean:.3f}"


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join([_row(header), _row(["---"] * len(header)), *map(_row, rows)])


def _eps(x: float) -> str:
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def headline(res: dict) -> str:
    rows = []

    def add(label: str, e: dict, worst: bool = True) -> None:
        f, ci = e["final"], e["final_ci"]
        rows.append([label, _pm(f["auroc"], ci["auroc"]), _pm(f["f1"], ci["f1"]),
                     _pm(f["worst_f1"], ci["worst_f1"]) if worst else "—"])

    add("Centralized (pooled data, no privacy)", res["centralized"], worst=False)
    add("FedAvg", res["fedavg"])
    for e in sorted(res.get("dp_fedavg_sweep", []), key=lambda e: -e["privacy"]["epsilon"]):
        if e["privacy"]["epsilon"] >= 0.95:
            add(f"DP-FedAvg, ε = {_eps(e['privacy']['epsilon'])}", e)
    base = res["fedavg"]["system"]["total_upload_bytes"]
    for e in res.get("compression_sweep", []):
        if e["config"]["compression"]["bits"] == 2:
            saving = 1 - e["system"]["total_upload_bytes"] / base
            add(f"QSGD 2-bit updates ({saving:.0%} less upload)", e)
    return _table(["Setting", "Test AUROC", "F1", "Worst-school F1"], rows)


def lira(res: dict) -> str:
    rows = []
    for r in res["lira"]["rows"]:
        eps = ("—" if r.get("epsilon_school") is None and r.get("epsilon_student") is None
               else f"{r['epsilon_student']:.1f} (per student)" if r.get("epsilon_student")
               else f"{r['epsilon_school']:.1f} (per school)")
        rows.append([r["label"], f"{r['auc']:.3f}", f"{r['tpr_at_fpr1']:.3f}",
                     f"{r['target_auroc']:.3f}", eps])
    return _table(["Global model", "Attack AUC", "TPR at 1% FPR", "Model AUROC", "ε"], rows)


def audit(res: dict) -> str:
    rows = [[f"{r['epsilon_theory']:.0f}", f"{r['epsilon_estimate']:.2f}",
             f"{r['epsilon_lower_bound']:.2f}"] for r in res["privacy_audit"]["rows"]]
    return _table(["Accountant ε", "One-run estimate", "95% lower bound"], rows)


def drift(res: dict) -> str:
    het = res["heterogeneity"]
    shifts = het["concept_shift"]
    header = ["Algorithm", *[f"shift {s:g}" for s in shifts], f"AUROC at shift {shifts[-1]:g}"]
    rows = [[name, *[f"{1e3 * v:.2f}" for v in r["excess_loss"]],
             _pm(r["auroc"][-1], r["auroc_ci"][-1])]
            for name, r in het["algorithms"].items()]
    return _table(header, rows)


def fairness(res: dict) -> str:
    rows = []
    for r in res["fairness"]["rows"]:
        eo = r["eo_gap"]
        rows.append([r["label"], f"{r['auroc']:.3f}", f"{r['worst_f1']:.3f}",
                     f"{r['std_f1']:.3f}",
                     " / ".join(f"{eo[a]:.3f}" for a in ("gender", "low_income", "disability")
                                if a in eo)])
    return _table(["Setting", "AUROC", "Worst-school F1", "School F1 std",
                   "EO gap: gender / low income / disability"], rows)


MECHANISM_NAMES = {"poisson": "DP-FedAvg, random sampling", "cyclic": "DP-FedAvg, fixed rota",
                   "tree": "DP-FTRL, fixed rota"}


def dp_ftrl(res: dict) -> str:
    """Test AUROC per server step × mechanism × ε; the best mechanism per cell is bold."""
    ftrl = res["dp_ftrl"]
    shown = [e for e in (8.0, 4.0, 2.0, 1.0) if e in ftrl["epsilons"]]
    cols = [ftrl["epsilons"].index(e) for e in shown]
    rows = []
    for server, out in ftrl["servers"].items():
        best = {i: max(out[m]["auroc"][i] for m in MECHANISM_NAMES) for i in cols}
        for k, mech in enumerate(MECHANISM_NAMES):
            cells = []
            for i in cols:
                cell = _pm(out[mech]["auroc"][i], out[mech]["auroc_ci"][i])
                cells.append(f"**{cell}**" if out[mech]["auroc"][i] == best[i] else cell)
            label = f"{server}<br><sub>no DP: {out['no_dp']['auroc']:.3f}</sub>" if k == 0 else ""
            rows.append([label, MECHANISM_NAMES[mech], *cells])
    return _table(["Server step", "Mechanism", *[f"ε = {_eps(e)}" for e in shown]], rows)


def dp_ftrl_noise(res: dict) -> str:
    """Why the ranking flips: exact noise per mechanism, and measured model error."""
    ex = res["dp_ftrl"]["explain"]
    servers = list(res["dp_ftrl"]["servers"])
    short = ["FedAdam" if "FedAdam" in s else s[s.find("(") + 1:s.rfind(")")] for s in servers]
    rows = [[MECHANISM_NAMES[r["mechanism"]], f"{r['noise_multiplier']:.2f}",
             f"{r['running_std_mean']:.2f}", f"{r['step_std_mean']:.2f}",
             " / ".join(f"{r['model_error'][s]:.2f}" for s in servers),
             " / ".join(f"{r['weight_angle_deg'][s]:.0f}°" for s in servers)]
            for r in ex["rows"]]
    return _table(["Mechanism", "σ", "Noise on the running sum", "Noise per step",
                   "Distance from the noise-free model: " + " / ".join(short),
                   "Angle between the weights: " + " / ".join(short)], rows)


TABLES: dict[str, Callable[[dict], str]] = {
    "headline": headline, "lira": lira, "audit": audit, "drift": drift, "fairness": fairness,
    "dp_ftrl": dp_ftrl, "dp_ftrl_noise": dp_ftrl_noise,
}


def render(results: dict, text: str, sources: dict[str, dict] | None = None) -> str:
    """Rewrite every marked table block in ``text``.

    ``sources`` maps a prefix to another results set, so ``oulad_fairness``
    is the fairness table of ``sources["oulad"]``.
    """
    sources = sources or {}

    def sub(m: re.Match) -> str:
        name = m.group(1)
        prefix, _, table = name.partition("_")
        if prefix in sources and table in TABLES:
            body = TABLES[table](sources[prefix])
        elif name in TABLES:
            body = TABLES[name](results)
        else:
            raise KeyError(f"unknown table '{name}'")
        return f"<!-- table:{name} -->\n\n{body}\n\n<!-- /table:{name} -->"

    return re.sub(r"<!-- table:(\w+) -->.*?<!-- /table:\1 -->", sub, text, flags=re.S)


def load_sources(results_path: Path) -> dict[str, dict]:
    """Every ``<dir>/experiment_results.json`` beside the main results, by ``<dir>``."""
    return {d.name: json.loads((d / "experiment_results.json").read_text())
            for d in sorted(results_path.parent.iterdir())
            if (d / "experiment_results.json").is_file()}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    results_path = Path(argv[0] if argv else "docs/results/experiment_results.json")
    readme = Path(argv[1] if len(argv) > 1 else "README.md")
    new = render(json.loads(results_path.read_text()), readme.read_text(),
                 load_sources(results_path))
    readme.write_text(new)
    print(f"updated tables in {readme}")


if __name__ == "__main__":
    main()
