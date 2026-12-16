"""Static figures for the README and report, generated from experiment_results.json.

Style follows a validated, colour-blind-safe categorical order (blue, orange,
aqua, yellow), thin marks, direct labels, recessive axes, and one y-axis per
panel. Every figure function silently skips if its data is absent, so partial
runs (``fedpriv experiment --only ...``) still produce what they can.

Usage::

    python -m fedpriv.viz.figures results/experiment_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 7,
    })


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def _ref_line(ax, y: float, label: str, color: str = TEXT_2, left: bool = False) -> None:
    ax.axhline(y, color=color, lw=1.2, ls="--", zorder=1)
    ax.annotate(label, xy=(0.0 if left else 1.0, y), xycoords=("axes fraction", "data"),
                xytext=(4 if left else -4, 4), textcoords="offset points",
                ha="left" if left else "right", va="bottom", color=TEXT_2, fontsize=9)


def _plain_log_x(ax, ticks) -> None:
    """Log-scaled x axis labelled with the actual values, no 2×10⁰ minor labels."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])


def _spread(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart so neighbouring end labels never overlap."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out.tolist()


# --------------------------------------------------------------------------- figures

def fig_privacy_utility(results: dict, out: Path) -> None:
    sweep = results.get("dp_fedavg_sweep")
    if not sweep:
        return
    eps = np.array([e["privacy"]["epsilon"] for e in sweep])
    order = np.argsort(eps)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    panels = [("auroc", "Test AUROC"), ("worst_f1", "Worst-school F1")]
    for ax, (key, label) in zip(axes, panels):
        y = np.array([e["final"][key] for e in sweep])[order]
        ci = np.array([e["final_ci"].get(key, 0.0) for e in sweep])[order]
        lo, hi = np.clip(y - ci, 0, 1), np.clip(y + ci, 0, 1)   # metrics live in [0, 1]
        ax.fill_between(eps[order], lo, hi, color=SERIES[0], alpha=0.15, lw=0,
                        label=f"95% CI over {sweep[0].get('n_seeds', '?')} seeds")
        ax.plot(eps[order], y, color=SERIES[0], marker="o", label="DP-FedAvg (school-level DP)")
        if "fedavg" in results:
            ref = results["fedavg"]["final"][key]
            # label the line at whichever end the curve is farther from it, so the
            # text never sits on a data point (the AUROC panel's left end is taken)
            left = key != "auroc" and abs(y[0] - ref) > abs(y[-1] - ref)
            _ref_line(ax, ref, "FedAvg, no DP", left=left)
        if key == "auroc" and "centralized" in results:
            _ref_line(ax, results["centralized"]["final"]["auroc"], "Centralized (pooled data)",
                      SERIES[1], left=True)
        refs = [results["fedavg"]["final"][key]] if "fedavg" in results else []
        if key == "auroc" and "centralized" in results:
            refs.append(results["centralized"]["final"]["auroc"])
        lo_y, hi_y = ax.get_ylim()
        if refs:   # room above the reference lines for their labels, below the title
            ax.set_ylim(lo_y, max(hi_y, max(refs) + 0.1 * (hi_y - lo_y)))
        _plain_log_x(ax, np.round(eps[order], 1))
        ax.set_xlabel("privacy budget ε (log scale, δ = 1e-5)")
        ax.set_title(label)
    axes[1].legend(loc="lower right")
    _save(fig, out / "privacy_utility.png")


def fig_convergence(results: dict, out: Path) -> None:
    if "fedavg" not in results:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    runs = [("FedAvg, no DP", results["fedavg"])]
    sweep = sorted(results.get("dp_fedavg_sweep", []), key=lambda e: -e["privacy"]["epsilon"])
    if sweep:
        picks = [sweep[0], sweep[len(sweep) // 2], sweep[-1]]
        runs += [(f"DP ε = {e['privacy']['epsilon']:.1f}", e) for e in picks]
    ends = []
    for i, (label, entry) in enumerate(runs):
        pr = entry["per_round"]
        x = [r["round"] for r in pr]
        y = [r["auroc"] for r in pr]
        ax.plot(x, y, color=SERIES[i], label=label)
        ends.append((x[-1], y[-1], label))
    lo, hi = ax.get_ylim()
    ys = _spread([e[1] for e in ends], 0.045 * (hi - lo))
    for (x_end, y_end, label), y_lab in zip(ends, ys):
        ax.annotate(label, xy=(x_end, y_end), xytext=(x_end * 1.03 + 0.3, y_lab),
                    textcoords="data", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("communication round")
    ax.set_ylabel("test AUROC (seed-averaged)")
    ax.set_title("Convergence with and without school-level DP")
    last = max(r["round"] for r in results["fedavg"]["per_round"])
    ax.set_xticks([t for t in ax.get_xticks() if 1 <= t <= last])
    ax.set_xlim(0.5, last * 1.35)
    _save(fig, out / "convergence.png")


def fig_school_fairness(results: dict, out: Path) -> None:
    pers = results.get("personalization")
    if not pers or not pers.get("per_client"):
        return
    rows = sorted(pers["per_client"], key=lambda r: r["global_f1"])
    y = np.arange(len(rows))
    g = np.array([r["global_f1"] for r in rows])
    p = np.array([r["personal_f1"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(rows) + 1.2))
    ax.hlines(y, g, p, color=GRID, lw=2, zorder=1)
    ax.scatter(g, y, color=SERIES[0], s=36, zorder=2, label="global model")
    ax.scatter(p, y, color=SERIES[1], s=36, zorder=3,
               label=f"after {int(pers['fine_tune_steps'])} local fine-tuning steps")
    ax.set_yticks(y)
    ax.set_yticklabels([f"school {r['client_id']}" for r in rows], fontsize=8)
    ax.set_xlabel("test F1 at the federated threshold")
    ax.set_title("Per-school F1: global vs personalised")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    _save(fig, out / "school_fairness.png")


def fig_leakage(results: dict, out: Path) -> None:
    rows = results.get("gradient_leakage")
    if not rows:
        return
    one_step = [r for r in rows if r.get("local_steps", 1) == 1]
    by_batch = [r for r in one_step if r["noise_std"] == 0]
    by_noise = [r for r in one_step if r["batch_size"] == 1]
    by_steps = {b: sorted((r for r in rows if r["noise_std"] == 0 and r["batch_size"] == b),
                          key=lambda r: r["local_steps"])
                for b in sorted({r["batch_size"] for r in rows if r.get("local_steps", 1) > 1})}
    n_panels = 3 if by_steps else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 3.6), sharey=True)
    for ax, data, key, xlabel, title in [
        (axes[0], by_batch, "batch_size", "records behind one upload (batch size, log scale)",
         "Larger batches blur the reconstruction"),
        (axes[1], by_noise, "noise_std", "client-side noise std on the update (log scale)",
         "Client-side noise destroys it"),
    ]:
        data = sorted(data, key=lambda r: r[key])
        xs = [r[key] if r[key] > 0 else 1e-4 for r in data]
        ax.plot(xs, [r["frac_recovered"] for r in data], color=SERIES[0], marker="o",
                label="records recovered (cosine ≥ 0.95)")
        ax.plot(xs, [r["mean_best_cosine"] for r in data], color=SERIES[1], marker="s",
                label="mean best-match cosine")
        _plain_log_x(ax, xs)
        if key == "noise_std":
            ax.set_xticklabels(["0" if r[key] == 0 else f"{r[key]:g}" for r in data])
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(-0.1, 1.05)
    if by_steps:
        ax = axes[2]
        for i, (bsz, data) in enumerate(by_steps.items()):
            xs = [r["local_steps"] for r in data]
            ax.plot(xs, [r["frac_recovered"] for r in data], color=SERIES[2 + i], marker="o",
                    label=f"batch {bsz}: records recovered")
        _plain_log_x(ax, sorted({r["local_steps"] for d in by_steps.values() for r in d}))
        ax.set_xlabel("local steps before upload (log scale)")
        ax.set_title("More local steps do not hide one record")
        ax.legend(loc="center right")
    axes[0].legend(loc="upper right")
    _save(fig, out / "gradient_leakage.png")


def fig_compression(results: dict, out: Path) -> None:
    sweep = results.get("compression_sweep")
    if not sweep or "fedavg" not in results:
        return
    pts = [("float64", results["fedavg"])] + \
          [(f"{e['config']['compression']['bits']}-bit", e) for e in sweep]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xs = [e["system"]["total_upload_bytes"] / 1024 for _, e in pts]
    ys = [e["final"]["auroc"] for _, e in pts]
    ax.plot(xs, ys, color=SERIES[0], marker="o", ls="none")
    for (label, _), x, y in zip(pts, xs, ys):
        ax.annotate(label, xy=(x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                    color=TEXT, fontsize=9)
    _plain_log_x(ax, [round(x, 2) for x in xs])
    ax.set_xlabel("total client upload, KiB (log scale)")
    ax.set_ylabel("test AUROC")
    ax.set_title("QSGD compression: AUROC vs bytes uploaded")
    lo = min(ys)
    ax.set_ylim(lo - 0.02, max(ys) + 0.02)
    _save(fig, out / "compression.png")


def fig_robustness(results: dict, out: Path) -> None:
    matrix = results.get("byzantine_matrix")
    if not matrix:
        return
    attacks = list(matrix["attacks"])
    aggs = list(matrix["aggregators"])
    vals = np.array([[matrix["auroc"][a][g] for g in aggs] for a in attacks])
    fig, ax = plt.subplots(figsize=(1.2 * len(aggs) + 2.5, 0.55 * len(attacks) + 1.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(vals, cmap=cmap, vmin=0.5, vmax=max(0.85, float(np.nanmax(vals))),
                   aspect="auto")
    for i in range(len(attacks)):
        for j in range(len(aggs)):
            v = vals[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.72 else TEXT)
    ax.set_xticks(range(len(aggs)))
    ax.set_xticklabels([a.replace("_", "\n") for a in aggs], fontsize=9)
    ax.set_yticks(range(len(attacks)))
    ax.set_yticklabels([a.replace("_", " ") for a in attacks], fontsize=9)
    ax.grid(False)
    ax.set_title(f"Test AUROC with {matrix['n_malicious']} of {matrix['n_clients']} schools "
                 "malicious")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="AUROC")
    _save(fig, out / "byzantine_robustness.png")


def fig_privacy_audit(results: dict, out: Path) -> None:
    audit = results.get("privacy_audit")
    if not audit:
        return
    rows = sorted(audit["rows"], key=lambda r: r["epsilon_theory"])
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1.6))
    y = np.arange(len(rows))
    lb = [r["epsilon_lower_bound"] for r in rows]
    est = [r["epsilon_estimate"] for r in rows]
    theory = [r["epsilon_theory"] for r in rows]
    ax.hlines(y, lb, theory, color=GRID, lw=3, zorder=1)
    ax.scatter(lb, y, color=SERIES[1], s=50, zorder=3, label="95% lower bound (Steinke et al.)")
    ax.scatter(est, y, color=SERIES[0], s=50, zorder=3, label="one-run estimate (Andrew et al.)")
    ax.scatter(theory, y, facecolor="white", edgecolor=TEXT_2, s=50, lw=1.5, zorder=3,
               label="accountant upper bound")
    ax.set_yticks(y)
    ax.set_yticklabels([f"DP-FedAvg at ε = {t:.0f}" for t in theory], fontsize=9)
    ax.set_xlabel("ε  (δ = 1e-5)")
    ax.set_title(f"Privacy audit with {audit['rows'][0]['n_canaries']} canary schools, "
                 "one training run each")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.4 + 0.55)
    ax.legend(loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    _save(fig, out / "privacy_audit.png")


def fig_lira(results: dict, out: Path) -> None:
    lira = results.get("lira")
    if not lira:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, row in enumerate(lira["rows"][:4]):
        fpr, tpr = np.array(row["roc_fpr"]), np.array(row["roc_tpr"])
        ax.plot(np.maximum(fpr, 1e-4), np.maximum(tpr, 1e-4), color=SERIES[i], lw=1.8,
                label=f"{row['label']}  (AUC {row['auc']:.2f}, TPR@1% {row['tpr_at_fpr1']:.3f})")
    ax.plot([1e-4, 1], [1e-4, 1], color=TEXT_2, lw=1, ls="--")
    ax.annotate("chance", xy=(0.2, 0.2), xytext=(4, -12), textcoords="offset points",
                color=TEXT_2, fontsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.001, 0.01, 0.1, 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(1e-3, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("LiRA membership inference on the global model")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    _save(fig, out / "lira_roc.png")


def fig_heterogeneity(results: dict, out: Path) -> None:
    het = results.get("heterogeneity")
    if not het:
        return
    shifts = np.array(het["concept_shift"], dtype=float)
    algos = list(het["algorithms"].items())
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    width = 0.06 * (shifts.max() - shifts.min() if len(shifts) > 1 else 1.0)
    ends = []
    for i, (name, row) in enumerate(algos):
        x = shifts + (i - (len(algos) - 1) / 2) * width / 2
        y = 1e3 * np.array(row["excess_loss"])
        ci = 1e3 * np.array(row.get("excess_loss_ci", np.zeros_like(y)))
        ax.errorbar(x, y, yerr=ci, color=SERIES[i % len(SERIES)], marker="o", ms=5,
                    capsize=2, elinewidth=1, label=name)
        ends.append((x[-1], y[-1], name))
    ax.set_ylim(bottom=-0.5)
    lo, hi = ax.get_ylim()
    for (x_end, y_end, name), ly in zip(ends, _spread([e[1] for e in ends], 0.055 * (hi - lo))):
        ax.annotate(name, xy=(x_end, y_end), xytext=(shifts.max() + 2.2 * width, ly),
                    textcoords="data", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(shifts.min() - 2 * width, shifts.max() + 9 * width)
    ax.set_xticks(shifts)
    ax.set_xlabel("concept shift between schools (std of per-school coefficient noise)")
    ax.set_ylabel("excess training loss  (×10⁻³)")
    ax.set_title("Client drift: distance from the pooled optimum (95% CI over seeds)")
    _save(fig, out / "heterogeneity.png")


def fig_fairness_dp(results: dict, out: Path) -> None:
    sweep = results.get("dp_fedavg_sweep")
    base = results.get("fedavg", {})
    if not sweep or not sweep[0].get("subgroups") or not base.get("subgroups"):
        return
    sweep = sorted(sweep, key=lambda e: -e["privacy"]["epsilon"])
    entries = [("no DP", base)] + [(f"ε={e['privacy']['epsilon']:.3g}", e) for e in sweep]
    attrs = list(base["subgroups"])
    names = {"gender": "Gender", "low_income": "Low income", "disability": "Disability"}
    fig, axes = plt.subplots(1, len(attrs), figsize=(9.5, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(entries))
    for ax, attr in zip(axes, attrs):
        y = [e["subgroups"][attr]["equal_opportunity_gap"] for _, e in entries]
        ci = [(e.get("subgroups_ci") or {}).get(attr, {}).get("equal_opportunity_gap", 0.0)
              for _, e in entries]
        colors = [TEXT_2] + [SERIES[0]] * (len(entries) - 1)
        for xi, yi, ci_i, c in zip(x, y, ci, colors):
            ax.errorbar(xi, yi, yerr=ci_i, color=c, marker="o", ms=6, capsize=3, elinewidth=1.2)
        ax.axhline(0, color=GRID, lw=1)
        ax.set_xticks(x, [lbl for lbl, _ in entries], rotation=45, ha="right", fontsize=8)
        ax.set_title(names.get(attr, attr), fontsize=10)
    axes[0].set_ylabel("equal-opportunity gap |ΔTPR|")
    fig.suptitle("Subgroup gaps under school-level DP (95% CI over seeds)", x=0.02, ha="left",
                 fontweight="bold", fontsize=11)
    _save(fig, out / "fairness_under_dp.png")


def fig_dp_ftrl(results: dict, out: Path) -> None:
    """AUROC vs ε for the three DP mechanisms, one panel per server step."""
    ftrl = results.get("dp_ftrl")
    if not ftrl:
        return
    eps = np.array(ftrl["epsilons"], dtype=float)
    order = np.argsort(eps)
    names = {"poisson": "DP-FedAvg, random sampling", "cyclic": "DP-FedAvg, fixed rota",
             "tree": "DP-FTRL, fixed rota"}
    colors = {"poisson": SERIES[0], "cyclic": SERIES[1], "tree": SERIES[2]}
    servers = list(ftrl["servers"])
    fig, axes = plt.subplots(1, len(servers), figsize=(4.0 * len(servers), 3.9),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, server in zip(axes, servers):
        res = ftrl["servers"][server]
        for mech in ("poisson", "cyclic", "tree"):
            y = np.array(res[mech]["auroc"])[order]
            ci = np.array(res[mech]["auroc_ci"])[order]
            ax.fill_between(eps[order], np.clip(y - ci, 0, 1), np.clip(y + ci, 0, 1),
                            color=colors[mech], alpha=0.07, lw=0)
            ax.plot(eps[order], y, color=colors[mech], marker="o", ms=5, label=names[mech])
        _ref_line(ax, res["no_dp"]["auroc"], "no DP")
        _plain_log_x(ax, np.round(eps[order], 1))
        ax.set_xlabel("privacy budget ε (log scale)")
        ax.set_title(server)
    axes[0].set_ylabel("test AUROC")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(max(lo, 0.45), hi + 0.04 * (hi - lo))
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(matplotlib.patches.Patch(color=TEXT_2, alpha=0.15, lw=0))
    labels.append(f"95% CI over {len(results.get('meta', {}).get('seeds', [])) or 'the'} seeds")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    _save(fig, out / "dp_ftrl.png")


FIGURES = [fig_privacy_utility, fig_convergence, fig_school_fairness, fig_leakage,
           fig_compression, fig_robustness, fig_privacy_audit, fig_lira, fig_heterogeneity,
           fig_fairness_dp, fig_dp_ftrl]


def generate_all(results: dict, out_dir: Path) -> None:
    _style()
    out_dir = Path(out_dir)
    for fn in FIGURES:
        fn(results, out_dir)


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/experiment_results.json")
    generate_all(json.loads(path.read_text()), path.parent / "figures")
