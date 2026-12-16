"""Multi-seed experiment suite.

Every configuration is run over several seeds (each seed re-splits every
school's data and re-initialises training), and results are reported as
mean ± 95% confidence-interval half-width. Results go to
``results/experiment_results.json`` and figures to ``results/figures/``.

Usage::

    fedpriv experiment                 # full suite, 5 seeds
    fedpriv experiment --quick         # 2 seeds, smaller sweeps (CI smoke test)
    fedpriv experiment --only fedavg dp_sweep
"""
from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fedpriv.attacks.gradient_inversion import leakage_sweep
from fedpriv.attacks.membership_inference import loss_threshold_attack
from fedpriv.data.dataset import FederatedDataset, load_dataset
from fedpriv.experiments.centralized import run_centralized
from fedpriv.fl.trainer import FLConfig, run_federated
from fedpriv.metrics.personalization import evaluate_personalization
from fedpriv.metrics.stats import average_rounds, mean_ci, summarize_dicts
from fedpriv.utils import dump_json, run_metadata


@dataclass
class Context:
    seeds: list[int]
    rounds: int
    quick: bool
    data: Path | None
    results: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)

    def dataset(self, seed: int) -> FederatedDataset:
        if seed not in self._cache:
            self._cache[seed] = load_dataset(self.data, seed=seed)
        return self._cache[seed]

    def config(self, seed: int, **overrides) -> FLConfig:
        cfg = FLConfig(rounds=self.rounds, seed=seed)
        for key, value in overrides.items():
            obj = cfg
            *parents, leaf = key.split("__")
            for p in parents:
                obj = getattr(obj, p)
            setattr(obj, leaf, copy.deepcopy(value))
        return cfg


def _mia(model, theta, ds: FederatedDataset, seed: int) -> dict:
    x_in, y_in = ds.pooled("train")
    x_out, y_out = ds.pooled("test")
    rng = np.random.default_rng(seed + 999)
    return loss_threshold_attack(model, theta, x_in, y_in, x_out, y_out, rng).to_dict()


def _aggregate_subgroups(tables: list[dict]) -> tuple[dict, dict]:
    tables = [t or {} for t in tables]
    means, cis = {}, {}
    for attr in tables[0]:
        means[attr], cis[attr] = summarize_dicts([t[attr] for t in tables if attr in t])
    return means, cis


def _aggregate_runs(runs: list[dict]) -> dict:
    finals = [r["final"] for r in runs]
    means, cis = summarize_dicts(finals)
    sub_means, sub_cis = _aggregate_subgroups([r.get("subgroups") for r in runs])
    out = {
        "config": runs[0]["config"],
        "n_seeds": len(runs),
        "final": means,
        "final_ci": cis,
        "per_round": average_rounds([r["per_round"] for r in runs]),
        "privacy": runs[0]["privacy"],
        "system": {**runs[0]["system"],
                   **summarize_dicts([{k: v for k, v in r["system"].items()
                                       if not isinstance(v, list)} for r in runs])[0]},
        "subgroups": sub_means,
        "subgroups_ci": sub_cis,
    }
    if all("personalized" in r for r in runs):
        out["personalized"], out["personalized_ci"] = summarize_dicts(
            [r["personalized"] for r in runs])
        out["personalized"]["subgroups"], _ = _aggregate_subgroups(
            [r["personalized"].get("subgroups") for r in runs])
    if all("mia" in r for r in runs):
        out["mia"], out["mia_ci"] = summarize_dicts([r["mia"] for r in runs])
    return out


def run_seeds(ctx: Context, make_cfg: Callable[[int], FLConfig], mia: bool = False,
              attacker_factory: Callable | None = None, keep: bool = False) -> dict:
    runs, raw = [], []
    for seed in ctx.seeds:
        ds = ctx.dataset(seed)
        attacker = attacker_factory(ds, seed) if attacker_factory else None
        res = run_federated(ds, make_cfg(seed), attacker=attacker)
        entry = res.to_dict()
        if mia:
            from fedpriv.models import build_model

            model = build_model(res.config["model"], ds.n_features, **res.config["model_kwargs"])
            entry["mia"] = _mia(model, res.theta, ds, seed)
        runs.append(entry)
        raw.append(res)
    out = _aggregate_runs(runs)
    if keep:
        out["_runs"] = raw
    return out


def _fmt(means: dict, cis: dict, key: str) -> str:
    return f"{means[key]:.3f} ± {cis.get(key, 0.0):.3f}"


# --------------------------------------------------------------------------- experiments

def exp_centralized(ctx: Context) -> None:
    runs = []
    for seed in ctx.seeds:
        ds = ctx.dataset(seed)
        res = run_centralized(ds, seed=seed)
        runs.append({**res, "mia": _mia(res["_model"], res["_theta"], ds, seed)})
    means, cis = summarize_dicts([r["final"] for r in runs])
    mia, _ = summarize_dicts([r["mia"] for r in runs])
    ctx.results["centralized"] = {"final": means, "final_ci": cis, "mia": mia,
                                  "subgroups": runs[0]["subgroups"]}
    print(f"  centralized   AUROC {_fmt(means, cis, 'auroc')}   F1 {_fmt(means, cis, 'f1')}")


def exp_fedavg(ctx: Context) -> None:
    res = run_seeds(ctx, lambda s: ctx.config(s), mia=True, keep=True)
    ctx.results["_fedavg_runs"] = res.pop("_runs")
    ctx.results["fedavg"] = res
    m, c = res["final"], res["final_ci"]
    print(f"  fedavg        AUROC {_fmt(m, c, 'auroc')}   F1 {_fmt(m, c, 'f1')}   "
          f"worst-school F1 {_fmt(m, c, 'worst_f1')}")


# Server step for every DP-FedAvg run measured for utility. A step of 1 puts
# each round's full noise into the model; 0.1 averages it over about ten
# rounds and costs nothing without DP (exp_dp_ftrl compares the two). The
# step is post-processing, so ε is unchanged. The canary audit keeps step 1:
# it measures what the mechanism leaks, which no server step can increase.
DP_SERVER_LR = 0.1


def exp_dp_sweep(ctx: Context) -> None:
    targets = [8.0, 2.0, 1.0] if ctx.quick else [16.0, 8.0, 4.0, 2.0, 1.0, 0.5]
    sweep = []
    for eps in targets:
        res = run_seeds(ctx, lambda s, e=eps: ctx.config(
            s, dp__enabled=True, dp__target_epsilon=e, dp__clip_norm=1.0,
            server_lr=DP_SERVER_LR), mia=True)
        sweep.append(res)
        pr, m, c = res["privacy"], res["final"], res["final_ci"]
        print(f"  DP ε={pr['epsilon']:5.2f} (σ={pr['noise_multiplier']:.2f})  "
              f"AUROC {_fmt(m, c, 'auroc')}   F1 {_fmt(m, c, 'f1')}")
    ctx.results["dp_fedavg_sweep"] = sweep


def exp_robust(ctx: Context) -> None:
    out = {}
    for method in ["fedavg", "coord_median", "trimmed_mean", "krum", "multi_krum", "norm_bounded"]:
        res = run_seeds(ctx, lambda s, m=method: ctx.config(s, aggregator=m, dropout=0.1))
        out[method] = res
        print(f"  {method:13s} AUROC {_fmt(res['final'], res['final_ci'], 'auroc')}   "
              f"worst-school F1 {_fmt(res['final'], res['final_ci'], 'worst_f1')}")
    ctx.results["robust_aggregation"] = out


def exp_fedprox(ctx: Context) -> None:
    mus = [0.01, 0.1] if ctx.quick else [0.001, 0.01, 0.05, 0.1, 0.5]
    sweep = []
    for mu in mus:
        res = run_seeds(ctx, lambda s, m=mu: ctx.config(s, local__fedprox_mu=m))
        sweep.append(res)
        print(f"  FedProx μ={mu:<6} AUROC {_fmt(res['final'], res['final_ci'], 'auroc')}   "
              f"worst-school F1 {_fmt(res['final'], res['final_ci'], 'worst_f1')}")
    ctx.results["fedprox_sweep"] = sweep


def exp_compression(ctx: Context) -> None:
    bits_list = [2, 4] if ctx.quick else [1, 2, 4, 8]
    baseline = ctx.results.get("fedavg", {}).get("system", {}).get("total_upload_bytes")
    sweep = []
    for bits in bits_list:
        res = run_seeds(ctx, lambda s, b=bits: ctx.config(
            s, compression__enabled=True, compression__bits=b))
        sweep.append(res)
        up = res["system"]["total_upload_bytes"]
        saving = f"   upload saving {1 - up / baseline:.0%}" if baseline else ""
        print(f"  QSGD {bits}-bit   AUROC {_fmt(res['final'], res['final_ci'], 'auroc')}{saving}")
    ctx.results["compression_sweep"] = sweep


def exp_gradient_leakage(ctx: Context) -> None:
    ds = ctx.dataset(ctx.seeds[0])
    x, y = ds.pooled("train")
    runs = ctx.results.get("_fedavg_runs")
    theta = runs[0].theta if runs else np.zeros(ds.n_features + 1)
    rows = leakage_sweep(theta, x, y, np.random.default_rng(7),
                         n_trials=20 if ctx.quick else 100)
    ctx.results["gradient_leakage"] = rows
    for r in rows:
        print(f"  batch={r['batch_size']:<4d} steps={r['local_steps']:<4d} "
              f"client noise={r['noise_std']:<6g} "
              f"best-match cosine {r['mean_best_cosine']:.3f}  recovered {r['frac_recovered']:.0%}")


def exp_byzantine(ctx: Context) -> None:
    """Attack × defense matrix: 20% of schools are malicious for the whole run."""
    from fedpriv.attacks.byzantine import make_attacker

    if ctx.quick:
        attacks = ["none", "scaling", "alie"]
        aggs = ["fedavg", "coord_median", "krum"]
    else:
        attacks = ["none", "sign_flip", "gaussian", "scaling", "label_flip", "alie", "ipm"]
        aggs = ["fedavg", "coord_median", "trimmed_mean", "krum", "multi_krum", "norm_bounded"]
    frac = 0.2
    n_clients = len(ctx.dataset(ctx.seeds[0]).client_ids)
    expected_bad = max(1, int(round(frac * 0.5 * n_clients)))
    kwargs = {"krum": {"n_byzantine": expected_bad}, "multi_krum": {"n_byzantine": expected_bad},
              "trimmed_mean": {"trim_frac": frac}}
    auroc, ci, worst = {}, {}, {}
    for attack in attacks:
        auroc[attack], ci[attack], worst[attack] = {}, {}, {}
        for agg in aggs:
            res = run_seeds(
                ctx, lambda s, a=agg: ctx.config(s, aggregator=a, eval_every=ctx.rounds,
                                                 aggregator_kwargs=kwargs.get(a, {})),
                attacker_factory=lambda ds, s, at=attack: make_attacker(
                    at, ds.client_ids, frac, np.random.default_rng(10_000 + s)))
            auroc[attack][agg] = res["final"]["auroc"]
            ci[attack][agg] = res["final_ci"].get("auroc", 0.0)
            worst[attack][agg] = res["final"]["worst_f1"]
        row = "  ".join(f"{a}={auroc[attack][a]:.3f}" for a in aggs)
        print(f"  {attack:11s} {row}")
    ctx.results["byzantine_matrix"] = {
        "attacks": attacks, "aggregators": aggs, "auroc": auroc, "auroc_ci": ci,
        "worst_f1": worst, "frac_malicious": frac, "n_clients": n_clients,
        "n_malicious": int(round(frac * n_clients)),
    }


def exp_lira(ctx: Context) -> None:
    """LiRA membership inference against the final federated model."""
    from fedpriv.experiments.lira import run_lira
    from fedpriv.fl.client import DPSGDConfig
    from fedpriv.privacy.dp import DPConfig

    def base(model: str, **kw) -> FLConfig:
        cfg = ctx.config(0, model=model, **kw)
        cfg.local.steps, cfg.local.lr, cfg.local.l2 = 100, 0.2, 0.0
        return cfg

    mlp = {"model_kwargs": {"hidden": 64}}
    dpsgd = base("mlp", **mlp)
    dpsgd.local.steps = 20
    dpsgd.local.dp_sgd = DPSGDConfig(enabled=True, noise_multiplier=1.5, clip_norm=1.0,
                                     sample_rate=0.1)
    dpfed = base("mlp", **mlp)
    dpfed.dp = DPConfig(enabled=True, target_epsilon=8.0, clip_norm=1.0)
    dpfed.server_lr = DP_SERVER_LR
    settings = [
        ("Logistic regression", base("logreg")),
        ("MLP-64", base("mlp", **mlp)),
        ("MLP-64 + student-level DP-SGD", dpsgd),
        ("MLP-64 + school-level DP (ε = 8)", dpfed),
    ]
    rows = []
    for label, cfg in settings:
        r = run_lira(ctx.dataset(0), cfg, per_school=40, n_shadow=4 if ctx.quick else 16, seed=0)
        r["label"] = label
        rows.append(r)
        eps = r["epsilon_student"] or r["epsilon_school"]
        eps_s = f"  ε={eps:.1f}" if eps else ""
        print(f"  {label:34s} attack AUC {r['auc']:.3f}  TPR@1%FPR {r['tpr_at_fpr1']:.3f}  "
              f"TPR@0.1%FPR {r['tpr_at_fpr01']:.3f}  model AUROC {r['target_auroc']:.3f}{eps_s}")
    ctx.results["lira"] = {"rows": rows}


def exp_privacy_audit(ctx: Context) -> None:
    """One-run canary audit of DP-FedAvg: empirical ε vs the accountant's ε."""
    from fedpriv.privacy.audit import audit_dp_fedavg
    from fedpriv.privacy.dp import DPConfig

    targets = [8.0, 2.0] if ctx.quick else [16.0, 8.0, 4.0, 2.0, 1.0]
    m = 500 if ctx.quick else 1000
    rows = []
    for eps in targets:
        cfg = ctx.config(0, model="mlp", model_kwargs={"hidden": 128}, eval_every=ctx.rounds)
        cfg.local.steps = 50
        cfg.dp = DPConfig(enabled=True, target_epsilon=eps, clip_norm=1.0)
        r = audit_dp_fedavg(ctx.dataset(0), cfg, m, np.random.default_rng(int(eps * 100)))
        r["label"] = f"ε = {eps:g}"
        rows.append(r)
        print(f"  accountant ε {r['epsilon_theory']:5.2f}   estimate {r['epsilon_estimate']:5.2f}"
              f"   95% lower bound {r['epsilon_lower_bound']:5.2f}   ({m} canaries)")
    ctx.results["privacy_audit"] = {"rows": rows, "n_canaries": m, "rounds": ctx.rounds}


def exp_heterogeneity(ctx: Context) -> None:
    """Client drift: excess training loss over the pooled optimum as schools diverge."""
    from fedpriv.data.dataset import dataset_from_frame
    from fedpriv.data.synthetic import SyntheticConfig, generate
    from fedpriv.models import build_model

    shifts = [0.0, 2.0] if ctx.quick else [0.0, 0.5, 1.0, 1.5, 2.0]
    algos = {
        "FedAvg": {},
        "FedProx (μ = 0.1)": {"local__fedprox_mu": 0.1},
        "SCAFFOLD": {"algorithm": "scaffold"},
        "FedAdam": {"server_opt": "adam", "server_lr": 0.1},
        "FedYogi": {"server_opt": "yogi", "server_lr": 0.1},
        "FedAvgM": {"server_opt": "avgm", "server_lr": 0.7, "server_opt_kwargs": {"beta1": 0.3}},
    }
    table: dict[str, dict] = {a: {"excess_loss": [], "excess_loss_ci": [], "auroc": [],
                                  "auroc_ci": []} for a in algos}
    for shift in shifts:
        datasets = {s: dataset_from_frame(generate(SyntheticConfig(concept_shift=shift,
                                                                   seed=100 + s)), seed=s)
                    for s in ctx.seeds}
        model = build_model("logreg", datasets[ctx.seeds[0]].n_features)
        optimum = {}
        for s, ds in datasets.items():
            x, y = ds.pooled("train")
            th = np.zeros(model.n_params)
            for _ in range(4000):
                th -= 0.5 * model.grad(th, x, y, 1e-3)
            optimum[s] = model.loss(th, x, y, 1e-3)
        line = []
        for name, overrides in algos.items():
            excess, aurocs = [], []
            for s, ds in datasets.items():
                res = run_federated(ds, ctx.config(s, eval_every=ctx.rounds, **overrides),
                                    model=model)
                x, y = ds.pooled("train")
                excess.append(model.loss(res.theta, x, y, 1e-3) - optimum[s])
                aurocs.append(res.final["auroc"])
            for key, vals in (("excess_loss", excess), ("auroc", aurocs)):
                m, c = mean_ci(vals)
                table[name][key].append(m)
                table[name][f"{key}_ci"].append(c)
            line.append(f"{name.split(' ')[0]} {np.mean(excess) * 1e3:6.2f}")
        print(f"  concept shift {shift:.1f}  excess loss ×1e-3:  " + "  ".join(line))
    ctx.results["heterogeneity"] = {"concept_shift": shifts, "algorithms": table}


def exp_fairness(ctx: Context) -> None:
    """Per-school and per-subgroup fairness: FedAvg vs q-FFL vs Ditto vs DP."""
    settings = {
        "FedAvg": {},
        "q-FFL (q = 1)": {"aggregator": "qffl", "aggregator_kwargs": {"q": 1.0}},
        "q-FFL (q = 5)": {"aggregator": "qffl", "aggregator_kwargs": {"q": 5.0}},
        "Ditto (λ = 0.1)": {"personalization": "ditto", "ditto_lambda": 0.1},
        "DP-FedAvg (ε = 4)": {"dp__enabled": True, "dp__target_epsilon": 4.0,
                              "server_lr": DP_SERVER_LR},
    }
    rows = []
    for label, overrides in settings.items():
        res = run_seeds(ctx, lambda s, o=overrides: ctx.config(s, eval_every=ctx.rounds, **o))
        personal = "personalized" in res
        src, src_ci = (res["personalized"], res["personalized_ci"]) if personal \
            else (res["final"], res["final_ci"])
        subgroups = res["personalized"]["subgroups"] if personal else res["subgroups"]
        row = {"label": label,
               **{k: src[k] for k in ("auroc", "f1", "worst_f1", "mean_f1", "std_f1")},
               **{f"{k}_ci": src_ci.get(k, 0.0) for k in ("auroc", "worst_f1", "std_f1")},
               "eo_gap": {a: v["equal_opportunity_gap"] for a, v in subgroups.items()}}
        rows.append(row)
        gaps = "  ".join(f"{a} {g:.3f}" for a, g in row["eo_gap"].items())
        print(f"  {label:18s} AUROC {row['auroc']:.3f}  worst-school F1 {row['worst_f1']:.3f}"
              f"  school F1 std {row['std_f1']:.3f}   EO gap: {gaps}")
    ctx.results["fairness"] = {"rows": rows}


def exp_personalization(ctx: Context) -> None:
    runs = ctx.results.get("_fedavg_runs")
    if not runs:
        return
    steps_list = [0, 10, 50] if ctx.quick else [0, 5, 10, 20, 50, 100]
    sweep = []
    for steps in steps_list:
        reports = []
        for seed, res in zip(ctx.seeds, runs):
            from fedpriv.models import build_model

            ds = ctx.dataset(seed)
            model = build_model(res.config["model"], ds.n_features)
            reports.append(evaluate_personalization(
                model, res.theta, ds, res.threshold, fine_tune_steps=steps, seed=seed).to_dict())
        means, cis = summarize_dicts(reports)
        sweep.append({**means, "ci": cis, "per_client": reports[0]["per_client"]})
        print(f"  fine-tune {steps:3d} steps: mean F1 {means['mean_personal_f1']:.3f} "
              f"(Δ {means['mean_improvement']:+.3f}), worst school {means['worst_personal_f1']:.3f}")
    ctx.results["personalization_sweep"] = sweep
    ctx.results["personalization"] = sweep[-1]


DP_MECHANISMS = {
    "poisson": "DP-FedAvg, random sampling (amplified)",
    "cyclic": "DP-FedAvg, fixed rota",
    "tree": "DP-FTRL, fixed rota",
}
SERVER_STEPS = {
    "FedAvg step (lr 1)": {},
    "Smaller step (lr 0.1)": {"server_lr": 0.1},
    "FedAdam (lr 0.1)": {"server_opt": "adam", "server_lr": 0.1},
}


def exp_dp_ftrl(ctx: Context) -> None:
    """DP-FTRL vs DP-FedAvg with and without amplification, under three server steps.

    Random sampling buys amplification only if each school really joins by a
    secret coin flip. The two rota mechanisms drop that assumption: schools
    join on a fixed public schedule. For each server step this measures all
    three across the budget sweep, then explains the gap at ε = 4 with the
    exact noise each mechanism puts on the running sum and on each round's
    step, and how far each final model lands from the same training run
    without noise: in distance, and in the angle between the two weight
    vectors. Ranking students depends only on that direction, not on the
    intercept or the weights' scale, so the angle is what AUROC tracks.
    """
    from fedpriv.fl.sampling import make_rota
    from fedpriv.fl.trainer import _resolve_dp
    from fedpriv.privacy.tree import noise_profile

    targets = [8.0, 2.0] if ctx.quick else [16.0, 8.0, 4.0, 2.0, 1.0, 0.5]
    explain_eps = 4.0 if 4.0 in targets else targets[-1]
    servers: dict[str, dict] = {}
    models: dict[tuple[str, str], list] = {}
    for server, over in SERVER_STEPS.items():
        base = run_seeds(ctx, lambda s, o=over: ctx.config(s, eval_every=ctx.rounds, **o))
        out = {"no_dp": {"auroc": base["final"]["auroc"],
                         "auroc_ci": base["final_ci"].get("auroc", 0.0)}}
        for mech in DP_MECHANISMS:
            cols: dict[str, list] = {"auroc": [], "auroc_ci": [], "f1": [], "sigma": []}
            for eps in targets:
                res = run_seeds(ctx, lambda s, e=eps, m=mech, o=over: ctx.config(
                    s, eval_every=ctx.rounds, dp__enabled=True, dp__target_epsilon=e,
                    dp__clip_norm=1.0, dp__mechanism=m, **o), keep=eps == explain_eps)
                if "_runs" in res:
                    models[(server, mech)] = res.pop("_runs")
                cols["auroc"].append(res["final"]["auroc"])
                cols["auroc_ci"].append(res["final_ci"].get("auroc", 0.0))
                cols["f1"].append(res["final"]["f1"])
                cols["sigma"].append(res["privacy"]["noise_multiplier"])
            out[mech] = cols
        servers[server] = out
        line = "  ".join(f"{m} {out[m]['auroc'][targets.index(explain_eps)]:.3f}"
                         for m in DP_MECHANISMS)
        print(f"  {server:22s} no DP {out['no_dp']['auroc']:.3f}   at ε={explain_eps:g}: {line}")

    # Why: exact noise on the running sum and on each step, at ε = explain_eps.
    seed0 = ctx.seeds[0]
    ds0 = ctx.dataset(seed0)
    rota = make_rota(ds0.client_ids, ctx.config(seed0).client_frac, seed0)
    noise_rows = []
    for mech in DP_MECHANISMS:
        cfg = ctx.config(seed0, dp__enabled=True, dp__target_epsilon=explain_eps,
                         dp__clip_norm=1.0, dp__mechanism=mech)
        dp = _resolve_dp(cfg, ds0.client_ids)
        if mech == "poisson":
            denom = cfg.client_frac * len(ds0.client_ids)
            running, step = np.sqrt(np.arange(1, ctx.rounds + 1)), np.ones(ctx.rounds)
        else:
            denom = rota.mean_cohort
            running, step = noise_profile(ctx.rounds, dp.tree_restart if mech == "tree" else 1,
                                          dp.tree_estimator)
        scale = dp.noise_multiplier * dp.clip_norm / denom
        errors, angles = {}, {}
        for server, over in SERVER_STEPS.items():
            dists, degs = [], []
            for seed, noisy in zip(ctx.seeds, models[(server, mech)]):
                clean = run_federated(ctx.dataset(seed), ctx.config(
                    seed, eval_every=ctx.rounds, dp__enabled=True, dp__noise_multiplier=1e-9,
                    dp__clip_norm=1.0, dp__mechanism=mech, **over))
                dists.append(float(np.linalg.norm(noisy.theta - clean.theta)))
                w, w0 = noisy.theta[:-1], clean.theta[:-1]   # logistic: last entry is the intercept
                cos = float(w @ w0 / (np.linalg.norm(w) * np.linalg.norm(w0)))
                degs.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
            errors[server] = mean_ci(dists)[0]
            angles[server] = mean_ci(degs)[0]
        noise_rows.append({
            "mechanism": mech, "noise_multiplier": dp.noise_multiplier,
            "tree_restart": dp.tree_restart if mech == "tree" else None,
            "running_std_mean": float(scale * running.mean()),
            "running_std_final": float(scale * running[-1]),
            "step_std_mean": float(scale * np.sqrt((step ** 2).mean())),
            "model_error": errors,
            "weight_angle_deg": angles,
        })
        print(f"  {mech:8s} σ={dp.noise_multiplier:5.2f}  noise on running sum "
              f"{scale * running.mean():.2f}  per step {scale * np.sqrt((step ** 2).mean()):.2f}"
              "  distance from noise-free model: "
              + "  ".join(f"{v:.2f}" for v in errors.values())
              + "  weight angle: " + "  ".join(f"{v:.0f}°" for v in angles.values()))

    ctx.results["dp_ftrl"] = {
        "epsilons": targets, "mechanisms": DP_MECHANISMS, "servers": servers,
        "explain": {"epsilon": explain_eps, "rows": noise_rows,
                    "rota_period": rota.period, "cohort": rota.mean_cohort,
                    "n_clients": len(ds0.client_ids)},
    }


EXPERIMENTS: dict[str, tuple[str, Callable[[Context], None]]] = {
    "centralized": ("Centralized baseline (pooled data, no privacy)", exp_centralized),
    "fedavg": ("FedAvg (no DP)", exp_fedavg),
    "dp_sweep": ("DP-FedAvg, school-level privacy budget sweep", exp_dp_sweep),
    "robust": ("Robust aggregation rules, 10% dropout, no attack", exp_robust),
    "fedprox": ("FedProx proximal coefficient sweep", exp_fedprox),
    "compression": ("QSGD compression sweep", exp_compression),
    "gradient_leakage": ("Update inversion vs batch size and client-side noise",
                         exp_gradient_leakage),
    "personalization": ("Personalisation by local fine-tuning", exp_personalization),
    "byzantine": ("Byzantine attacks × robust aggregators (20% malicious schools)",
                  exp_byzantine),
    "lira": ("LiRA membership inference on the federated model", exp_lira),
    "privacy_audit": ("Canary audit of DP-FedAvg (one training run)", exp_privacy_audit),
    "heterogeneity": ("Client drift vs concept shift (FedAvg, FedProx, SCAFFOLD, server "
                      "optimizers)", exp_heterogeneity),
    "fairness": ("Fairness across schools and student subgroups", exp_fairness),
    "dp_ftrl": ("DP-FTRL vs DP-FedAvg with and without amplification", exp_dp_ftrl),
}


def run_suite(out_dir: Path = Path("results"), seeds: int = 5, quick: bool = False,
              rounds: int = 30, data: Path | None = None, plots: bool = True,
              only: list[str] | None = None) -> dict:
    n_seeds = 2 if quick else seeds
    ctx = Context(seeds=list(range(n_seeds)), rounds=10 if quick else rounds, quick=quick,
                  data=data)
    t0 = time.perf_counter()
    names = only or list(EXPERIMENTS)
    if only and any(n in only for n in ("gradient_leakage", "personalization")) \
            and "fedavg" not in only:
        names = ["fedavg", *names]
    for name in names:
        title, fn = EXPERIMENTS[name]
        print(f"\n== {title} ==")
        fn(ctx)

    results = {k: v for k, v in ctx.results.items() if not k.startswith("_")}
    results["meta"] = {**run_metadata(), "seeds": ctx.seeds, "rounds": ctx.rounds,
                       "quick": quick, "elapsed_s": time.perf_counter() - t0,
                       "dataset": ctx.dataset(ctx.seeds[0]).summary()}
    out_dir = Path(out_dir)
    dump_json(results, out_dir / "experiment_results.json")
    print(f"\nSaved {out_dir / 'experiment_results.json'} "
          f"({results['meta']['elapsed_s']:.0f}s)")

    if plots:
        try:
            from fedpriv.viz.figures import generate_all

            generate_all(results, out_dir / "figures")
        except ImportError as exc:  # matplotlib is an optional dependency
            print(f"Skipping figures ({exc}). Install with: pip install -e '.[viz]'")
    return results


__all__ = ["run_suite", "run_seeds", "Context", "EXPERIMENTS", "mean_ci"]
