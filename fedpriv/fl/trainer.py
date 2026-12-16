"""The federated training loop.

One round:
  1. Sample schools (fixed-size, or Poisson when DP is on) and apply dropout.
  2. Each surviving school trains locally and uploads its update Δ_i
     (optionally QSGD-compressed; optionally a Byzantine attacker).
  3. The server aggregates: plain/robust rules, or DP-FedAvg (clip, sum, noise).
     With ``secure_agg`` the server only ever sees the *sum*, computed by the
     Bonawitz et al. protocol, which also survives schools dropping mid-round.
  4. θ ← θ + η_server · aggregate.
  5. Evaluate: the decision threshold is chosen federatedly on validation data,
     then AUROC/AUPRC/F1/calibration and per-school fairness on test data.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from fedpriv.data.dataset import FederatedDataset
from fedpriv.fl.aggregators import aggregate
from fedpriv.fl.client import LocalTrainConfig, local_update
from fedpriv.fl.sampling import schedule_round
from fedpriv.metrics.classification import (
    confusion_counts,
    evaluate_predictions,
    select_threshold,
)
from fedpriv.metrics.fairness import per_client_fairness, subgroup_gaps
from fedpriv.metrics.systems import RoundSystemMetrics, compute_system_summary
from fedpriv.models import Model, build_model
from fedpriv.privacy.accountant import RDPAccountant, calibrate_noise_multiplier
from fedpriv.privacy.compression import (
    CompressionConfig,
    dense_bytes,
    qsgd_bytes,
    stochastic_quantize,
)
from fedpriv.privacy.dp import DPConfig, clip_rows, dp_fedavg_aggregate
from fedpriv.privacy.secure_aggregation import SecAggAbort, SecureAggregator


@dataclass
class FLConfig:
    rounds: int = 30
    client_frac: float = 0.5
    sampling: str = "fixed"           # fixed | poisson  (DP always uses poisson)
    dropout: float = 0.0
    aggregator: str = "fedavg"
    aggregator_kwargs: dict = field(default_factory=dict)
    weighted: bool = True              # weight fedavg by local sample count
    server_lr: float = 1.0
    model: str = "logreg"
    model_kwargs: dict = field(default_factory=dict)
    local: LocalTrainConfig = field(default_factory=LocalTrainConfig)
    dp: DPConfig = field(default_factory=DPConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    secure_agg: bool = False           # server learns only the sum of updates
    seed: int = 42
    eval_every: int = 1


@dataclass
class RunResult:
    config: dict
    per_round: list[dict]
    final: dict
    privacy: dict
    system: dict
    subgroups: dict
    theta: np.ndarray
    threshold: float
    theta0: np.ndarray | None = None   # initial parameters (white-box auditing)

    def to_dict(self) -> dict:
        return {
            "config": self.config, "per_round": self.per_round, "final": self.final,
            "privacy": self.privacy, "system": self.system, "subgroups": self.subgroups,
        }


def evaluate_model(model: Model, theta: np.ndarray, ds: FederatedDataset,
                   with_subgroups: bool = False) -> tuple[dict, float, dict]:
    """Evaluate a global model. Returns (metrics, threshold, subgroup_gaps).

    The threshold is selected *federatedly*: every school computes confusion
    counts on its own validation split over a fixed threshold grid and the
    server sums them, which equals the pooled confusion matrix.
    """
    counts = sum(confusion_counts(c.y_val, model.predict_proba(theta, c.x_val))
                 for c in ds.clients.values())
    threshold = select_threshold(counts)

    probs = {cid: model.predict_proba(theta, c.x_test) for cid, c in ds.clients.items()}
    y_test = np.concatenate([ds.clients[c].y_test for c in ds.client_ids])
    p_test = np.concatenate([probs[c] for c in ds.client_ids])
    metrics = evaluate_predictions(y_test, p_test, threshold)

    fair = per_client_fairness({c: ds.clients[c].y_test for c in ds.client_ids}, probs, threshold)
    metrics.update({k: v for k, v in fair.to_dict().items() if k != "n_clients"})

    groups = {}
    if with_subgroups:
        pooled_groups = ds.pooled_groups()
        if pooled_groups:
            groups = subgroup_gaps(y_test, p_test, pooled_groups, threshold)
    return metrics, threshold, groups


def _resolve_dp(cfg: FLConfig) -> DPConfig:
    dp = cfg.dp
    if not dp.enabled:
        return dp
    if cfg.aggregator != "fedavg":
        raise ValueError("DP-FedAvg's guarantee assumes sum aggregation; use aggregator='fedavg'.")
    if dp.noise_multiplier <= 0 and dp.target_epsilon is None:
        raise ValueError("DP needs noise_multiplier > 0 or a target_epsilon.")
    if dp.target_epsilon is not None:
        sigma = calibrate_noise_multiplier(dp.target_epsilon, cfg.client_frac, cfg.rounds,
                                           dp.target_delta)
        dp = DPConfig(True, sigma, dp.clip_norm, dp.target_delta, dp.target_epsilon)
    return dp


def _secure_round(cfg: FLConfig, dp: DPConfig, secagg: SecureAggregator, mat: np.ndarray,
                  weights: np.ndarray, sched, expected_clients: float,
                  rng: np.random.Generator, n_params: int) -> tuple[np.ndarray | None, dict]:
    """One aggregation step where the server only learns Σ_i payload_i.

    Clients do everything that needs their own update locally: clipping (DP),
    or pre-multiplying by their sample count and appending that count (weighted
    FedAvg), so the server can finish the job from the sum alone. Schools that
    were selected but dropped out after key sharing are recovered with Shamir.
    """
    info: dict = {"frac_clipped": 0.0}
    if dp.enabled:
        payload, norms = clip_rows(mat, dp.clip_norm) if len(mat) else (mat, np.zeros(0))
        info["frac_clipped"] = float((norms > dp.clip_norm).mean()) if len(norms) else 0.0
    elif cfg.weighted:
        payload = np.hstack([mat * weights[:, None], weights[:, None]])
    else:
        payload = np.hstack([mat, np.ones((len(mat), 1))])
    width = payload.shape[1] if payload.size else n_params + (0 if dp.enabled else 1)
    rows = {f"{cid}": payload[i] for i, cid in enumerate(sched.survivors)}
    dropped = {f"{cid}" for cid in sched.selected if cid not in sched.survivors}
    rows.update({cid: np.zeros(width) for cid in dropped})   # never sent; keys only
    try:
        if len(rows) - len(dropped) == 0:
            raise SecAggAbort("no survivors")
        total, transcript = secagg.aggregate(rows, drop_after_sharing=dropped)
        info["bytes_up"] = transcript.bytes_up
    except SecAggAbort:
        info["aborted"] = True
        if not dp.enabled:
            return None, info
        total = np.zeros(n_params)     # DP still releases noise for an empty round
    if dp.enabled:
        noise = rng.normal(0.0, dp.noise_multiplier * dp.clip_norm, size=n_params)
        return (total + noise) / expected_clients, info
    return total[:-1] / total[-1], info


def run_federated(ds: FederatedDataset, cfg: FLConfig, model: Model | None = None,
                  verbose: bool = False, attacker=None,
                  canaries: np.ndarray | None = None) -> RunResult:
    """Train a global model across the schools in ``ds``.

    ``attacker`` (optional) has ``poison_data(client_id, x, y)`` (data
    poisoning before local training), ``corrupt_round(client_ids, deltas, rng)``
    (rewrites malicious rows before aggregation) and ``describe()``.
    See ``fedpriv.attacks.byzantine``.

    ``canaries`` (optional, DP only) is a (k, n_params) array of unit vectors.
    Each acts as an extra client that joins the population, is Poisson-sampled
    like any school and always uploads ``clip_norm · c``. They exist only to
    audit the privacy guarantee (``fedpriv.privacy.audit``).
    """
    rng = np.random.default_rng(cfg.seed)
    model = model or build_model(cfg.model, ds.n_features, **cfg.model_kwargs)
    theta = model.init_params(rng)
    theta0 = theta.copy()
    client_ids = ds.client_ids
    n_params = model.n_params

    dp = _resolve_dp(cfg)
    sampling = "poisson" if dp.enabled else cfg.sampling
    accountant = RDPAccountant() if dp.enabled else None
    n_canaries = 0 if canaries is None else len(canaries)
    if n_canaries and (not dp.enabled or cfg.secure_agg):
        raise ValueError("Canaries audit central DP-FedAvg; enable dp, without secure_agg.")
    if n_canaries and canaries.shape[1] != n_params:
        raise ValueError(f"canaries must have {n_params} columns")
    expected_clients = cfg.client_frac * (len(client_ids) + n_canaries)

    per_round: list[dict] = []
    sys_rounds: list[RoundSystemMetrics] = []
    auroc_curve: list[float] = []
    clip_stats: list[float] = []
    participations = dict.fromkeys(client_ids, 0)
    if cfg.secure_agg and cfg.aggregator != "fedavg":
        raise ValueError("Secure aggregation reveals only the sum, so robust rules that need "
                         "individual updates (median, Krum, ...) cannot run on top of it.")
    secagg = SecureAggregator() if cfg.secure_agg else None
    secagg_aborts = 0

    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        sched = schedule_round(rng, client_ids, cfg.client_frac, cfg.dropout, sampling)

        deltas, weights, upload = [], [], 0
        for cid in sched.survivors:
            participations[cid] += 1
            c = ds.clients[cid]
            x, y = c.x_train, c.y_train
            if attacker is not None and hasattr(attacker, "poison_data"):
                x, y = attacker.poison_data(cid, x, y)
            delta = local_update(model, theta, x, y, cfg.local, rng)
            if cfg.compression.enabled:
                delta = stochastic_quantize(delta, cfg.compression.num_levels, rng)
                upload += qsgd_bytes(n_params, cfg.compression.bits)
            else:
                upload += dense_bytes(n_params)
            deltas.append(delta)
            weights.append(c.n_train)

        mat = np.array(deltas).reshape(len(deltas), n_params)
        if attacker is not None and len(mat):
            mat = attacker.corrupt_round(sched.survivors, mat, rng)
        if n_canaries:
            joined = rng.random(n_canaries) < cfg.client_frac
            mat = np.vstack([mat, dp.clip_norm * canaries[joined]])

        if cfg.secure_agg:
            update, info = _secure_round(cfg, dp, secagg, mat, np.asarray(weights, float),
                                         sched, expected_clients, rng, n_params)
            if info.get("aborted"):
                secagg_aborts += 1
            else:
                upload = info["bytes_up"]
            if dp.enabled:
                clip_stats.append(info["frac_clipped"])
                accountant.step(cfg.client_frac, dp.noise_multiplier)
            if update is not None:
                theta = theta + cfg.server_lr * update
        elif dp.enabled:
            update, info = dp_fedavg_aggregate(mat, dp, expected_clients, rng, n_params)
            clip_stats.append(info["frac_clipped"])
            accountant.step(cfg.client_frac, dp.noise_multiplier)
            theta = theta + cfg.server_lr * update
        elif len(mat):
            w = np.asarray(weights, dtype=float) if cfg.weighted else None
            update = aggregate(cfg.aggregator, mat, w, **cfg.aggregator_kwargs)
            theta = theta + cfg.server_lr * update
        elapsed = time.perf_counter() - t0

        sys_rounds.append(RoundSystemMetrics(
            round_num=r, wall_time_s=elapsed,
            bytes_broadcast=dense_bytes(n_params) * len(sched.selected), bytes_uploaded=upload,
            n_selected=len(sched.selected), n_returned=len(sched.survivors),
        ))

        if r % cfg.eval_every == 0 or r == cfg.rounds:
            metrics, _, _ = evaluate_model(model, theta, ds)
            eps = accountant.epsilon(dp.target_delta) if accountant else None
            record = {"round": r, **metrics, "epsilon": eps,
                      "n_selected": len(sched.selected), "n_returned": len(sched.survivors),
                      "total_bytes": sys_rounds[-1].total_bytes, "wall_time_s": elapsed}
            per_round.append(record)
            auroc_curve.append(metrics["auroc"])
            if verbose and (r == 1 or r % 5 == 0 or r == cfg.rounds):
                eps_s = f"  ε={eps:.2f}" if eps is not None else ""
                print(f"[round {r:3d}] auroc={metrics['auroc']:.3f}  auprc={metrics['auprc']:.3f}"
                      f"  f1={metrics['f1']:.3f}  worst-school f1={metrics['worst_f1']:.3f}"
                      f"  clients={len(sched.survivors)}{eps_s}")

    final, threshold, groups = evaluate_model(model, theta, ds, with_subgroups=True)
    privacy = {"enabled": dp.enabled}
    if dp.enabled:
        eps, order = accountant.epsilon_and_order(dp.target_delta)
        privacy.update({
            "unit": "school (client-level DP)", "epsilon": eps, "delta": dp.target_delta,
            "rdp_order": order, "noise_multiplier": dp.noise_multiplier,
            "clip_norm": dp.clip_norm, "sampling_rate": cfg.client_frac, "rounds": cfg.rounds,
            "avg_frac_clipped": float(np.mean(clip_stats)) if clip_stats else 0.0,
        })
    if cfg.secure_agg:
        privacy["secure_aggregation"] = {
            "protocol": "Bonawitz et al. 2017 (X25519 + ChaCha20 masks + Shamir t-of-n)",
            "threshold_frac": secagg.threshold_frac, "aborted_rounds": secagg_aborts,
        }
    if cfg.local.dp_sgd.enabled:
        from fedpriv.privacy.dpsgd import student_level_epsilon

        privacy["student_level"] = student_level_epsilon(cfg, participations)

    config = asdict(cfg)
    config["dp"] = asdict(dp)
    config["sampling"] = sampling
    if attacker is not None:
        config["attack"] = attacker.describe()

    return RunResult(
        config=config, per_round=per_round, final=final, privacy=privacy,
        system=compute_system_summary(sys_rounds, auroc_curve), subgroups=groups, theta0=theta0,
        theta=theta, threshold=threshold,
    )
