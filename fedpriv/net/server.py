"""Federated server: an HTTP coordinator that runs rounds across school processes.

Lifecycle
---------
1. **Registration.** Every expected school POSTs ``/register`` with its id,
   training-set size and the sufficient statistics (n, Σx, Σx²) of its
   features. When all have arrived the server combines the statistics into a
   global mean and std (federated standardization over the wire).
2. **Rounds.** The server picks schools (Poisson for DP-FedAvg, the fixed
   rota for the no-amplification mechanisms and DP-FTRL), hands
   the selected ones the global parameters through ``/task`` (long-poll), and
   waits for ``/update`` until all have answered or the round **deadline**
   passes. Late schools are treated as dropouts for that round; a duplicate or
   stale update is acknowledged but ignored, so client retries are safe.
3. **Evaluation.** Every school runs the final model on its own validation
   and test splits and sends only confusion counts over the threshold grid
   and per-label score histograms. The server picks the threshold, then
   computes pooled F1/AUROC and per-school fairness.

With ``secure_agg`` the update collection in step 2 becomes the four stages of
``fedpriv.net.secagg`` (keys, encrypted shares, masked inputs, unmasking),
each with its own deadline; a school that drops after sharing keys is
recovered from the others' Shamir shares.

Aggregation reuses the simulator's code (FedAvg, robust rules, DP-FedAvg and
DP-FTRL with their accountants, server optimizers), so a networked run means
the same as a simulated one. Every round emits one structured JSON log line.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from fedpriv.fl.aggregators import aggregate
from fedpriv.fl.sampling import make_rota, sample_clients
from fedpriv.fl.server_opt import ServerOptimizer
from fedpriv.fl.trainer import FLConfig, _resolve_dp
from fedpriv.metrics.classification import THRESHOLD_GRID, f1_from_counts, select_threshold
from fedpriv.models import build_model
from fedpriv.net.protocol import auroc_from_histograms, decode, encode
from fedpriv.net.secagg import SecAggServer, decode_words
from fedpriv.privacy.dp import DPRelease, clip_rows
from fedpriv.privacy.secure_aggregation import SecAggAbort


class Coordinator:
    """The round state machine, free of HTTP so it can be tested directly."""

    def __init__(self, cfg: FLConfig, n_features: int, expected: list[str],
                 round_timeout: float = 30.0, eval_timeout: float = 60.0, log=None):
        self.cfg = cfg
        self.expected = sorted(expected)
        self.round_timeout = round_timeout
        self.eval_timeout = eval_timeout
        self.log = log or (lambda rec: print(json.dumps(rec), flush=True))
        self.model = build_model(cfg.model, n_features, **cfg.model_kwargs)
        self.rng = np.random.default_rng(cfg.seed)
        self.theta = self.model.init_params(self.rng)
        self.dp = _resolve_dp(cfg, self.expected)
        self.rota = (make_rota(self.expected, cfg.client_frac, cfg.seed)
                     if self.dp.enabled and self.dp.mechanism != "poisson" else None)
        denominator = (cfg.client_frac * len(self.expected) if self.rota is None
                       else self.rota.mean_cohort)
        self.mech = (DPRelease(self.dp, self.model.n_params, denominator, self.rng,
                               cfg.client_frac,
                               self.rota.participation(cfg.rounds) if self.rota else None)
                     if self.dp.enabled else None)
        self.server_opt = ServerOptimizer(cfg.server_opt, lr=cfg.server_lr,
                                          **cfg.server_opt_kwargs)
        self.cond = threading.Condition()
        self.registered: dict[str, dict] = {}
        self.scaler: dict | None = None
        self.phase = "registering"          # registering | training | evaluating | done
        self.round = 0
        self.selected: set[str] = set()
        self.received: dict[str, tuple[np.ndarray, int]] = {}
        self.evals: dict[str, dict] = {}
        self.history: list[dict] = []
        self.result: dict | None = None
        if cfg.secure_agg and not self.dp.enabled and cfg.aggregator != "fedavg":
            raise ValueError("Secure aggregation reveals only the sum; robust aggregators "
                             "need individual updates.")
        self.sa: SecAggServer | None = None
        self.sa_sets: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ client calls
    def register(self, cid: str, n_train: int, n: int, s1: list, s2: list) -> dict:
        with self.cond:
            if cid not in self.expected:
                return {"ok": False, "error": f"unknown client {cid}"}
            self.registered[cid] = {"n_train": n_train, "n": n, "s1": np.asarray(s1),
                                    "s2": np.asarray(s2)}
            if len(self.registered) == len(self.expected) and self.scaler is None:
                tot = sum(r["n"] for r in self.registered.values())
                mean = sum(r["s1"] for r in self.registered.values()) / tot
                var = sum(r["s2"] for r in self.registered.values()) / tot - mean ** 2
                self.scaler = {"mean": mean.tolist(),
                               "std": (np.sqrt(np.maximum(var, 0)) + 1e-8).tolist()}
            self.cond.notify_all()
            return {"ok": True, "model": self.cfg.model, "model_kwargs": self.cfg.model_kwargs,
                    "local": _local_dict(self.cfg)}

    def task(self, cid: str, wait: float = 10.0) -> dict:
        deadline = time.monotonic() + wait
        with self.cond:
            while True:
                t = self._task_now(cid)
                if t["status"] != "wait" or time.monotonic() >= deadline:
                    return t
                self.cond.wait(timeout=max(0.0, deadline - time.monotonic()))

    def _task_now(self, cid: str) -> dict:
        if self.phase == "done":
            return {"status": "done", "result": self.result}
        if self.scaler is None:
            return {"status": "wait"}
        base = {"scaler": self.scaler}
        sa, sets = self.sa, self.sa_sets
        if self.phase == "training" and cid in self.selected:
            done = cid in sa.keys if sa else cid in self.received
            if not done:
                task = {**base, "status": "train", "round": self.round,
                        "theta": encode(self.theta)}
                if sa:
                    task["secagg"] = ({"mode": "dp", "clip": self.dp.clip_norm}
                                      if self.dp.enabled else
                                      {"mode": "weighted" if self.cfg.weighted else "mean"})
                return task
        if sa and self.phase == "sa_share" and cid in sets["u1"] and cid not in sa.cts:
            return {"status": "sa_share", "round": self.round, "peers": sa.peers(), "t": sa.t}
        if sa and self.phase == "sa_mask" and cid in sets["u2"] and cid not in sa.masked:
            return {"status": "sa_mask", "round": self.round, "u2": sets["u2"],
                    "inbox": sa.inbox(cid)}
        if sa and self.phase == "sa_unmask" and cid in sets["u3"] and cid not in sa.reveals:
            return {"status": "sa_unmask", "round": self.round, "u3": sets["u3"]}
        if self.phase == "evaluating" and cid not in self.evals:
            return {**base, "status": "eval", "theta": encode(self.theta)}
        return {"status": "wait"}

    def submit_update(self, cid: str, rnd: int, delta: str, n_train: int) -> dict:
        with self.cond:
            if self.phase != "training" or rnd != self.round or cid not in self.selected:
                return {"accepted": False, "reason": "stale"}
            if cid in self.received:
                return {"accepted": False, "reason": "duplicate"}
            self.received[cid] = (decode(delta), n_train)
            self.cond.notify_all()
            return {"accepted": True}

    def submit_secagg(self, cid: str, rnd: int, stage: str, body: dict) -> dict:
        phase, members, store, value = {
            "keys": ("training", "selected", "keys",
                     lambda: {"c_pk": body["c_pk"], "s_pk": body["s_pk"]}),
            "shares": ("sa_share", "u1", "cts", lambda: dict(body["cts"])),
            "masked": ("sa_mask", "u2", "masked", lambda: decode_words(body["y"])),
            "unmask": ("sa_unmask", "u3", "reveals",
                       lambda: {"b": dict(body["b"]), "s": dict(body["s"])}),
        }[stage]
        with self.cond:
            allowed = self.selected if members == "selected" else self.sa_sets.get(members, [])
            if (self.sa is None or rnd != self.round or self.phase != phase
                    or cid not in allowed):
                return {"accepted": False, "reason": "stale"}
            target = getattr(self.sa, store)
            if cid in target:
                return {"accepted": False, "reason": "duplicate"}
            target[cid] = value()
            self.cond.notify_all()
            return {"accepted": True}

    def submit_eval(self, cid: str, payload: dict) -> dict:
        with self.cond:
            if self.phase != "evaluating":
                return {"accepted": False}
            self.evals[cid] = payload
            self.cond.notify_all()
            return {"accepted": True}

    # ------------------------------------------------------------------ server loop
    def _stage(self, phase: str, members, store: dict) -> None:
        """Open a stage and wait (lock held) until every member answered or time is up."""
        self.phase = phase
        self.cond.notify_all()
        self.cond.wait_for(lambda: set(members) <= set(store), timeout=self.round_timeout)

    def _secure_round(self) -> tuple[np.ndarray | None, dict]:
        sa = SecAggServer()
        info: dict = {"aborted": False}
        with self.cond:
            self.sa, self.sa_sets = sa, {}
            try:
                self._stage("training", self.selected, sa.keys)
                self.sa_sets["u1"] = sorted(sa.keys)
                sa.peers()
                if len(sa.keys) < sa.t:
                    raise SecAggAbort("too few schools advertised keys")
                self._stage("sa_share", self.sa_sets["u1"], sa.cts)
                self.sa_sets["u2"] = sa.u2()
                if len(sa.cts) < sa.t:
                    raise SecAggAbort("too few schools shared keys")
                self._stage("sa_mask", self.sa_sets["u2"], sa.masked)
                self.sa_sets["u3"] = sa.u3()
                if len(sa.masked) < sa.t:
                    raise SecAggAbort("too few masked inputs")
                self._stage("sa_unmask", self.sa_sets["u3"], sa.reveals)
            except SecAggAbort:
                info["aborted"] = True
            finally:
                self.phase = "aggregating"
        info.update({k: len(v) for k, v in self.sa_sets.items()}, t=sa.t,
                    recovered=sorted(set(self.sa_sets.get("u2", []))
                                     - set(self.sa_sets.get("u3", []))),
                    arrived=sorted(sa.masked) if not info["aborted"] else [],
                    bytes=sa.bytes_up())
        total = None
        if not info["aborted"]:
            try:
                total = sa.finish()
            except SecAggAbort:
                info["aborted"], info["arrived"] = True, []
        if self.dp.enabled:   # an aborted round still releases noise
            return self.mech.release(np.zeros(self.model.n_params) if total is None
                                     else total), info
        if total is None:
            return None, info
        return total[:-1] / total[-1], info

    def run(self) -> dict:
        with self.cond:
            self.cond.wait_for(lambda: self.scaler is not None)
        sampling = "poisson" if self.dp.enabled else self.cfg.sampling
        for r in range(1, self.cfg.rounds + 1):
            t0 = time.monotonic()
            with self.cond:
                self.round = r
                if self.rota is not None:
                    self.selected = set(self.rota.cohort(r))
                else:
                    idx = sample_clients(self.rng, list(range(len(self.expected))),
                                         self.cfg.client_frac, sampling)
                    self.selected = {self.expected[i] for i in idx}
                self.received = {}
            if self.cfg.secure_agg:
                update, info = self._secure_round()
                if update is not None:
                    self.theta = self.server_opt.step(self.theta, update)
                self._log_round(r, t0, info["arrived"], info["bytes"],
                                secure_agg={k: info[k] for k in
                                            ("u1", "u2", "u3", "t", "recovered", "aborted")
                                            if k in info})
                continue
            with self.cond:
                self._stage("training", self.selected, self.received)
                arrived = dict(self.received)
                self.phase = "aggregating"
            survivors = sorted(arrived)
            mat = (np.array([arrived[c][0] for c in survivors]) if survivors
                   else np.zeros((0, self.model.n_params)))
            weights = np.array([arrived[c][1] for c in survivors], dtype=float)
            if self.dp.enabled:
                total = (clip_rows(mat, self.dp.clip_norm)[0].sum(axis=0) if survivors
                         else np.zeros(self.model.n_params))
                self.theta = self.server_opt.step(self.theta, self.mech.release(total))
            elif survivors:
                update = aggregate(self.cfg.aggregator, mat,
                                   weights if self.cfg.weighted else None,
                                   **self.cfg.aggregator_kwargs)
                self.theta = self.server_opt.step(self.theta, update)
            self._log_round(r, t0, survivors, int(mat.size * 8))

        with self.cond:
            self.phase = "evaluating"
            self.cond.notify_all()
            self.cond.wait_for(lambda: set(self.evals) >= set(self.expected),
                               timeout=self.eval_timeout)
            self.result = self._finish()
            self.phase = "done"
            self.cond.notify_all()
        self.log({"event": "done", **{k: v for k, v in self.result.items()
                                      if k != "theta" and not isinstance(v, (list, dict))}})
        return self.result

    def _log_round(self, r: int, t0: float, arrived: list[str], upload: int, **extra) -> None:
        rec = {"event": "round", "round": r, "selected": len(self.selected),
               "arrived": len(arrived), "stragglers": sorted(self.selected - set(arrived)),
               "seconds": round(time.monotonic() - t0, 4), "upload_bytes": upload,
               "epsilon": self.mech.epsilon() if self.mech else None, **extra}
        self.history.append(rec)
        self.log(rec)

    def _finish(self) -> dict:
        evals = {c: e for c, e in self.evals.items()}
        val = sum(np.asarray(e["val_counts"]) for e in evals.values())
        threshold = select_threshold(val)
        k = int(np.argmin(np.abs(THRESHOLD_GRID - threshold)))
        test = sum(np.asarray(e["test_counts"]) for e in evals.values())
        per_school = {c: float(f1_from_counts(np.asarray(e["test_counts"])[k:k + 1])[0])
                      for c, e in evals.items()}
        tp, fp, fn, tn = test[k]
        pos = sum(np.asarray(e["hist_pos"]) for e in evals.values())
        neg = sum(np.asarray(e["hist_neg"]) for e in evals.values())
        f1s = np.array(list(per_school.values()))
        out = {
            "threshold": threshold, "auroc": auroc_from_histograms(pos, neg),
            "f1": float(f1_from_counts(test[k:k + 1])[0]),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "accuracy": float((tp + tn) / test[k].sum()),
            "worst_f1": float(f1s.min()) if len(f1s) else float("nan"),
            "mean_f1": float(f1s.mean()) if len(f1s) else float("nan"),
            "n_evaluated": len(evals), "rounds": self.cfg.rounds,
            "per_school_f1": per_school,
            "theta": encode(self.theta),
        }
        if self.mech:
            out["epsilon"] = self.mech.epsilon()
            out["delta"] = self.dp.target_delta
            out["mechanism"] = self.dp.mechanism
        return out


def _local_dict(cfg: FLConfig) -> dict:
    from dataclasses import asdict

    return asdict(cfg.local)


# ---------------------------------------------------------------------- HTTP layer

def make_handler(coord: Coordinator):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep stdout for the JSON round log
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/task":
                self._send(200, coord.task(q["client_id"], float(q.get("wait", 10.0))))
            elif url.path == "/status":
                self._send(200, {"phase": coord.phase, "round": coord.round,
                                 "registered": len(coord.registered),
                                 "expected": len(coord.expected)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            b = self._body()
            if self.path == "/register":
                self._send(200, coord.register(b["client_id"], b["n_train"], b["n"],
                                               b["s1"], b["s2"]))
            elif self.path == "/update":
                self._send(200, coord.submit_update(b["client_id"], b["round"], b["delta"],
                                                    b["n_train"]))
            elif self.path == "/sa":
                self._send(200, coord.submit_secagg(b["client_id"], b["round"], b["stage"], b))
            elif self.path == "/eval":
                self._send(200, coord.submit_eval(b["client_id"], b))
            else:
                self._send(404, {"error": "not found"})

    return Handler


def serve(coord: Coordinator, host: str = "0.0.0.0", port: int = 8000):
    """Start the HTTP server in a background thread; returns (server, actual_port)."""
    httpd = ThreadingHTTPServer((host, port), make_handler(coord))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]
