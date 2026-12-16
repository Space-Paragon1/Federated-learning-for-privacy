"""A school as a standalone process: it holds its own records and only ever
sends sufficient statistics, model updates and aggregate evaluation counts."""
from __future__ import annotations

import time

import numpy as np

from fedpriv.data.dataset import ClientSplit
from fedpriv.fl.client import DPSGDConfig, LocalTrainConfig, local_update
from fedpriv.metrics.classification import confusion_counts
from fedpriv.models import build_model
from fedpriv.net.protocol import decode, encode, get_json, post_json, score_histograms
from fedpriv.net.secagg import SecAggClient, encode_words
from fedpriv.privacy.dp import clip_by_l2
from fedpriv.privacy.secure_aggregation import SecAggAbort


class SchoolClient:
    def __init__(self, server: str, client_id: str, split: ClientSplit, seed: int = 0,
                 straggle_s: float = 0.0, log=None):
        self.server = server.rstrip("/")
        self.cid = str(client_id)
        self.raw = split
        self.rng = np.random.default_rng(seed)
        self.straggle_s = straggle_s
        self.log = log or (lambda msg: None)
        self.rounds_trained = 0
        self.secagg: dict[int, tuple[SecAggClient, np.ndarray]] = {}

    def run(self) -> dict:
        x = self.raw.x_train
        reg = post_json(f"{self.server}/register", {
            "client_id": self.cid, "n_train": int(len(self.raw.y_train)), "n": int(len(x)),
            "s1": x.sum(axis=0).tolist(), "s2": (x ** 2).sum(axis=0).tolist()})
        if not reg.get("ok"):
            raise RuntimeError(reg.get("error", "registration refused"))
        model = build_model(reg["model"], x.shape[1], **reg["model_kwargs"])
        local = reg["local"]
        local_cfg = LocalTrainConfig(**{**local, "dp_sgd": DPSGDConfig(**local["dp_sgd"])})
        split = None
        while True:
            task = get_json(f"{self.server}/task?client_id={self.cid}&wait=10")
            status = task["status"]
            if status == "done":
                return task["result"]
            if status == "wait":
                continue
            if status.startswith("sa_"):
                self._secagg_step(task)
                continue
            if split is None:
                split = _scale(self.raw, task["scaler"])
            theta = decode(task["theta"])
            if status == "train":
                delta = local_update(model, theta, split.x_train, split.y_train, local_cfg,
                                     self.rng)
                if "secagg" in task:
                    self._secagg_start(task, delta, len(split.y_train))
                    continue
                if self.straggle_s:
                    time.sleep(self.straggle_s)
                post_json(f"{self.server}/update", {
                    "client_id": self.cid, "round": task["round"], "delta": encode(delta),
                    "n_train": int(len(split.y_train))})
                self.rounds_trained += 1
                self.log(f"{self.cid}: round {task['round']} sent")
            elif status == "eval":
                p_val = model.predict_proba(theta, split.x_val)
                p_test = model.predict_proba(theta, split.x_test)
                pos, neg = score_histograms(split.y_test, p_test)
                post_json(f"{self.server}/eval", {
                    "client_id": self.cid,
                    "val_counts": confusion_counts(split.y_val, p_val).tolist(),
                    "test_counts": confusion_counts(split.y_test, p_test).tolist(),
                    "hist_pos": pos, "hist_neg": neg})


    # ---------------------------------------------------------------- secure aggregation
    def _post_sa(self, rnd: int, stage: str, **payload) -> None:
        post_json(f"{self.server}/sa", {"client_id": self.cid, "round": rnd, "stage": stage,
                                        **payload})

    def _secagg_start(self, task: dict, delta: np.ndarray, n: int) -> None:
        """Turn the update into what the server may sum, then advertise keys."""
        mode = task["secagg"]
        if mode["mode"] == "dp":
            vec = clip_by_l2(delta, mode["clip"])
        elif mode["mode"] == "weighted":
            vec = np.append(delta * n, float(n))
        else:
            vec = np.append(delta, 1.0)
        sac = SecAggClient(self.cid, task["round"])
        self.secagg = {task["round"]: (sac, vec)}
        self._post_sa(task["round"], "keys", **sac.advertise())
        self.rounds_trained += 1

    def _secagg_step(self, task: dict) -> None:
        rnd = task["round"]
        if rnd not in self.secagg:
            return
        sac, vec = self.secagg[rnd]
        try:
            if task["status"] == "sa_share":
                self._post_sa(rnd, "shares", cts=sac.share_keys(task["peers"], task["t"]))
            elif task["status"] == "sa_mask":
                if self.straggle_s:            # drop out after sharing keys
                    time.sleep(self.straggle_s)
                y = sac.masked_input(vec, task["u2"], task["inbox"])
                self._post_sa(rnd, "masked", y=encode_words(y))
            elif task["status"] == "sa_unmask":
                self._post_sa(rnd, "unmask", **sac.unmask(task["u3"]))
        except SecAggAbort as exc:
            self.log(f"{self.cid}: round {rnd} secure aggregation refused: {exc}")
            self.secagg.pop(rnd, None)


def _scale(split: ClientSplit, scaler: dict) -> ClientSplit:
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])

    def z(x):
        return (x - mean) / std

    return ClientSplit(z(split.x_train), split.y_train, z(split.x_val), split.y_val,
                       z(split.x_test), split.y_test, split.groups_test)
