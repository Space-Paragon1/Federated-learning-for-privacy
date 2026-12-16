"""Wire format shared by the federated server and school clients.

Messages are JSON over HTTP. Parameter vectors travel as base64-encoded
little-endian float64 so they round-trip bit-exactly. Federated evaluation
never moves predictions: schools send confusion counts over the shared
threshold grid and score histograms per label, from which the server computes
F1 at the federated threshold and AUROC (exact up to the histogram bin width).
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request

import numpy as np

HIST_BINS = 1000


def encode(v: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(v, dtype="<f8").tobytes()).decode("ascii")


def decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f8").copy()


def score_histograms(y: np.ndarray, p: np.ndarray) -> tuple[list[int], list[int]]:
    edges = np.linspace(0.0, 1.0, HIST_BINS + 1)
    pos = np.histogram(p[y == 1], bins=edges)[0]
    neg = np.histogram(p[y == 0], bins=edges)[0]
    return pos.tolist(), neg.tolist()


def auroc_from_histograms(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + ½ P(tie) with scores binned; ties = same bin."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    neg_below = np.cumsum(neg) - neg
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def post_json(url: str, payload: dict, timeout: float = 30.0, retries: int = 5,
              backoff: float = 0.2) -> dict:
    """POST with exponential-backoff retries on connection errors and 5xx."""
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == retries:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(backoff * 2 ** attempt)
    raise RuntimeError("unreachable")


def get_json(url: str, timeout: float = 30.0, retries: int = 5, backoff: float = 0.2) -> dict:
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == retries:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(backoff * 2 ** attempt)
    raise RuntimeError("unreachable")
