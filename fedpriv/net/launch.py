"""Command-line entry points for the networked deployment.

    fedpriv split  --out-dir data/schools            # one CSV per school
    fedpriv serve  --clients 20 --rounds 30          # the coordinator
    fedpriv school --server http://host:8000 --data data/schools/school_03.csv
    fedpriv net-demo --clients 8 --rounds 10         # all of the above, locally

Each school process reads only its own CSV and splits it into train,
validation and test sets itself, so no record ever exists outside the
process that owns it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fedpriv.data.dataset import ClientSplit, _stratified_indices
from fedpriv.data.synthetic import CLIENT, FEATURES, LABEL, SENSITIVE


def write_school_files(out_dir: Path, csv: Path | None = None, n_clients: int | None = None,
                       seed: int = 42) -> list[Path]:
    """Split the student table into one file per school (``school_<id>.csv``)."""
    if csv is None:
        from fedpriv.data.synthetic import SyntheticConfig, generate

        cfg = SyntheticConfig(seed=seed, **({"n_clients": n_clients} if n_clients else {}))
        df = generate(cfg)
    else:
        df = pd.read_csv(csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for cid, g in df.groupby(CLIENT):
        p = out_dir / f"school_{int(cid):02d}.csv"
        g.to_csv(p, index=False)
        paths.append(p)
    return paths


def local_split(df: pd.DataFrame, seed: int, features: list[str] | None = None,
                val_frac: float = 0.1, test_frac: float = 0.2) -> ClientSplit:
    """One school's own stratified train/val/test split (raw, unstandardized)."""
    features = features or [f for f in FEATURES if f in df.columns]
    x = df[features].to_numpy(dtype=float)
    y = df[LABEL].to_numpy(dtype=float)
    tr, va, te = _stratified_indices(y, val_frac, test_frac, np.random.default_rng(seed))
    groups = {s: df[s].to_numpy()[te] for s in SENSITIVE if s in df.columns}
    return ClientSplit(x[tr], y[tr], x[va], y[va], x[te], y[te], groups)


# ---------------------------------------------------------------------- commands

def _logger(path: Path | None):
    """Print each round record as a JSON line, and append it to ``path`` if given."""
    fh = path.open("a") if path else None

    def log(rec: dict) -> None:
        line = json.dumps({"ts": round(time.time(), 3), **rec})
        print(line, flush=True)
        if fh:
            fh.write(line + "\n")
            fh.flush()
    return log


def cmd_split(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="fedpriv split")
    p.add_argument("--out-dir", type=Path, default=Path("data/schools"))
    p.add_argument("--data", type=Path, default=None, help="student CSV (default: synthetic)")
    p.add_argument("--clients", type=int, default=None)
    a = p.parse_args(argv)
    paths = write_school_files(a.out_dir, a.data, a.clients)
    print(f"Wrote {len(paths)} school files to {a.out_dir}")


def cmd_serve(argv: list[str]) -> None:
    from fedpriv.cli import _add_train_args, _build_config
    from fedpriv.net.server import Coordinator, serve

    p = argparse.ArgumentParser(prog="fedpriv serve")
    _add_train_args(p)
    p.add_argument("--clients", type=int, default=20, help="number of schools to expect")
    p.add_argument("--n-features", type=int, default=len(FEATURES))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--round-timeout", type=float, default=30.0)
    p.add_argument("--log-file", type=Path, default=None, help="append JSON round logs here")
    a = p.parse_args(argv)
    cfg = _build_config(a)
    coord = Coordinator(cfg, a.n_features, [str(i) for i in range(a.clients)],
                        round_timeout=a.round_timeout, log=_logger(a.log_file))
    httpd, port = serve(coord, a.host, a.port)
    print(json.dumps({"event": "listening", "port": port, "expected_clients": a.clients}),
          flush=True)
    result = coord.run()
    time.sleep(2.0)                       # let schools fetch the final "done"
    httpd.shutdown()
    if a.out:
        a.out.write_text(json.dumps(result, indent=2))


def cmd_school(argv: list[str]) -> None:
    from fedpriv.net.client import SchoolClient

    p = argparse.ArgumentParser(prog="fedpriv school")
    p.add_argument("--server", required=True)
    p.add_argument("--data", type=Path, required=True, help="this school's own CSV")
    p.add_argument("--client-id", default=None, help="default: from the file's client_id")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--straggle", type=float, default=0.0, help="seconds to sleep per round")
    a = p.parse_args(argv)
    df = pd.read_csv(a.data)
    cid = a.client_id if a.client_id is not None else str(int(df[CLIENT].iloc[0]))
    split = local_split(df, seed=a.seed + int(cid))
    _wait_for(a.server)
    result = SchoolClient(a.server, cid, split, seed=a.seed + int(cid),
                          straggle_s=a.straggle).run()
    print(json.dumps({"event": "school_done", "client_id": cid,
                      "auroc": result.get("auroc")}), flush=True)


def _wait_for(server: str, timeout: float = 60.0) -> None:
    from fedpriv.net.protocol import get_json

    t0 = time.monotonic()
    while True:
        try:
            get_json(f"{server.rstrip('/')}/status", retries=0)
            return
        except Exception:
            if time.monotonic() - t0 > timeout:
                raise
            time.sleep(0.5)


def cmd_demo(argv: list[str]) -> None:
    """Run the coordinator in this process and every school as its own subprocess."""
    from fedpriv.cli import _add_train_args, _build_config
    from fedpriv.net.server import Coordinator, serve

    p = argparse.ArgumentParser(prog="fedpriv net-demo")
    _add_train_args(p)
    p.add_argument("--clients", type=int, default=8)
    p.add_argument("--straggler", type=int, default=None,
                   help="make this school sleep past the round deadline")
    p.add_argument("--round-timeout", type=float, default=20.0)
    p.add_argument("--log-file", type=Path, default=None, help="append JSON round logs here")
    a = p.parse_args(argv)
    cfg = _build_config(a)
    with tempfile.TemporaryDirectory() as tmp:
        files = write_school_files(Path(tmp), a.data, a.clients)
        coord = Coordinator(cfg, len(FEATURES), [str(i) for i in range(len(files))],
                            round_timeout=a.round_timeout, log=_logger(a.log_file))
        httpd, port = serve(coord, "127.0.0.1", 0)
        procs = []
        for i, f in enumerate(files):
            cmd = [sys.executable, "-m", "fedpriv", "school", "--server",
                   f"http://127.0.0.1:{port}", "--data", str(f), "--client-id", str(i)]
            if a.straggler == i:
                cmd += ["--straggle", str(a.round_timeout + 1)]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL))
        result = coord.run()
        for pr in procs:
            pr.wait(timeout=120)
        httpd.shutdown()
    print(f"\n{len(files)} school processes, {cfg.rounds} rounds over HTTP: "
          f"AUROC {result['auroc']:.3f}  F1 {result['f1']:.3f}  "
          f"worst-school F1 {result['worst_f1']:.3f}  (threshold {result['threshold']:.2f})")
    if cfg.secure_agg:
        rec = sum(len(r["secure_agg"]["recovered"]) for r in coord.history)
        aborted = sum(r["secure_agg"]["aborted"] for r in coord.history)
        print(f"secure aggregation: server saw only masked vectors; {rec} dropout(s) "
              f"recovered from Shamir shares, {aborted} round(s) aborted")
    if "epsilon" in result:
        print(f"school-level DP: ε = {result['epsilon']:.2f}")
    if a.out:
        a.out.write_text(json.dumps(result, indent=2))
