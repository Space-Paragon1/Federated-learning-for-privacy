"""Command-line interface: ``fedpriv <command> [options]``.

Commands
--------
  data         generate the synthetic student dataset
  oulad        build the federated OULAD table from the downloaded CSVs
  serve        run the federated server over HTTP
  school       run one school as a client process
  split        write one CSV per school for a networked deployment
  net-demo     server plus one subprocess per school, locally
  train        run one federated training job (YAML config + flag overrides)
  centralized  train the pooled-data baseline
  experiment   run the full multi-seed experiment suite
  privacy      ε for a given noise level, or the noise needed for a target ε
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fedpriv.config import load_config, set_dotted
from fedpriv.fl.trainer import FLConfig


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, help="YAML config (see configs/)")
    p.add_argument("--data", type=Path, default=None, help="student CSV (default: synthetic)")
    flags = {
        "--rounds": ("rounds", int), "--client-frac": ("client_frac", float),
        "--dropout": ("dropout", float), "--aggregator": ("aggregator", str),
        "--seed": ("seed", int), "--model": ("model", str),
        "--local-steps": ("local.steps", int), "--lr": ("local.lr", float),
        "--batch-size": ("local.batch_size", int), "--fedprox-mu": ("local.fedprox_mu", float),
        "--noise-multiplier": ("dp.noise_multiplier", float),
        "--clip-norm": ("dp.clip_norm", float), "--target-epsilon": ("dp.target_epsilon", float),
        "--target-delta": ("dp.target_delta", float),
        "--dp-mechanism": ("dp.mechanism", str),
        "--server-opt": ("server_opt", str), "--server-lr": ("server_lr", float),
        "--compression-bits": ("compression.bits", int),
    }
    for flag, (dest, typ) in flags.items():
        p.add_argument(flag, dest=dest, type=typ, default=None)
    p.add_argument("--dp", action="store_true",
                   help="enable school-level DP (--dp-mechanism poisson | cyclic | tree)")
    p.add_argument("--dp-sgd", action="store_true", help="enable student-level DP-SGD")
    p.add_argument("--compress", action="store_true", help="enable QSGD compression")
    p.add_argument("--secure-agg", action="store_true",
                   help="secure aggregation: the server only learns the sum of updates")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set local.dp_sgd.noise_multiplier=1.2")
    p.add_argument("--out", type=Path, help="write the result JSON here")


def _build_config(args: argparse.Namespace) -> FLConfig:
    cfg = load_config(args.config) if args.config else FLConfig()
    for key, value in vars(args).items():
        direct = {"rounds", "client_frac", "dropout", "aggregator", "seed", "model",
                  "server_opt", "server_lr"}
        if ("." in key or key in direct) and value is not None:
            set_dotted(cfg, key, value)
    if (args.dp or getattr(args, "dp.target_epsilon") is not None
            or getattr(args, "dp.mechanism") is not None):
        cfg.dp.enabled = True
    if args.dp_sgd:
        cfg.local.dp_sgd.enabled = True
    if args.compress or getattr(args, "compression.bits") is not None:
        cfg.compression.enabled = True
    if args.secure_agg:
        cfg.secure_agg = True
    for item in args.set:
        key, _, value = item.partition("=")
        set_dotted(cfg, key, value)
    return cfg


def cmd_train(args: argparse.Namespace) -> None:
    from fedpriv.data import load_dataset
    from fedpriv.fl import run_federated
    from fedpriv.utils import dump_json

    cfg = _build_config(args)
    ds = load_dataset(args.data, seed=cfg.seed)
    print(ds.summary())
    result = run_federated(ds, cfg, verbose=True)
    f = result.final
    print("\nFinal (test set, threshold chosen federatedly on validation data)")
    print(f"  AUROC {f['auroc']:.3f}   AUPRC {f['auprc']:.3f}   F1 {f['f1']:.3f} "
          f"(threshold {f['threshold']:.2f})   Brier {f['brier']:.3f}")
    print(f"  per-school F1: worst {f['worst_f1']:.3f}  mean {f['mean_f1']:.3f}  "
          f"best {f['best_f1']:.3f}")
    if result.personalized:
        pz = result.personalized
        print(f"  personal models (Ditto): AUROC {pz['auroc']:.3f}   per-school F1 worst "
              f"{pz['worst_f1']:.3f}  mean {pz['mean_f1']:.3f}")
    if result.privacy.get("enabled"):
        pr = result.privacy
        print(f"  school-level DP ({pr['mechanism']}): (ε={pr['epsilon']:.2f}, "
              f"δ={pr['delta']:g}) with σ={pr['noise_multiplier']:.3f}, C={pr['clip_norm']}")
    if "student_level" in result.privacy:
        sl = result.privacy["student_level"]
        print(f"  student-level DP: (ε={sl['epsilon_max']:.2f}, δ={sl['delta']:g}) worst case")
    print(f"  communication: {result.system['total_comm_bytes'] / 1024:.1f} KiB")
    if args.out:
        dump_json(result.to_dict(), args.out)
        print(f"Saved {args.out}")


def cmd_centralized(args: argparse.Namespace) -> None:
    from fedpriv.data import load_dataset
    from fedpriv.experiments.centralized import run_centralized

    res = run_centralized(load_dataset(args.data, seed=args.seed), seed=args.seed)
    f = res["final"]
    print(f"Centralized baseline: AUROC {f['auroc']:.3f}  AUPRC {f['auprc']:.3f}  "
          f"F1 {f['f1']:.3f}  (threshold {f['threshold']:.2f})")


def cmd_experiment(args: argparse.Namespace) -> None:
    from fedpriv.experiments.suite import run_suite

    run_suite(out_dir=args.out_dir, seeds=args.seeds, quick=args.quick, rounds=args.rounds,
              data=args.data, plots=not args.no_plots, only=args.only)


def cmd_privacy(args: argparse.Namespace) -> None:
    from fedpriv.privacy.accountant import calibrate_noise_multiplier, compute_epsilon

    if args.target_epsilon is not None:
        sigma = calibrate_noise_multiplier(args.target_epsilon, args.q, args.rounds, args.delta)
        print(f"noise multiplier σ = {sigma:.4f} gives ε ≤ {args.target_epsilon} "
              f"(q={args.q}, rounds={args.rounds}, δ={args.delta:g})")
    else:
        eps = compute_epsilon(args.q, args.sigma, args.rounds, args.delta)
        print(f"ε = {eps:.4f}  (σ={args.sigma}, q={args.q}, rounds={args.rounds}, δ={args.delta:g})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fedpriv", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data", help="generate synthetic data", add_help=False)
    sub.add_parser("oulad", help="build the OULAD table from downloaded CSVs", add_help=False)
    for name, text in [("serve", "federated server over HTTP"), ("school", "one school client"),
                       ("split", "one CSV per school"), ("net-demo", "networked run, locally")]:
        sub.add_parser(name, help=text, add_help=False)

    p_train = sub.add_parser("train", help="run one federated training job")
    _add_train_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_c = sub.add_parser("centralized", help="pooled-data baseline")
    p_c.add_argument("--data", type=Path, default=None)
    p_c.add_argument("--seed", type=int, default=42)
    p_c.set_defaults(func=cmd_centralized)

    p_e = sub.add_parser("experiment", help="full multi-seed experiment suite")
    p_e.add_argument("--seeds", type=int, default=5)
    p_e.add_argument("--rounds", type=int, default=30)
    p_e.add_argument("--quick", action="store_true", help="2 seeds, smaller sweeps")
    p_e.add_argument("--no-plots", action="store_true")
    p_e.add_argument("--only", nargs="*", default=None, help="run only these experiment names")
    p_e.add_argument("--data", type=Path, default=None)
    p_e.add_argument("--out-dir", type=Path, default=Path("results"))
    p_e.set_defaults(func=cmd_experiment)

    p_p = sub.add_parser("privacy", help="privacy budget calculator")
    p_p.add_argument("--q", type=float, default=0.5, help="sampling rate per round")
    p_p.add_argument("--rounds", type=int, default=30)
    p_p.add_argument("--delta", type=float, default=1e-5)
    group = p_p.add_mutually_exclusive_group(required=True)
    group.add_argument("--sigma", type=float, help="noise multiplier → report ε")
    group.add_argument("--target-epsilon", type=float, help="target ε → report σ")
    p_p.set_defaults(func=cmd_privacy)

    argv = sys.argv[1:] if argv is None else argv
    net = {"serve": "cmd_serve", "school": "cmd_school", "split": "cmd_split",
           "net-demo": "cmd_demo"}
    if argv and argv[0] in net:
        from fedpriv.net import launch

        getattr(launch, net[argv[0]])(argv[1:])
        return
    if argv and argv[0] == "oulad":
        from fedpriv.data.oulad import main as oulad_main

        oulad_main(argv[1:])
        return
    if argv and argv[0] == "data":
        from fedpriv.data.synthetic import main as data_main

        data_main(argv[1:])
        return
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
