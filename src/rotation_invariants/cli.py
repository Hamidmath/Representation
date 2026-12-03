"""Command-line entry point for the paper experiments."""

import argparse
from math import isqrt
import os
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(
        description="Reproduce the shape and signal experiments."
    )
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("extract", "classify"):
        q = sub.add_parser(command)
        q.add_argument("--dataset", choices=("eth80", "leaf"), required=True)
        q.add_argument("--output", type=Path, required=True)
        q.add_argument("--methods", nargs="+")
        q.add_argument("--entries", type=int, choices=(128, 768), default=128)
        if command == "extract":
            q.add_argument("--data", type=Path, required=True)
            q.add_argument("--shard", type=int, default=0)
            q.add_argument("--shards", type=int, default=1)
            q.add_argument(
                "--limit", type=int, help="Extract a small subset for a smoke check"
            )
        else:
            q.add_argument("--runs", type=int, nargs="+", default=list(range(1, 21)))
    q = sub.add_parser("cluster")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--groups", type=int, nargs="+", default=list(range(1, 11)))
    q.add_argument("--sizes", type=int, nargs="+")
    q.add_argument("--methods", nargs="+")
    q = sub.add_parser("neighbors")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--queries", type=int, nargs="+", default=[366, 426])
    q = sub.add_parser("discretization")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--eth80", type=Path, required=True, help="Original ETH-80 contours")
    q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("periodic")
    q.add_argument("--dataset", choices=("starlight", "ppmnist"), required=True)
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--methods", nargs="+")
    q.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument(
        "--stage",
        choices=("all", "prepare", "distances", "cv", "refit", "noise", "report"),
        default="all",
    )
    q.add_argument("--fold", type=int, choices=range(5))
    q.add_argument("--gamma-index", type=int, choices=range(10))
    q.add_argument("--level", type=int, choices=range(8))
    q.add_argument("--tile-size", type=int, default=128)
    q = sub.add_parser("signals")
    q.add_argument("--output", type=Path, default=Path("results/signals"))
    q = sub.add_parser("summary")
    q.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Root directory containing eth80 and leaf experiment outputs",
    )
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(args.threads)
    import cv2
    import torch
    from threadpoolctl import threadpool_limits

    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        if args.command in ("extract", "classify"):
            from . import classification as c

            allowed = c.methods_for(args.dataset, args.entries)
            methods = tuple(args.methods or allowed)
            if any(m not in allowed for m in methods):
                p.error("Choose from " + ", ".join(allowed))
            if args.command == "extract":
                if not 0 <= args.shard < args.shards:
                    p.error("Require 0 <= shard < shards")
                c.extract(
                    args.dataset,
                    args.data,
                    args.output,
                    methods,
                    args.entries,
                    args.shard,
                    args.shards,
                    args.limit,
                )
            else:
                if any(not 1 <= r <= 20 for r in args.runs):
                    p.error("Run numbers must be between 1 and 20")
                c.classify(args.dataset, args.output, methods, args.entries, args.runs)
        elif args.command == "cluster":
            from . import squid

            if any(not 1 <= n <= 10 for n in args.groups):
                p.error("Group numbers must be between 1 and 10")
            if args.sizes and any(
                n < 4 or isqrt(n) ** 2 != n or n % 2 for n in args.sizes
            ):
                p.error("Clustering sizes must be even perfect squares")
            methods = tuple(args.methods or squid.CLUSTER_METHODS)
            if any(m not in squid.CLUSTER_METHODS for m in methods):
                p.error("Choose from " + ", ".join(squid.CLUSTER_METHODS))
            squid.cluster(
                args.data,
                args.output,
                groups=args.groups,
                sizes=args.sizes,
                methods=methods,
                workers=args.threads,
            )
        elif args.command == "neighbors":
            from .squid import neighbors

            neighbors(args.data, args.output, queries=args.queries)
        elif args.command == "discretization":
            from .discretization import generate
            from .roc_figure import generate as generate_roc

            generate(args.data, args.output)
            generate_roc(args.data, args.eth80, args.output)
        elif args.command == "periodic":
            from .periodic import run

            if args.jobs < 1 or args.tile_size < 1:
                p.error("--jobs and --tile-size must be positive")
            run(
                args.dataset,
                args.data,
                args.output,
                methods=args.methods,
                device=args.device,
                jobs=args.jobs,
                stage=args.stage,
                tile_size=args.tile_size,
                fold=args.fold,
                gamma_index=args.gamma_index,
                level=args.level,
            )
        elif args.command == "signals":
            from .examples import signal_example

            signal_example(args.output)
        elif args.command == "summary":
            from .report import summarize

            summarize(args.output)


if __name__ == "__main__":
    main()
