"""Run the paper experiments after downloading the original datasets."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("eth80", "leaf", "squid", "starlight", "ppmnist"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--periodic-jobs", type=int, default=1)
    p.add_argument("--periodic-device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    for name in ("eth80", "leaf", "squid", "starlight", "ppmnist"):
        if not getattr(args, name).exists():
            p.error(f"Dataset path does not exist: {getattr(args, name)}")

    def run(*arguments):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rotation_invariants.cli",
                "--threads",
                str(args.threads),
                *map(str, arguments),
            ],
            check=True,
        )

    for dataset in ("eth80", "leaf"):
        output = args.output / dataset
        for entries in (128, 768):
            run(
                "extract",
                "--dataset",
                dataset,
                "--data",
                getattr(args, dataset),
                "--output",
                output,
                "--entries",
                entries,
            )
            run(
                "classify",
                "--dataset",
                dataset,
                "--output",
                output,
                "--entries",
                entries,
            )
    run("summary", "--output", args.output)
    run("cluster", "--data", args.squid, "--output", args.output / "squid-clustering")
    run("neighbors", "--data", args.squid, "--output", args.output / "squid-neighbors")
    for dataset in ("starlight", "ppmnist"):
        run(
            "periodic",
            "--dataset",
            dataset,
            "--data",
            getattr(args, dataset),
            "--output",
            args.output / dataset,
            "--device",
            "cpu" if dataset == "starlight" else args.periodic_device,
            "--jobs",
            args.periodic_jobs,
        )
    run("signals", "--output", args.output / "signals")


if __name__ == "__main__":
    main()
