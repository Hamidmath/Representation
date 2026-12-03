"""Run all paper experiments, or choose one experiment by name."""

import argparse
from pathlib import Path
import subprocess
import sys


SHAPE_EXPERIMENTS = {
    "eth80-compact": ("eth80", 128),
    "eth80-neural": ("eth80", 768),
    "leaf-compact": ("leaf", 128),
    "leaf-neural": ("leaf", 768),
}
DATASET_FOLDERS = {
    "eth80": "eth80-contours",
    "leaf": "leaf-scans",
    "squid": "SQUID",
    "starlight": "StarLightCurves",
    "ppmnist": "MNIST",
}
EXPERIMENTS = (
    *SHAPE_EXPERIMENTS,
    "squid-clustering",
    "squid-neighbors",
    "squid-discretization",
    "starlight",
    "ppmnist",
    "signals",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "experiment", nargs="?", default="all", choices=("all", *EXPERIMENTS)
    )
    p.add_argument("--data-root", type=Path, default=Path("data"))
    for name in DATASET_FOLDERS:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--periodic-jobs", type=int, default=1)
    p.add_argument("--periodic-device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()

    chosen = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    data = {
        name: getattr(args, name) or args.data_root / folder
        for name, folder in DATASET_FOLDERS.items()
    }
    if args.starlight is None and not data["starlight"].exists():
        archive = args.data_root / "StarLightCurves.zip"
        if archive.is_file():
            data["starlight"] = archive

    required = set()
    for experiment in chosen:
        if experiment in SHAPE_EXPERIMENTS:
            required.add(SHAPE_EXPERIMENTS[experiment][0])
        elif experiment.startswith("squid-"):
            required.add("squid")
            if experiment == "squid-discretization":
                required.add("eth80")
        elif experiment in ("starlight", "ppmnist"):
            required.add(experiment)
    for name in sorted(required):
        if not data[name].exists():
            p.error(
                f"Dataset path does not exist: {data[name]} (use --{name} to override)"
            )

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

    shape_experiments = [e for e in chosen if e in SHAPE_EXPERIMENTS]
    for experiment in shape_experiments:
        dataset, entries = SHAPE_EXPERIMENTS[experiment]
        output = args.output / dataset
        run(
            "extract",
            "--dataset",
            dataset,
            "--data",
            data[dataset],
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
    if shape_experiments:
        run("summary", "--output", args.output)

    for experiment in chosen:
        if experiment == "squid-clustering":
            run(
                "cluster", "--data", data["squid"], "--output", args.output / experiment
            )
        elif experiment == "squid-neighbors":
            run(
                "neighbors",
                "--data",
                data["squid"],
                "--output",
                args.output / experiment,
            )
        elif experiment == "squid-discretization":
            run(
                "discretization",
                "--data",
                data["squid"],
                "--eth80",
                data["eth80"],
                "--output",
                args.output / experiment,
            )
        elif experiment in ("starlight", "ppmnist"):
            run(
                "periodic",
                "--dataset",
                experiment,
                "--data",
                data[experiment],
                "--output",
                args.output / experiment,
                "--device",
                "cpu" if experiment == "starlight" else args.periodic_device,
                "--jobs",
                args.periodic_jobs,
            )
        elif experiment == "signals":
            run("signals", "--output", args.output / "signals")


if __name__ == "__main__":
    main()
