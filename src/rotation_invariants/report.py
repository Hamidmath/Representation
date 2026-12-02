"""Generate the shape-classification tables and comparison figures."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.transforms import Bbox, blended_transform_factory
import numpy as np
from .io import write_csv

METHOD_NAMES = {
    "combined": "Combined sketch",
    "boundary_sketch": "Boundary sketch",
    "radial_sketch": "Radial sketch",
    "max_filter": "Max-filter bank",
    "full_bispectrum": "Full bispectrum",
    "zernike": "Zernike magnitudes",
    "zahn_fourier": "Fourier amplitudes",
    "zahn_fourier_sampled": "Fourier amplitudes (128 samples)",
}
DATASETS = {"eth80": "ETH-80", "leaf": "Swedish Leaf"}
# Scores reported in Tables 1 and 2 of Liu et al., BézierFormer (2026).
LITERATURE = {
    "eth80": (88.51, 82.55, 88.02, 91.09),
    "leaf": (50.23, 59.21, 81.53, 84.55),
}
LITERATURE_NAMES = (
    "CNN (mask)",
    "ViT (mask)",
    "BézierFormer (T=0.6)",
    "BézierFormer (best)",
)


COMPACT_NAMES = {
    method: name
    for method, name in METHOD_NAMES.items()
    if method != "zahn_fourier_sampled"
}
PANELS = (("ETH-80", "(Entire dataset)"), ("Swedish Leaf", "(Original scans)"))
NEURAL_NAMES = (
    r"$\mathrm{CNN}_m$",
    r"$\mathrm{ViT}_m$",
    "BézierFormer ($T=0.6$)",
    "BézierFormer (best)",
    "Combined sketch + SVM (ours)",
)
OURS = len(NEURAL_NAMES) - 1
EDGE, FILL = "#2B529A", "#8EAEED"
INK, MUTED, GRID = "#19282F", "#526069", "#DCE2E5"
BOX_COLORS = {
    "combined": ("#2B529A", "#8EAEED"),
    "boundary_sketch": ("#1C7087", "#86C6D7"),
    "radial_sketch": ("#226E56", "#90CCB3"),
    "max_filter": ("#A3532B", "#EFB38A"),
    "zernike": ("#705092", "#C2A5D9"),
    "zahn_fourier": ("#924767", "#E1A3B8"),
}


def accuracy_axis(ax, limits, major_ticks, minor_ticks=()):
    ax.set_xlim(*limits)
    ax.set_xticks(major_ticks)
    ax.set_xticks(minor_ticks, minor=True)
    ax.grid(axis="x", which="both", linewidth=0.48, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=3, labelcolor=MUTED, which="both")
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def compact_panel(fig, index, data, start, width):
    title, detail = PANELS[index]
    heading = VPacker(
        children=[
            TextArea(title, textprops={"size": 8.9, "weight": "semibold"}),
            TextArea(detail, textprops={"size": 8.0}),
        ],
        align="center",
        pad=0,
        sep=1.0,
    )
    fig.add_artist(
        AnnotationBbox(
            heading,
            (start + width / 2, 0.965),
            xycoords=fig.transFigure,
            box_alignment=(0.5, 1),
            frameon=False,
            pad=0,
        )
    )
    mean_x = start + width - 0.005
    panel = Bbox.from_bounds(start, 0.132, width - 0.075, 0.676)
    bounds = panel.shrunk(0.9, 0.9).anchored("C", panel)
    dot_width = 0.12 * bounds.width
    gap = 0.025
    scale_start = bounds.x0 + dot_width + gap
    ax = fig.add_axes(
        [scale_start, bounds.y0, bounds.width - dot_width - gap, bounds.height]
    )
    lowest = min(
        (float(v.min()) for k, v in data.items() if k != "full_bispectrum"),
        default=70.0,
    )
    lower = min(70, 5 * int(lowest // 5))
    accuracy_axis(ax, (lower, 100), range(lower, 101, 5))
    ax.set_ylim(len(COMPACT_NAMES) - 0.42, -0.6)
    dot_axis = fig.add_axes([bounds.x0, bounds.y0, dot_width, bounds.height], sharey=ax)
    dot_axis.set_xlim(0, 1)
    dot_axis.tick_params(axis="x", length=0, pad=3, labelcolor=MUTED)
    dot_axis.set_yticks([])
    for spine in dot_axis.spines.values():
        spine.set_visible(False)
    dot_x = 0.5
    gap_center = (bounds.x0 + dot_x * dot_width + scale_start) / 2
    ax.annotate(
        "...",
        (gap_center, bounds.y0),
        xycoords=fig.transFigure,
        xytext=(0, -3),
        textcoords="offset points",
        ha="center",
        va="top",
        annotation_clip=False,
        color=MUTED,
        fontsize=plt.rcParams["xtick.labelsize"],
    )
    label_pos = blended_transform_factory(fig.transFigure, ax.transData)
    fig.text(
        mean_x,
        0.839,
        "Accuracy (%)",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=7.3,
    )
    if index == 0:
        fig.text(0.005, 0.839, "Method", va="center", color=MUTED, fontsize=7.3)
    best = max(data, key=lambda name: data[name].mean(), default=None)
    for y, (method, name) in enumerate(COMPACT_NAMES.items()):
        if index == 0:
            ours = method in {"combined", "boundary_sketch", "radial_sketch"}
            label = f"{name} (ours)" if ours else name
            ax.text(
                0.005,
                y,
                label,
                transform=label_pos,
                va="center",
                fontsize=8.6,
                weight="bold" if ours else "normal",
                stretch="condensed" if ours else "normal",
            )
        if method not in data:
            continue
        values = data[method]
        if method == "full_bispectrum":
            mean = values.mean()
            dot_axis.set_xticks([dot_x], [f"{mean:.0f}"])
            dot_axis.vlines(
                dot_x,
                y,
                ax.get_ylim()[0],
                colors="#9CA6AA",
                linestyles=(0, (2, 2)),
                linewidth=0.7,
            )
            dot_axis.plot(dot_x, y, "o", markersize=3.4, color="#896512")
            ax.text(
                mean_x,
                y,
                f"{mean:.0f}",
                transform=label_pos,
                ha="right",
                va="center",
                fontsize=8.4,
                color=INK,
            )
            continue
        edge, fill = BOX_COLORS[method]
        ax.boxplot(
            values,
            positions=[y],
            orientation="horizontal",
            widths=[0.58],
            whis=1.5,
            patch_artist=True,
            manage_ticks=False,
            boxprops={"facecolor": fill, "edgecolor": edge, "linewidth": 0.85},
            medianprops={"color": INK, "linewidth": 1.05},
            whiskerprops={"color": edge, "linewidth": 0.85},
            capprops={"color": edge, "linewidth": 0.85, "clip_on": False},
            flierprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": edge,
                "markersize": 2.35,
                "markeredgewidth": 0.65,
                "clip_on": False,
            },
        )
        ax.text(
            mean_x,
            y,
            f"{values.mean():.2f}",
            transform=label_pos,
            ha="right",
            va="center",
            fontsize=8.4,
            color=INK,
            weight="bold" if method == best else "normal",
            bbox={
                "boxstyle": "square,pad=0.14",
                "facecolor": "#FFE27A",
                "edgecolor": "none",
            }
            if method == best
            else None,
        )


def neural_panel(fig, start, end, title, means, split_scores, print_methods):
    ax = fig.add_axes([start + 0.016, 0.15, end - start - 0.103, 0.65])
    lowest = min(float(np.nanmin(means)), float(min(split_scores, default=100.0)))
    lower = min(45, 10 * int(lowest // 10))
    accuracy_axis(ax, (lower, 102), range(10 * int(np.ceil(lower / 10)), 101, 10))
    ax.set_ylim(len(NEURAL_NAMES) - 0.42, -0.6)
    label_pos = blended_transform_factory(fig.transFigure, ax.transData)
    mean_x = end - 0.008
    fig.text(
        (start + end) / 2,
        0.96,
        title,
        ha="center",
        va="top",
        fontsize=9.6,
        fontweight="semibold",
    )
    fig.text(
        mean_x,
        0.843,
        "Accuracy (%)",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=7.3,
    )
    if print_methods:
        fig.text(0.008, 0.843, "Method", va="center", color=MUTED, fontsize=7.3)

    best = int(np.nanargmax(means))
    for y, (name, mean) in enumerate(zip(NEURAL_NAMES, means, strict=True)):
        if print_methods:
            ax.text(
                0.008,
                y,
                name,
                transform=label_pos,
                va="center",
                fontsize=8.6,
                weight="bold" if y == OURS else "normal",
                stretch="condensed" if y == OURS else "normal",
            )
        if not np.isfinite(mean):
            continue
        if y == OURS:
            ax.boxplot(
                split_scores,
                positions=[y],
                orientation="horizontal",
                widths=0.46,
                whis=1.5,
                patch_artist=True,
                manage_ticks=False,
                boxprops={"facecolor": FILL, "edgecolor": EDGE, "linewidth": 0.85},
                medianprops={"color": INK, "linewidth": 1.05},
                whiskerprops={"color": EDGE, "linewidth": 0.85},
                capprops={"color": EDGE, "linewidth": 0.85},
                flierprops={
                    "marker": "o",
                    "markerfacecolor": "white",
                    "markeredgecolor": EDGE,
                    "markersize": 2.35,
                    "markeredgewidth": 0.65,
                },
            )
        else:
            ax.plot(
                mean,
                y,
                "o",
                markersize=3.7,
                markerfacecolor=MUTED,
                markeredgecolor=MUTED,
                markeredgewidth=0.65,
            )
        ax.text(
            mean_x,
            y,
            f"{mean:.2f}",
            transform=label_pos,
            ha="right",
            va="center",
            fontsize=8.4,
            weight="bold" if y == best else "normal",
            bbox={
                "boxstyle": "square,pad=0.14",
                "facecolor": "#FFE27A",
                "edgecolor": "none",
            }
            if y == best
            else None,
        )


def summarize(output):
    output = Path(output)
    values, tables = {}, []
    for dataset in DATASETS:
        for path in sorted((output / dataset / "models").glob("*/run*/score.json")):
            row = json.loads(path.read_text())
            if row["dataset"] != dataset or row.get("folds") != 5:
                raise ValueError(f"Incompatible result: {path}")
            key = (dataset, row["method"], row["entries"])
            values.setdefault(key, {})[row["run"]] = row["accuracy"]
    for (dataset, method, entries), runs in values.items():
        scores = list(runs.values())
        tables.append(
            dict(
                dataset=dataset,
                method=method,
                entries=entries,
                runs=len(scores),
                mean=float(np.mean(scores)),
                sample_std=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            )
        )
    if not tables:
        raise ValueError("No shape classification scores found")
    write_csv(output / "shape_accuracy.csv", tables)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.8,
            "mathtext.fontset": "dejavusans",
        }
    )
    fig = plt.figure(figsize=(7.4, 2.35), facecolor="white")
    for i, (dataset, start) in enumerate(zip(DATASETS, (0.292, 0.647), strict=True)):
        data = {
            m: np.array(list(values[dataset, m, 128].values()))
            for m in COMPACT_NAMES
            if (dataset, m, 128) in values
        }
        compact_panel(fig, i, data, start, width=0.351)
    for x in (0.287, 0.642):
        fig.add_artist(
            Line2D(
                [x, x],
                [0.085, 0.88],
                transform=fig.transFigure,
                color="black",
                linewidth=0.75,
                solid_capstyle="butt",
            )
        )
    fig.savefig(output / "empirical_classification_accuracy.pdf")
    fig.savefig(output / "empirical_classification_accuracy.png", dpi=260)
    plt.close(fig)

    neural_rows = []
    fig = plt.figure(figsize=(7.4, 1.8), facecolor="white")
    for i, ((dataset, title), start, end) in enumerate(
        zip(DATASETS.items(), (0.300, 0.649), (0.645, 0.994), strict=True)
    ):
        published = LITERATURE[dataset]
        runs = np.array(list(values.get((dataset, "combined", 768), {}).values()))
        neural_rows.extend(
            dict(
                dataset=dataset,
                method=name,
                source="published",
                mean=score,
                sample_std="",
            )
            for name, score in zip(LITERATURE_NAMES, published)
        )
        mean = float(np.mean(runs)) if len(runs) else float("nan")
        if len(runs):
            neural_rows.append(
                dict(
                    dataset=dataset,
                    method="Combined sketch + SVM",
                    source="reproduced",
                    mean=mean,
                    sample_std=float(np.std(runs, ddof=1)) if len(runs) > 1 else 0.0,
                )
            )
        neural_panel(
            fig, start, end, title, [*published, mean], runs, print_methods=(i == 0)
        )
    for x in (0.297, 0.646):
        fig.add_artist(
            Line2D(
                [x, x],
                [0.095, 0.908],
                transform=fig.transFigure,
                color="black",
                linewidth=0.75,
                solid_capstyle="butt",
            )
        )
    fig.savefig(output / "empirical_neural_classification_accuracy.pdf")
    fig.savefig(output / "empirical_neural_classification_accuracy.png", dpi=260)
    plt.close(fig)
    write_csv(output / "neural_comparison.csv", neural_rows)

    timing = []
    for dataset in DATASETS:
        folder = output / dataset / "features"
        for stem in sorted(
            {p.name.split(".shard")[0] for p in folder.glob("*.timing.npy")}
        ):
            samples = (
                np.concatenate(
                    [
                        np.load(p, allow_pickle=False)
                        for p in sorted(folder.glob(stem + ".shard*.timing.npy"))
                    ]
                )
                / 1e6
            )
            timing.append(
                dict(
                    dataset=dataset,
                    method=stem,
                    measured_views=len(samples),
                    mean_ms=float(samples.mean()),
                    median_ms=float(np.median(samples)),
                )
            )
    if timing:
        write_csv(output / "representation_time.csv", timing)
    print(f"Shape reports written to {output}")
