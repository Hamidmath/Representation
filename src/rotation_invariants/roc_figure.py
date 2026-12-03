"""Illustrate the reverse complement of the radial signals of a fish and a car."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from shapely.geometry import Polygon

from ._contours import trace_contour
from .discretization import _outline, _sample
from .io import protocol, source_bytes


CAR = "car5-090-180-contour.png"
INK = "#172A38"
BLUE = "#2474B4"
GRID = "#D7E0E5"
FILLS = ((INK, "#B0BCC3"), (BLUE, "#95C3EB"))
ANGLES = np.arange(0, 2 * np.pi, np.pi / 4)
ANGLE_LABELS = (
    "$0$",
    r"$\pi/4$",
    r"$\pi/2$",
    r"$3\pi/4$",
    r"$\pi$",
    r"$5\pi/4$",
    r"$3\pi/2$",
    r"$7\pi/4$",
)


def car_polygon(data):
    paths = list(Path(data).rglob(CAR))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {CAR} under {data}")
    row = next(r for r in protocol("eth80")["sources"] if Path(r["file"]).name == CAR)
    raw = source_bytes({CAR: paths[0]}, row)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    points, _ = trace_contour(image)
    points = points.astype(float)
    points[:, 1] *= -1
    polygon = Polygon(points)
    center = np.asarray(polygon.centroid.coords[0])
    points -= center
    points /= np.max(np.linalg.norm(points, axis=1))
    return Polygon(points)


def profiles(polygon, samples):
    theta = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    f = np.array([_sample(polygon, t) for t in theta])
    roc = 1.0 - np.array([_sample(polygon, t) for t in (-theta) % (2 * np.pi)])
    if not (np.isfinite(f).all() and np.isfinite(roc).all()):
        raise ValueError("A sampling ray did not intersect the outline")
    return theta, f, roc


def plot_polar(ax, theta, f, roc):
    width = 2 * np.pi / len(theta)
    for values, (edge, fill) in ((roc, FILLS[1]), (f, FILLS[0])):
        ax.bar(
            theta,
            values,
            width=width,
            align="edge",
            bottom=0,
            facecolor=fill,
            edgecolor=edge,
            linewidth=0.35,
            alpha=0.30,
            zorder=2,
        )
    for values, (edge, _) in ((roc, FILLS[1]), (f, FILLS[0])):
        for t, value in zip(theta, values, strict=True):
            arc = np.linspace(t, t + width, 5)
            ax.plot(arc, np.full_like(arc, value), color=edge, lw=1.05, zorder=3)
    ax.set_ylim(0, 1.06)
    ax.set_xticks(ANGLES, ANGLE_LABELS)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "", "", "$1$"])
    ax.set_rlabel_position(90)
    ax.tick_params(axis="x", pad=2.5, labelsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.9)
    ax.spines["polar"].set_color("#8C9CA6")
    ax.spines["polar"].set_linewidth(0.8)
    ax.set_axisbelow(True)


def plot_signal(ax, theta, f, roc):
    width = 2 * np.pi / len(theta)
    for values, (edge, fill) in ((roc, FILLS[1]), (f, FILLS[0])):
        ax.bar(
            theta,
            values,
            width=width,
            align="edge",
            color=fill,
            edgecolor=edge,
            linewidth=0.3,
            alpha=0.30,
            zorder=2,
        )
    for values, (edge, _) in ((roc, FILLS[1]), (f, FILLS[0])):
        segments = [
            [(t, value), (t + width, value)]
            for t, value in zip(theta, values, strict=True)
        ]
        ax.add_collection(
            LineCollection(segments, colors=edge, linewidths=1.2, zorder=3)
        )
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(
        np.arange(0, 2 * np.pi + 0.01, np.pi / 2),
        ["$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
    )
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel(r"$\theta$ (radians)", labelpad=4)
    ax.grid(axis="both", color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color="#82919A", pad=3, labelcolor=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8C9CA6")
    ax.spines[["left", "bottom"]].set_linewidth(0.8)


def generate(squid, eth80, output):
    """Generate the paper's horizontal SQUID and ETH-80 reverse-complement figure."""
    data = (
        ("SQUID fish (kk53)", profiles(_outline(squid, 53), 50)),
        ("ETH-80 (car5)", profiles(car_polygon(eth80), 100)),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        fig = plt.figure(figsize=(11.5, 3.5), facecolor="white")
        gs = fig.add_gridspec(
            1,
            4,
            width_ratios=(1, 1.2, 1, 1.2),
            left=0.045,
            right=0.985,
            bottom=0.20,
            top=0.71,
            wspace=0.40,
        )
        for i, (title, (theta, f, roc)) in enumerate(data):
            polar_ax = fig.add_subplot(gs[0, 2 * i], projection="polar")
            signal_ax = fig.add_subplot(gs[0, 2 * i + 1])
            plot_polar(polar_ax, theta, f, roc)
            plot_signal(signal_ax, theta, f, roc)
            left = polar_ax.get_position().x0
            right = signal_ax.get_position().x1
            fig.text(
                (left + right) / 2,
                0.86,
                title,
                ha="center",
                fontweight="semibold",
                fontsize=12,
            )
            fig.text(
                (left + right) / 2,
                0.79,
                rf"$m={len(theta)}$",
                ha="center",
                fontsize=11,
                color=INK,
            )
        fig.add_artist(
            Line2D(
                [0.515, 0.515],
                [0.15, 0.83],
                transform=fig.transFigure,
                color=GRID,
                lw=0.9,
            )
        )
        handles = [
            Line2D([], [], color=INK, lw=2.2, label=r"$f(\theta)$"),
            Line2D([], [], color=BLUE, lw=2.2, label=r"$\mathrm{RoC}(f)(\theta)$"),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 1.0),
            fontsize=11,
            columnspacing=2.3,
            handlelength=2.7,
        )
        stem = "fish_car_radial_overlay_horizontal"
        fig.savefig(output / f"{stem}.pdf", facecolor="white")
        fig.savefig(output / f"{stem}.png", facecolor="white", dpi=240)
        plt.close(fig)
