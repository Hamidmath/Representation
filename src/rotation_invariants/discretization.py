"""Generate the SQUID radial discretization and reverse-complement illustrations."""

from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .squid import gif_image, native_retrieval_outline


def _outline(data, fish):
    paths = sorted(Path(data).rglob(f"kk{fish}.gif"))
    if len(paths) != 1:
        raise ValueError(f"Expected one kk{fish}.gif under {data}")
    image = gif_image({paths[0].name: paths[0]}, f"kk{fish}")
    raw, _, _ = native_retrieval_outline(image, f"kk{fish}")
    points = raw.astype(float).tolist()

    # Match the polygon area centroid and the two radius normalizations.
    pairs = list(zip(points, points[1:] + points[:1]))
    area = 0.5 * sum(x * v - u * y for (x, y), (u, v) in pairs)
    if abs(area) < 1e-12:
        raise ValueError(f"Degenerate contour in {paths[0]}")
    cx = cy = 0.0
    for (x, y), (u, v) in pairs:
        cross = x * v - u * y
        cx += (x + u) * cross
        cy += (y + v) * cross
    factor = 1.0 / (6.0 * area)
    cx *= factor
    cy *= factor
    centered = [[x - cx, y - cy] for x, y in points]
    radius = max((x**2 + y**2) ** 0.5 for x, y in centered)
    normalized = [[x / radius, y / radius] for x, y in centered]
    radius = max(x**2 + y**2 for x, y in normalized) ** 0.5
    polygon = Polygon([(x / radius, y / radius) for x, y in normalized])
    if not polygon.is_valid:
        raise ValueError(f"Invalid polygon in {paths[0]}")
    return polygon


def _sample(polygon, theta):
    dx, dy = np.cos(theta), np.sin(theta)
    ray = LineString([(0, 0), (1e6 * dx, 1e6 * dy)])
    inter = polygon.boundary.intersection(ray)
    if inter.is_empty:
        return np.nan
    points = [inter] if inter.geom_type == "Point" else list(inter.geoms)
    distances = [np.hypot(p.x, p.y) for p in points if p.x * dx + p.y * dy >= -1e-10]
    return min(distances) if distances else np.nan


def _polar_steps(
    ax, theta_edges, radii, *, fill, edge, fill_alpha, edge_alpha, grid, fontsize
):
    for i, r in enumerate(radii):
        if np.isnan(r):
            continue
        lo, hi = theta_edges[i : i + 2]
        ax.plot([lo, hi], [r, r], color=edge, linewidth=1, alpha=edge_alpha)
        ax.fill_between(
            [lo, hi],
            [r, r],
            0,
            facecolor=fill,
            alpha=fill_alpha,
            edgecolor=edge,
            linewidth=0.5,
        )
    ax.set_rlabel_position(90)
    ax.set_ylim(0, 1.1)
    ax.set_rgrids([0.3, 0.6, 1.0])
    ticks = ax.get_yticks()
    labels = [""] * len(ticks)
    labels[list(ticks).index(1.0)] = "1"
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(0, 2 * np.pi, np.pi / 4))
    ax.set_xticklabels(
        [
            "0",
            r"$\frac{\pi}{4}$",
            r"$\frac{\pi}{2}$",
            r"$\frac{3\pi}{4}$",
            r"$\pi$",
            r"$\frac{5\pi}{4}$",
            r"$\frac{3\pi}{2}$",
            r"$\frac{7\pi}{4}$",
        ],
        fontsize=fontsize,
    )
    ax.grid(True, color=grid, linewidth=0.7, alpha=0.8)


def _cart_steps(ax, theta_edges, radii, *, fill, edge, fill_alpha, grid, fontsize):
    for i, r in enumerate(radii):
        if np.isnan(r):
            continue
        lo, hi = theta_edges[i : i + 2]
        ax.plot([lo, hi], [r, r], color=edge, linewidth=1.2)
        ax.fill_between(
            [lo, hi],
            0,
            r,
            facecolor=fill,
            alpha=fill_alpha,
            edgecolor=edge,
            linewidth=0.5,
        )
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"$\theta$ (radians)", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 2)
    ax.grid(True, color=grid, linewidth=0.7, alpha=0.8)


def plot_discretization(data, output):
    """Plot the same SQUID contour at three angular resolutions."""
    polygon = _outline(data, 102)
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(
        2,
        3,
        hspace=0.12,
        wspace=0.30,
        left=0.04,
        right=0.96,
        top=0.92,
        bottom=0.06,
    )
    for col, m in enumerate((36, 120, 360)):
        theta = np.linspace(0, 2 * np.pi, m, endpoint=False)
        radii = np.array([_sample(polygon, t) for t in theta])
        edges = np.concatenate([theta, [2 * np.pi]])
        axp = fig.add_subplot(gs[0, col], projection="polar")
        _polar_steps(
            axp,
            edges,
            radii,
            fill="#4A90D9",
            edge="#0D2240",
            fill_alpha=0.25,
            edge_alpha=0.85,
            grid="#888888",
            fontsize=12,
        )
        axc = fig.add_subplot(gs[1, col])
        _cart_steps(
            axc,
            edges,
            radii,
            fill="#4A90D9",
            edge="#0D2240",
            fill_alpha=0.25,
            grid="#888888",
            fontsize=13,
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "kk102_triple_styled.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_reverse_complement(data, output):
    """Overlay the radial signal and its reverse complement on the same axes."""
    polygon = _outline(data, 53)
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    radii = np.array([_sample(polygon, t) for t in theta])
    reverse = (2 * np.pi - theta) % (2 * np.pi)
    roc = 1.0 - np.array([_sample(polygon, t) for t in reverse])
    edges = np.concatenate([theta, [2 * np.pi]])

    fig = plt.figure(figsize=(11, 5.2))
    axp = fig.add_subplot(1, 2, 1, projection="polar")
    axc = fig.add_subplot(1, 2, 2)
    for r, fill, edge in ((roc, "#4A90D9", "#1f6fd6"), (radii, "#888888", "#111111")):
        _polar_steps(
            axp,
            edges,
            r,
            fill=fill,
            edge=edge,
            fill_alpha=0.18,
            edge_alpha=0.9,
            grid="#9aa0a6",
            fontsize=11,
        )
    for r, fill, edge in ((roc, "#4A90D9", "#1f6fd6"), (radii, "#888888", "#111111")):
        _cart_steps(
            axc,
            edges,
            r,
            fill=fill,
            edge=edge,
            fill_alpha=0.18,
            grid="#9aa0a6",
            fontsize=12,
        )
    legend = [
        Line2D([0], [0], color="#111111", lw=3, label=r"$f(\theta)$"),
        Line2D([0], [0], color="#1f6fd6", lw=3, label=r"$\mathrm{RoC}(f)(\theta)$"),
    ]
    axc.legend(handles=legend, loc="upper right", fontsize=12, framealpha=0.9)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.93, bottom=0.15, wspace=0.25)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "kk53_60_OVERLAY.pdf", bbox_inches="tight")
    plt.close(fig)


def generate(data, output):
    cv2.setNumThreads(1)
    plot_discretization(data, output)
    plot_reverse_complement(data, output)
