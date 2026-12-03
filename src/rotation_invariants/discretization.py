"""Generate the radial discretization and neighboring-wedge illustrations."""

from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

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


INK = "#172A38"
ORANGE, ORANGE_FILL = "#B56B22", "#F5D5AA"
TEAL, TEAL_FILL = "#167989", "#B9E2E5"


def _xy(radius, angle):
    t = np.deg2rad(angle)
    return radius * np.array([np.cos(t), np.sin(t)])


def _wedge_diagram(ax, a, b):
    # Illustrative angular enlargement of two equal-width neighboring sectors.
    alpha = 48
    for r, lo, hi, edge, fill in (
        (a, -alpha, 0, ORANGE, ORANGE_FILL),
        (b, 0, alpha, TEAL, TEAL_FILL),
    ):
        ax.add_patch(
            Wedge(
                (0, 0),
                r,
                lo,
                hi,
                facecolor=fill,
                edgecolor=edge,
                linewidth=1.45,
                zorder=2,
            )
        )
        middle = (lo + hi) / 2
        end = _xy(r, middle)
        ax.plot([0, end[0]], [0, end[1]], color=edge, lw=1.35, ls=(0, (3, 2)), zorder=4)
        ax.scatter(*end, s=19, color=edge, edgecolor="white", linewidth=0.6, zorder=5)
    shared = max(a, b)
    ax.plot([0, shared], [0, 0], color=INK, linewidth=1.65, zorder=5)
    ax.scatter([shared], [0], color=INK, s=20, zorder=6)
    ax.scatter([0], [0], color=INK, s=13, zorder=6)
    ax.text(-0.035, -0.055, "$O$", ha="right", va="top", fontsize=12, color=INK)

    ax.annotate(
        r"$\Theta_j$",
        xy=(a * 0.45, -a * 0.40),
        xytext=(0.04, -0.38),
        color=ORANGE,
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9),
    )
    ax.annotate(
        r"$\Theta_{j+1}$",
        xy=(b * 0.43, b * 0.40),
        xytext=(0.04, 0.48),
        color=TEAL,
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.9),
    )
    ax.text(
        a * 0.67,
        -a * 0.14,
        r"$a_j$",
        color=ORANGE,
        fontsize=12,
        ha="center",
        va="center",
    )
    ax.text(
        b * 0.67,
        b * 0.14,
        r"$a_{j+1}$",
        color=TEAL,
        fontsize=12,
        ha="center",
        va="center",
    )
    # Midpoint-ray labels sit outside the sector, with leaders to the samples.
    ax.annotate(
        r"$\theta_j$",
        xy=_xy(a, -alpha / 2),
        xytext=(a + 0.15, -0.39),
        color=ORANGE,
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9),
    )
    ax.annotate(
        r"$\theta_{j+1}$",
        xy=_xy(b, alpha / 2),
        xytext=(b + 0.12, 0.41),
        color=TEAL,
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.9),
    )
    ax.annotate(
        r"$\max\{a_j,a_{j+1}\}$",
        xy=(shared, 0),
        xytext=(shared + 0.16, 0.01),
        color=INK,
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
    )
    ax.set_xlim(-0.10, 1.55)
    ax.set_ylim(-0.62, 0.76)
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_neighboring_wedges(data, output):
    """Illustrate two adjacent wedges using the radial samples from the fish."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    polygon = _outline(data, 102)
    theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    a, b = [_sample(polygon, theta[index]) for index in (16, 17)]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        fig = plt.figure(figsize=(4.6, 2.35), facecolor="white")
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
        _wedge_diagram(ax, a, b)
        ax.set_ylim(-0.54, 0.67)
        for extension in ("pdf", "png"):
            fig.savefig(
                output / f"two_neighboring_wedges_only.{extension}",
                bbox_inches="tight",
                pad_inches=0.04,
                facecolor="white",
                dpi=240,
            )
        plt.close(fig)


def generate(data, output):
    cv2.setNumThreads(1)
    plot_discretization(data, output)
    plot_neighboring_wedges(data, output)
