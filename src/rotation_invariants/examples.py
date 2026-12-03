"""The paper's homometric signal example."""

from pathlib import Path
import numpy as np
from .signals import sketch
from .io import write_json


def signal_example(output):
    f = np.array([0, 0, 1, 1, 1, 2.0], dtype=np.float64)
    g = np.array([0, 1, 0, 1, 2, 1.0], dtype=np.float64)
    power_f, power_g = np.abs(np.fft.fft(f)) ** 2, np.abs(np.fft.fft(g)) ** 2
    auto_f = np.array([f @ np.roll(f, -k) for k in range(len(f))])
    auto_g = np.array([g @ np.roll(g, -k) for k in range(len(g))])
    vf, vg = sketch(f), sketch(g)
    write_json(
        Path(output) / "homometric.json",
        dict(
            f=f.tolist(),
            g=g.tolist(),
            autocorrelation_f=auto_f.tolist(),
            autocorrelation_g=auto_g.tolist(),
            power_f=power_f.tolist(),
            power_g=power_g.tolist(),
            sketch_f=vf.tolist(),
            sketch_g=vg.tolist(),
            equal_power=bool(np.allclose(power_f, power_g)),
            sketch_distance=float(np.linalg.norm(vf - vg)),
        ),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    k = np.arange(len(f))
    blue, red = "#1f77b4", "#d62728"

    def stems(ax, values, color, marker, label, offset):
        ax.vlines(k + offset, 0, values, color=color, lw=1.4, alpha=0.85)
        ax.plot(
            k + offset, values, marker, color=color, label=label,
            markerfacecolor=color, markeredgecolor="k", markeredgewidth=0.5,
        )

    with plt.rc_context({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "lines.markersize": 7,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 3.8))
        fig.subplots_adjust(
            hspace=0.85, wspace=0.28, top=0.90, bottom=0.12, left=0.08, right=0.97,
        )

        a, b, c, d = axes.ravel()
        stems(a, f, blue, "o", r"$f=(0,0,1,1,1,2)$", -0.1)
        stems(a, g, red, "s", r"$g=(0,1,0,1,2,1)$", 0.1)
        a.set_title(r"(a) Signals $f,g$ on $\mathbb{Z}_6$")
        a.set_xlabel(r"index $j$")
        a.set_ylabel("value")
        a.legend(loc="upper left", framealpha=0.95)

        stems(b, auto_f, blue, "o", r"$\mathsf{Auto}\,f$", -0.1)
        stems(b, auto_g, red, "s", r"$\mathsf{Auto}\,g$", 0.1)
        b.set_title("(b) Autocorrelation")
        b.set_xlabel(r"lag $k$")
        b.set_ylabel(r"$\mathsf{Auto}\,x(k)$")
        b.text(
            0.5, 0.94,
            r"$\mathsf{Auto}\,f=\mathsf{Auto}\,g=(7,4,3,4,3,4)$  (identical)",
            transform=b.transAxes, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="0.6"),
        )

        stems(c, power_f, blue, "o", r"$P_f$", -0.1)
        stems(c, power_g, red, "s", r"$P_g$", 0.1)
        c.set_title("(c) Power spectrum")
        c.set_xlabel(r"frequency $k$")
        c.set_ylabel(r"$P_x(k)$")
        c.text(
            0.5, 0.94, r"$P_f=P_g=(25,4,4,1,4,4)$  (identical)",
            transform=c.transAxes, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="0.6"),
        )

        stems(d, vf, blue, "o", r"$V_f$", -0.1)
        stems(d, vg, red, "s", r"$V_g$", 0.1)
        d.set_title("(d) Our sketch")
        d.set_xlabel(r"lag $k$")
        d.set_ylabel(r"$V_x(k)$")
        d.legend(loc="upper left", framealpha=0.95)
        d.text(
            0.5, 0.94, r"$V_f\neq V_g$  (separated)",
            transform=d.transAxes, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fde9e9", ec=red),
        )

        for ax in axes.ravel():
            ax.grid(True, which="both", ls=":", lw=0.6, alpha=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.margins(x=0.06)
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom, bottom + 1.5 * (top - bottom))
            ax.set_axisbelow(True)
        c.set_ylim(top=30)
        fig.savefig(Path(output) / "homometric_example.pdf", bbox_inches="tight")
        fig.savefig(
            Path(output) / "homometric_example.png", dpi=200, bbox_inches="tight"
        )
        plt.close(fig)
