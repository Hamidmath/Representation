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

    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    for ax, a, b, title in zip(
        axes,
        (f, auto_f, power_f, vf),
        (g, auto_g, power_g, vg),
        ("Signals", "Autocorrelation", "Power spectrum", "All-moment sketch"),
        strict=True,
    ):
        ax.plot(a, "o-", label="f")
        ax.plot(b, "s--", label="g")
        ax.set_title(title)
        ax.set_xlabel("Index")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(Path(output) / "homometric_example.pdf")
    fig.savefig(Path(output) / "homometric_example.png", dpi=180)
    plt.close(fig)
