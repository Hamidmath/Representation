"""SQUID clustering and four-nearest-neighbor retrieval."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from math import isqrt, sqrt
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans, vq
from scipy.fft import fft
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from ._contours import trace_contour
from ._fourier import zahn_amplitudes
from ._geometry import (
    standardize_outline,
    radial_profiles,
    exponential_sketch,
    boundary_samples,
    boundary_directions,
    boundary_sketch,
    compress_boundary,
    max_filter,
    max_filter_templates,
)
from ._moments import native_zernike_descriptor
from ._rotations import rotate_contour_raster
from .io import protocol, source_index, digest, write_json, write_csv

SIZES = (4, 16, 36, 64, 100, 144, 324, 676, 2500, 6400)
ZERNIKE_SIZES = (4, 16, 36, 64, 100, 144, 324)
ZERNIKE_DEGREES = dict(zip(ZERNIKE_SIZES, (2, 6, 10, 14, 18, 22, 34)))
CLUSTER_METHODS = (
    "combined",
    "radial_sketch",
    "boundary_sketch",
    "max_filter",
    "full_bispectrum",
    "zahn_fourier",
    "zernike",
)
QUERY_METHODS = (*CLUSTER_METHODS[:5], "zernike", "zahn_fourier")
QUERY_FISH = (366, 426)
COUNT = 1100
LABELS = np.tile(np.repeat(np.arange(10), 10), 3)
CENTERS = np.arange(0, 100, 10)
SOURCE_GIF_SHA256 = "b6ae3544d5978a47ac3b08368f35f4972f0fb23192c19616d7e176628665342c"
SOURCE_POINTS_SHA256 = (
    "dc69bafcf7e52eb53967fc3c2c120dfe269fb84ad7914c6323eb6cd7e9b3e2e3"
)


def gif_image(index, fish, expected=None):
    path = index.get(fish + ".gif")
    if path is None:
        raise ValueError(f"Missing SQUID source {fish}.gif")
    raw = path.read_bytes()
    if expected and digest(raw) != expected:
        raise ValueError(f"SQUID source differs: {path.name}")
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "GIF" or image.n_frames != 1:
            raise ValueError(f"Expected a single-frame GIF: {path.name}")
        result = np.asarray(image.convert("L"))
    if not np.array_equal(np.unique(result), [0, 255]):
        raise ValueError(f"Nonbinary SQUID source: {path.name}")
    return result


def png_bytes(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return data.tobytes()


def normalized(points):
    stream = io.BytesIO()
    stream.name = "outline.pts"
    np.savetxt(stream, points, fmt="%.17g")
    stream.seek(0)
    return standardize_outline(stream)[0]


def parallel_map(function, tasks, workers):
    if workers == 1:
        return list(map(function, tasks))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, tasks))


def radial_batches(shapes, m, workers):
    batches = [shapes[i : i + 10] for i in range(0, len(shapes), 10)]
    return np.concatenate(
        parallel_map(
            lambda batch: radial_profiles(batch, m, "nearest"), batches, workers
        )
    )


def boundary_at_origins(shapes, m, origins, workers=1):
    samples = np.empty((len(shapes), m), dtype=np.complex128)
    for i, (points, origin) in enumerate(zip(shapes, origins, strict=True)):
        closed = np.vstack((points, points[0]))
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        offsets = arc[-1] * ((np.arange(m) / m + origin) % 1.0)
        samples[i].real = np.interp(offsets, arc, closed[:, 0])
        samples[i].imag = np.interp(offsets, arc, closed[:, 1])
    directions = boundary_directions(samples)
    batches = [directions[i : i + 10] for i in range(0, len(shapes), 10)]
    return np.concatenate(parallel_map(boundary_sketch, batches, workers))


def bispectra(spectra):
    m = spectra.shape[1]
    bins = np.arange(m)
    values = (
        spectra[:, :, None]
        * spectra[:, None, :]
        * spectra[:, (bins[:, None] + bins[None, :]) % m].conj()
    )
    return values.reshape(len(spectra), -1)


def clustering_features(raw, shapes, origins, method, size, images=None, workers=1):
    if method == "zahn_fourier":
        return np.stack([zahn_amplitudes(p, size) for p in raw])
    if method == "zernike":
        return np.stack(
            parallel_map(
                lambda image: native_zernike_descriptor(
                    (image < 128).astype(np.uint8), degree=ZERNIKE_DEGREES[size]
                ),
                images,
                workers,
            )
        )
    if method == "boundary_sketch":
        return compress_boundary(
            boundary_at_origins(shapes, 2 * size, origins, workers)
        )
    if method == "combined":
        radial = exponential_sketch(radial_batches(shapes, size // 2, workers))
        boundary = compress_boundary(
            boundary_at_origins(shapes, size, origins, workers)
        )
        return np.column_stack((radial, boundary))
    m = (
        size // 2
        if method == "max_filter"
        else isqrt(size)
        if method == "full_bispectrum"
        else size
    )
    profiles = radial_batches(shapes, m, workers)
    if method == "radial_sketch":
        return exponential_sketch(profiles)
    if method == "max_filter":
        templates = max_filter_templates(m, 2028)
        batches = [profiles[i : i + 10] for i in range(0, len(profiles), 10)]
        return np.concatenate(
            parallel_map(lambda batch: max_filter(batch, templates), batches, workers)
        )
    if method == "full_bispectrum":
        values = bispectra(fft(profiles, axis=1))
        return np.hstack((values.real, values.imag))
    raise ValueError(f"Unknown SQUID method: {method}")


def replay_group(index, records, group):
    originals, raw, shapes, origins, images = {}, [], [], [], []
    for row in records:
        key = (row["fish"], int(row["copy"]))
        if row["variant"] == "base":
            image = gif_image(index, row["fish"])
            if int(row["copy"]):
                image = rotate_contour_raster(
                    image, -np.degrees(float(row["source_angle_radians"]))
                )
            originals[key] = image
        else:
            image = cv2.flip(originals[key], 0 if row["variant"] == "up_down" else 1)
            image = rotate_contour_raster(
                image, float(row["augmented_angle_opencv_degrees"])
            )
        if digest(png_bytes(image)) != row["png_sha256"]:
            raise ValueError(f"Clustering image replay differs in group {group}: {key}")
        points, _ = trace_contour(image)
        if digest(points.astype("<f8").tobytes()) != row["trace_sha256"]:
            raise ValueError(f"Clustering trace replay differs in group {group}: {key}")
        raw.append(points)
        shapes.append(normalized(points))
        origins.append(float(row["boundary_origin"]))
        images.append(image)
    return raw, shapes, origins, images


def summary_rows(scores):
    result = []
    for method in CLUSTER_METHODS:
        for size in sorted({r["entries"] for r in scores if r["method"] == method}):
            values = [
                100 * r["purity"]
                for r in scores
                if r["method"] == method and r["entries"] == size
            ]
            result.append(
                dict(
                    method=method,
                    entries=size,
                    groups=len(values),
                    mean_percent=float(np.mean(values)),
                    sample_sd_percent=float(np.std(values, ddof=1))
                    if len(values) > 1
                    else 0.0,
                )
            )
    return result


def plot_clustering(summary, output, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, PercentFormatter

    styles = {
        "radial_sketch": ("Radial Sketch", "#22688A", "-", "o", 2.5),
        "boundary_sketch": ("Boundary sketch", "#865991", "-", "D", 3.6),
        "max_filter": ("Max-filter", "#AB571D", "--", "s", 4.1),
        "full_bispectrum": ("Full bispectrum", "#37714D", "-.", "^", 4.4),
        "zahn_fourier": ("Fourier amplitudes (full contour)", "#212A34", ":", "o", 8.4),
        "combined": ("Combined sketch", "#14786D", "--", "P", 6.0),
    }
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "sans-serif"}):
        fig, ax = plt.subplots(figsize=(6.65, 3.75), layout="constrained")
        handles = {}
        for method, (label, color, line, marker, marker_size) in styles.items():
            rows = [r for r in summary if r["method"] == method]
            if not rows:
                continue
            sizes = [r["entries"] for r in rows]
            mean = np.asarray([r["mean_percent"] for r in rows]) / 100
            sd = np.asarray([r["sample_sd_percent"] for r in rows]) / 100
            ax.fill_between(
                sizes,
                np.clip(mean - sd, 0, 1),
                np.clip(mean + sd, 0, 1),
                color=color,
                edgecolor="none",
                alpha=0.12,
            )
            marker_options = (
                {}
                if method == "radial_sketch"
                else {"markerfacecolor": "none", "markeredgewidth": 0.9}
            )
            (handles[method],) = ax.plot(
                sizes,
                mean,
                label=label,
                color=color,
                linestyle=line,
                marker=marker,
                linewidth=1.45,
                markersize=marker_size,
                **marker_options,
            )
        sizes = sorted({r["entries"] for r in summary})
        ax.set_xscale("log", base=10)
        ax.set_xticks(
            sizes,
            [f"{size:,}" for size in sizes],
            rotation=40,
            ha="right",
            rotation_mode="anchor",
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(sizes[0] * 0.86, sizes[-1] * 1.15)
        ax.set_xlabel("Descriptor entries")
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#56636F")
        ax.grid(axis="y", color="#CBD5DA", linewidth=0.65)
        ax.set_axisbelow(True)
        lowest = min(
            row["purity"]
            for row in scores
            if row["method"] in handles and row["entries"] in sizes
        )
        lower = max(0, np.floor((lowest - 0.03) * 10) / 10)
        ax.set_yscale("linear")
        ax.set_ylim(lower, 1.025)
        ax.set_yticks(np.arange(lower, 1.01, 0.1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("Cluster purity")
        legend = [handles[m] for m in CLUSTER_METHODS if m in handles]
        ax.legend(
            handles=legend,
            loc="lower right",
            frameon=False,
            fontsize=8.7,
            ncol=1,
            handlelength=2.0,
            labelspacing=0.28,
        )
        fig.savefig(
            Path(output) / "clustering.pdf",
            metadata={
                "Title": "SQUID clustering",
                "Subject": "K-means initialized at the original outlines",
            },
        )
        fig.savefig(Path(output) / "clustering.png", dpi=200)
        plt.close(fig)
    expected = {(method, size) for method in styles for size in SIZES}
    if {(r["method"], r["entries"]) for r in summary} == expected and all(
        r["groups"] == 10 for r in summary
    ):
        for name in (
            "squid_clustering.pdf",
            "squid_axis_flips_clustering_with_combined_exact_reduced.pdf",
        ):
            copyfile(Path(output) / "clustering.pdf", Path(output) / name)


def draw_shape(axis, points, query=False):
    from matplotlib.patches import Polygon

    axis.set_axis_off()
    axis.set_aspect("equal")
    points = points - (points.min(axis=0) + points.max(axis=0)) / 2
    points = points / np.ptp(points, axis=0).max()
    axis.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor="#D4E7F2" if query else "#DFE9E8",
            edgecolor="#245B7D" if query else "#294A56",
            linewidth=1.05 if query else 0.8,
        )
    )
    axis.set_xlim(-0.54, 0.54)
    half_height = np.ptp(points[:, 1]) / 2 + 0.035
    axis.set_ylim(-half_height, half_height)


def plot_groups(originals, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    width, row_height = 750, 51.84
    height = 529 - (10 - len(originals)) * row_height
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "STIXGeneral"}):
        fig = plt.figure(figsize=(width / 72, height / 72))
        axis = fig.add_axes([0, 0, 1, 1])
        axis.set_xlim(0, width)
        axis.set_ylim(0, height)
        axis.set_axis_off()
        for index, (group, shapes) in enumerate(originals):
            y = height - 25.464 - index * row_height
            axis.text(
                6.08,
                y - 9.2435,
                f"Group {group}",
                ha="left",
                va="baseline",
                fontsize=9.4,
                fontweight="bold",
                color="#132B39",
            )
            for col, (fish, points) in enumerate(shapes):
                x = 90.32 + col * 68.832
                span = np.ptp(points, axis=0)
                scale = min(62.28 / span[0], 36.36 / span[1])
                centered = points - (points.min(axis=0) + points.max(axis=0)) / 2
                axis.add_patch(
                    Polygon(
                        centered * scale + [x, y],
                        closed=True,
                        facecolor="#DCE9EC",
                        edgecolor="#30505F",
                        linewidth=0.53,
                        joinstyle="round",
                    )
                )
                axis.text(
                    x,
                    y - 25.77275,
                    fish,
                    ha="center",
                    va="baseline",
                    fontsize=8,
                    color="#475C67",
                )
            axis.plot(
                [5.36, 744.8],
                [y - 31.536] * 2,
                color="#D5DFE3",
                linewidth=0.42,
                solid_capstyle="butt",
            )
        axis.plot(
            [5.36, 744.8],
            [height - 5.88] * 2,
            color="#809BA8",
            linewidth=0.75,
            solid_capstyle="butt",
        )
        fig.savefig(
            Path(output) / "fish_groups.pdf",
            metadata={
                "Title": "SQUID clustering groups",
                "Subject": "Original outlines in draw order",
            },
        )
        plt.close(fig)
    if [group for group, _ in originals] == list(range(1, 11)):
        copyfile(
            Path(output) / "fish_groups.pdf",
            Path(output) / "squid_ten_trial_groups.pdf",
        )


def cluster(
    data, output, groups=range(1, 11), sizes=SIZES, methods=CLUSTER_METHODS, workers=1
):
    groups, sizes, methods = (
        tuple(groups),
        tuple(SIZES if sizes is None else sizes),
        tuple(methods),
    )
    if (
        workers < 1
        or not groups
        or not sizes
        or not methods
        or not set(groups) <= set(range(1, 11))
        or not set(sizes) <= set(SIZES)
        or not set(methods) <= set(CLUSTER_METHODS)
    ):
        raise ValueError("Invalid SQUID clustering groups, sizes, or methods")
    jobs = [
        (size, method)
        for size in sizes
        for method in methods
        if method != "zernike" or size in ZERNIKE_SIZES
    ]
    if not jobs:
        raise ValueError("No Zernike clustering sizes selected (choose 4 through 324)")
    output = Path(output)
    index = source_index(data, (".gif",))
    specs = protocol("squid_clustering")
    scores, originals = [], []
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for group in groups:
            records = specs[group - 1]
            raw, shapes, origins, images = replay_group(index, records, group)
            originals.append((group, [(records[i]["fish"], raw[i]) for i in CENTERS]))
            pending = [
                (s, m)
                for s, m in jobs
                if not (output / f"group{group:02d}" / f"reduced_{m}_{s}.json").exists()
            ]
            fourier_sizes = [s for s, m in pending if m == "zahn_fourier"]
            fourier = (
                clustering_features(
                    raw, shapes, origins, "zahn_fourier", max(fourier_sizes)
                )
                if fourier_sizes
                else None
            )
            for size, method in jobs:
                checkpoint = (
                    output / f"group{group:02d}" / f"reduced_{method}_{size}.json"
                )
                if checkpoint.exists():
                    row = json.loads(checkpoint.read_text())
                else:
                    features = (
                        fourier[:, :size]
                        if method == "zahn_fourier"
                        else clustering_features(
                            raw, shapes, origins, method, size, images, workers
                        )
                    )
                    width = 2 * size if method == "full_bispectrum" else size
                    if (
                        features.shape != (300, width)
                        or not np.isfinite(features).all()
                    ):
                        raise ValueError(
                            f"Invalid clustering features: {method}, {size}"
                        )
                    centers, _ = kmeans(
                        features, np.ascontiguousarray(features[CENTERS])
                    )
                    assigned, _ = vq(features, centers)
                    counts = np.bincount(10 * assigned + LABELS, minlength=100).reshape(
                        10, 10
                    )
                    hits = int(counts.max(axis=1).sum())
                    row = dict(
                        group=group,
                        entries=size,
                        method=method,
                        correct=hits,
                        purity=hits / 300,
                    )
                    write_json(checkpoint, row)
                scores.append(row)
                print(
                    f"Group {group}, {size}, {method}: {row['correct']}/300", flush=True
                )
    main = [r for r in scores if r["method"] != "zernike"]
    zernike = [r for r in scores if r["method"] == "zernike"]
    if main:
        summary = summary_rows(main)
        write_csv(output / "clustering.csv", main)
        write_csv(output / "clustering_summary.csv", summary)
        plot_clustering(summary, output, main)
    if zernike:
        summary = summary_rows(zernike)
        for row in summary:
            row["degree"] = ZERNIKE_DEGREES[row["entries"]]
        write_csv(output / "zernike_clustering.csv", zernike)
        write_csv(output / "zernike_clustering_summary.csv", summary)
    plot_groups(originals, output)


def native_retrieval_outline(image, fish):
    contours, _ = cv2.findContours(
        (image < 128).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError(f"No SQUID contour in {fish}")
    points = max(contours, key=cv2.contourArea)[:, 0, :]
    stream = io.BytesIO()
    stream.name = f"{fish}.pts"
    np.savetxt(stream, points, fmt="%d")
    points_hash = digest(stream.getvalue())
    stream.seek(0)
    return points, standardize_outline(stream)[0], points_hash


def retrieval_boundary(shapes, samples):
    full = np.concatenate(
        [
            boundary_sketch(
                boundary_directions(boundary_samples(shapes[i : i + 32], samples))
            )
            for i in range(0, len(shapes), 32)
        ]
    )
    return compress_boundary(full)


def retrieval_combined(radial, boundary):
    scales = [
        float(np.sqrt(np.mean(pdist(features, "sqeuclidean"))))
        for features in (radial, boundary)
    ]
    if not all(np.isfinite(scale) and scale > 0 for scale in scales):
        raise ValueError("Invalid combined-sketch RMS distance")
    return np.column_stack(
        (radial / (sqrt(2) * scales[0]), boundary / (sqrt(2) * scales[1]))
    ), scales


def bispectrum_query_distances(radial, queries):
    spectra = fft(radial, axis=1)
    references = bispectra(spectra[queries])
    distances = np.empty((len(queries), len(radial)))
    for start in range(0, len(radial), 16):
        features = bispectra(spectra[start : start + 16])
        for q, ref in enumerate(references):
            diff = features - ref
            distances[q, start : start + len(features)] = np.sqrt(
                np.sum(diff.real**2 + diff.imag**2, axis=1)
            )
    return distances


def plot_neighbors(raw, rows, queries, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    titles = (
        "Combined\nsketch",
        "Radial\nsketch",
        "Boundary\nsketch",
        "Max-filter",
        "Full\nbispectrum",
        "Zernike\nmagnitudes",
        "Fourier\namplitudes",
    )
    ranked = {
        (row["query"], row["method"], row["rank"]): row["neighbor"] for row in rows
    }
    columns = len(QUERY_METHODS) + 2
    with plt.rc_context({"font.family": "serif", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(10.2, 2.825 * len(queries)))
        grid = fig.add_gridspec(
            1 + 4 * len(queries),
            columns,
            height_ratios=[0.69] + [1] * (4 * len(queries)),
            width_ratios=[1.10, 0.38] + [1] * len(QUERY_METHODS),
            left=0.012,
            right=0.99,
            bottom=0.014,
            top=0.985,
            wspace=0.075,
            hspace=0.08,
        )
        for column, label in enumerate(("Query", "", *titles)):
            ax = fig.add_subplot(grid[0, column])
            ax.set_axis_off()
            ax.text(
                0.5,
                0.54,
                label,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="#1B303C",
                linespacing=1.12,
            )
        for block, fish in enumerate(queries):
            query = f"kk{fish}"
            start = 1 + 4 * block
            query_axis = fig.add_subplot(grid[start : start + 4, 0])
            draw_shape(query_axis, raw[fish - 1], query=True)
            query_axis.annotate(
                query,
                (0.5, 0),
                xycoords="axes fraction",
                xytext=(0, -5),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=11,
                fontweight="bold",
                color="#1B303C",
            )
            for offset, rank_label in enumerate(("1st", "2nd", "3rd", "4th")):
                row = start + offset
                ax = fig.add_subplot(grid[row, 1])
                ax.set_axis_off()
                ax.text(
                    0.5,
                    0.5,
                    rank_label,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    color="#4B5E69",
                )
                for col, method in enumerate(QUERY_METHODS, start=2):
                    neighbor = ranked[query, method, offset + 1]
                    draw_shape(
                        fig.add_subplot(grid[row, col]), raw[int(neighbor[2:]) - 1]
                    )
            y = (
                grid[start - 1, 0].get_position(fig).y0
                + grid[start, 0].get_position(fig).y1
            ) / 2
            fig.add_artist(
                Line2D(
                    [0.012, 0.99],
                    [y, y],
                    transform=fig.transFigure,
                    color="#A8B8C0",
                    linewidth=0.8,
                )
            )
        header_line = (
            grid[0, 0].get_position(fig).y0 + grid[1, 0].get_position(fig).y1
        ) / 2
        for col in range(1, columns):
            x = (
                grid[1, col - 1].get_position(fig).x1
                + grid[1, col].get_position(fig).x0
            ) / 2
            fig.add_artist(
                Line2D(
                    [x, x],
                    [0.014, header_line],
                    transform=fig.transFigure,
                    color="#8798A0",
                    linewidth=0.65,
                    linestyle=(0, (4, 4)),
                )
            )
        query_ids = " and ".join(f"kk{fish}" for fish in queries)
        fig.savefig(
            Path(output) / "neighbors.pdf",
            metadata={
                "Title": f"Four nearest neighbors of {query_ids}",
                "Subject": "SQUID at m=256",
            },
        )
        fig.savefig(Path(output) / "neighbors.png", dpi=145)
        plt.close(fig)
    if tuple(queries) == QUERY_FISH:
        copyfile(
            Path(output) / "neighbors.pdf", Path(output) / "squid_4nn_kk366_kk426.pdf"
        )


def neighbors(data, output, queries=QUERY_FISH):
    queries = tuple(queries)
    if (
        not queries
        or len(set(queries)) != len(queries)
        or any(q < 1 or q > COUNT for q in queries)
    ):
        raise ValueError(
            "SQUID queries must be distinct fish numbers between 1 and 1100"
        )
    query_indices = np.asarray(queries) - 1
    index = source_index(data, (".gif",))
    raw, shapes, zernike = [], [], []
    gif_hash, points_hash = hashlib.sha256(), hashlib.sha256()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for i in range(1, COUNT + 1):
            fish = f"kk{i}"
            image = gif_image(index, fish)
            points, shape, sha = native_retrieval_outline(image, fish)
            gif_hash.update(
                f"{fish}.gif {digest(index[fish + '.gif'].read_bytes())}\n".encode(
                    "ascii"
                )
            )
            points_hash.update(f"{fish}.pts {sha}\n".encode("ascii"))
            raw.append(points)
            shapes.append(shape)
            zernike.append(
                native_zernike_descriptor((image < 128).astype(np.uint8), degree=30)
            )
        if (
            gif_hash.hexdigest() != SOURCE_GIF_SHA256
            or points_hash.hexdigest() != SOURCE_POINTS_SHA256
        ):
            raise ValueError(
                "SQUID retrieval GIFs or extracted contours differ from the paper inputs"
            )
        radial = radial_profiles(shapes, 256, "nearest")
        matrices = {
            "radial_sketch": exponential_sketch(radial),
            "boundary_sketch": retrieval_boundary(shapes, 512),
            "max_filter": max_filter(radial, max_filter_templates(256, 2028)),
            "zahn_fourier": np.stack([zahn_amplitudes(p, 256) for p in shapes]),
            "zernike": np.stack(zernike),
        }
        a = exponential_sketch(radial_profiles(shapes, 128, "nearest"))
        b = retrieval_boundary(shapes, 256)
        matrices["combined"], scales = retrieval_combined(a, b)
        rows = []
        for method in QUERY_METHODS:
            if method == "full_bispectrum":
                query_distances = bispectrum_query_distances(radial, query_indices)
            else:
                values = matrices[method]
                query_distances = cdist(values[query_indices], values)
            for fish, distance in zip(queries, query_distances, strict=True):
                distance[fish - 1] = np.inf
                candidates = np.lexsort((np.arange(COUNT), distance))[:4]
                for rank, found in enumerate(candidates, start=1):
                    rows.append(
                        dict(
                            method=method,
                            query=f"kk{fish}",
                            rank=rank,
                            neighbor=f"kk{found + 1}",
                            distance=float(distance[found]),
                        )
                    )
    output = Path(output)
    write_csv(output / "neighbors.csv", rows)
    write_json(output / "scales.json", dict(radial=scales[0], boundary=scales[1]))
    plot_neighbors(raw, rows, queries, output)
