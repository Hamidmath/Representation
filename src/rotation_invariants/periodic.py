"""Official-split periodic signal experiments with shared Gaussian test noise."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import warnings
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from ._periodic_distance import DistanceCalculator

METHODS = ("radial_sketch", "max_filter", "full_bispectrum")
DATASETS = {
    "starlight": (1000, 8236, 1024, 20261124, 20261130, (2,)),
    "ppmnist": (60000, 10000, 784, 20261201, 20261201, ()),
}
C_GRID = tuple(2.0**i for i in range(-5, 16, 2))
GAMMA_GRID = tuple(2.0**i for i in range(-15, 4, 2))
LEVELS = tuple(range(8))
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def _read_json(path):
    return json.loads(path.read_text())


def _save_array(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        np.save(stage, data, allow_pickle=False)
        stage.replace(path)


def _load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _hash(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def _starlight_inputs(data):
    if data.is_file():
        with ZipFile(data) as archive:
            # The original UCR text archive has labels in its first column.
            members = {}
            for part in ("TRAIN", "TEST"):
                names = [f"StarLightCurves_{part}.{ext}" for ext in ("txt", "tsv")]
                matches = [
                    member
                    for member in archive.namelist()
                    if Path(member).name in names
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Expected one numeric StarLightCurves_{part} file in the UCR archive"
                    )
                members[part] = archive.read(matches[0])
        import io

        matrices = [
            np.loadtxt(io.BytesIO(members[part]), dtype=np.float64)
            for part in ("TRAIN", "TEST")
        ]
        source = dict(archive_sha256=_hash(data))
    else:
        files = []
        for part in ("TRAIN", "TEST"):
            candidates = sorted(
                path
                for ext in ("txt", "tsv")
                for path in data.rglob(f"StarLightCurves_{part}.{ext}")
            )
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one numeric StarLightCurves_{part} file under {data}"
                )
            files.append(candidates[0])
        source = {path.name: _hash(path) for path in files}
        matrices = [np.loadtxt(path, dtype=np.float64) for path in files]
    result = []
    for matrix, count in zip(matrices, (1000, 8236), strict=True):
        if matrix.shape != (count, 1025) or not np.isfinite(matrix).all():
            raise ValueError("Unexpected official StarLightCurves dimensions")
        labels = matrix[:, 0].astype(np.int64)
        if set(labels) != {1, 2, 3} or not np.array_equal(labels, matrix[:, 0]):
            raise ValueError("Unexpected StarLightCurves labels")
        values = matrix[:, 1:]
        result.append(
            (np.ascontiguousarray(values - values.mean(axis=1, keepdims=True)), labels)
        )
    expected = (
        "9d6ed95260e4477b8bcb0d139b19d05d1072ef6a713b1dfde4319191c41591b0",
        "baec362bd6de6a2e3d18437ba9d40304f7228cdc39f5d3e6989b153294c61b1f",
        "da54d89939a9ee68e463a805b8ef90a0e197b7151812eb38a346286d2ae134ef",
        "aab2a8e6e932b6f6dc1e58550076b5752eae352496241acf59df8116eacead92",
    )
    found = tuple(
        hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        for pair in result
        for arr in pair
    )
    source["matches_paper_arrays"] = found == expected
    if found != expected:
        warnings.warn(
            "The StarLightCurves arrays differ from the archived paper inputs; "
            "check the UCR version and source ordering.",
            RuntimeWarning,
        )
    return result, source


def _mnist_inputs(data):
    files = {}
    for name, expected in MNIST_FILES.items():
        matches = sorted(data.rglob(name))
        if len(matches) != 1:
            raise ValueError(
                f"Download the official {name} file and place it under {data}"
            )
        path = matches[0]
        if _hash(path, "md5") != expected:
            raise ValueError(f"Official MNIST checksum mismatch: {name}")
        files[name] = path
    permutation = np.random.RandomState(1111).permutation(784)
    rng = np.random.RandomState(1111)
    result = []
    for prefix, count in (("train", 60000), ("t10k", 10000)):
        with gzip.open(files[f"{prefix}-images-idx3-ubyte.gz"], "rb") as handle:
            raw = handle.read()
        with gzip.open(files[f"{prefix}-labels-idx1-ubyte.gz"], "rb") as handle:
            lab = handle.read()
        if (
            tuple(np.frombuffer(raw[:16], dtype=">u4")) != (2051, count, 28, 28)
            or tuple(np.frombuffer(lab[:8], dtype=">u4")) != (2049, count)
            or len(raw) != 16 + count * 784
            or len(lab) != 8 + count
        ):
            raise ValueError("Unexpected official MNIST IDX layout")
        pixels = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 784)
        labels = np.frombuffer(lab, dtype=np.uint8, offset=8).astype(np.int64)
        if set(labels) != set(range(10)):
            raise ValueError("Unexpected MNIST labels")
        shifts = rng.randint(0, 783, size=count)
        values = np.empty((count, 784), dtype=np.float32)
        for lo in range(0, count, 2048):
            hi = min(lo + 2048, count)
            indices = permutation[(np.arange(784)[None, :] + shifts[lo:hi, None]) % 784]
            block = np.take_along_axis(pixels[lo:hi], indices, axis=1).astype(
                np.float32
            )
            block /= np.float32(255.0)
            block -= np.float32(0.1307)
            block /= np.float32(0.3081)
            values[lo:hi] = block
        result.append((values, labels))
    return result, MNIST_FILES


def prepare(dataset, data, output):
    """Prepare the clean official cohorts, five folds, and one common noise draw."""
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "metadata.json"
    if meta.exists():
        record = _read_json(meta)
        if record["dataset"] != dataset:
            raise ValueError("Use a different output directory for each dataset")
        if any(_hash(output / k) != v for k, v in record["files"].items()):
            raise ValueError("Prepared input checksum mismatch")
        return record
    inputs, source = (
        _starlight_inputs(data) if dataset == "starlight" else _mnist_inputs(data)
    )
    _, _, _, cv_seed, noise_seed, spawn_key = DATASETS[dataset]
    (train, train_y), (test, test_y) = inputs
    median_range = float(
        np.median(
            np.r_[
                np.ptp(train.astype(np.float64), axis=1),
                np.ptp(test.astype(np.float64), axis=1),
            ]
        )
    )
    if not np.isfinite(median_range) or median_range <= 0:
        raise ValueError("Invalid input range")
    noise = np.random.default_rng(
        np.random.SeedSequence(noise_seed, spawn_key=spawn_key)
    ).standard_normal(test.shape)
    arrays = dict(
        train=train, test=test, train_labels=train_y, test_labels=test_y, noise=noise
    )
    folds = np.empty(len(train), dtype=np.int8)
    for i, (_, held) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed).split(
            train_y, train_y
        )
    ):
        folds[held] = i
    arrays["folds"] = folds
    files = {}
    for name, value in arrays.items():
        p = output / f"{name}.npy"
        _save_array(p, value)
        files[p.name] = _hash(p)
    record = dict(
        dataset=dataset,
        source=source,
        median_range=median_range,
        cv_seed=cv_seed,
        noise_seed=noise_seed,
        noise_spawn_key=list(spawn_key),
        files=files,
    )
    _json(meta, record)
    return record


def _encode(method, signals, jobs):
    from ._periodic_features import radial_features, max_filter_features

    if method == "radial_sketch":
        return radial_features(signals, workers=jobs)
    if method == "max_filter":
        return max_filter_features(
            signals, workers=jobs, template_count=signals.shape[1]
        )
    if method == "full_bispectrum":
        # StarLight inputs were already centered in preparation. The archived
        # PP-MNIST experiment retained the normalized pixel means and all DC axes.
        return np.asarray(signals, dtype=np.float64)
    raise ValueError(f"Unknown method {method}")


def _explicit_distances(query, train, dataset):
    if dataset == "starlight":
        return cdist(query, train, "sqeuclidean")
    squares = query @ train.T
    squares *= -2
    squares += np.einsum("ij,ij->i", query, query)[:, None]
    squares += np.einsum("ij,ij->i", train, train)[None, :]
    np.maximum(squares, 0, out=squares)
    return squares.astype(np.float32)


def training_distances(dataset, method, train, output, *, device, jobs, tile_size):
    """Build one disk-backed matrix. Finished row blocks are restartable."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "train_squared.npy"
    features = output / "train_features.npy"
    if not features.exists():
        # Keep the partial result on disk so interrupted template-bank
        # computations do not have to encode the whole cohort again.
        partial = features.with_suffix(".partial.npy")
        feature_progress = output / "feature_progress.json"
        if feature_progress.exists():
            first = _read_json(feature_progress)["rows"]
            encoded = np.lib.format.open_memmap(partial, mode="r+")
        else:
            first = 0
            encoded = np.lib.format.open_memmap(
                partial, mode="w+", dtype=np.float64, shape=train.shape
            )
        for lo in range(first, len(train), 256):
            hi = min(lo + 256, len(train))
            encoded[lo:hi] = _encode(method, train[lo:hi], jobs)
            encoded.flush()
            _json(feature_progress, dict(rows=hi))
        del encoded
        partial.replace(features)
        feature_progress.unlink()
    values = _load(features)
    dtype = np.float32 if dataset == "ppmnist" else np.float64
    n = len(train)
    progress_path = output / "distance_progress.json"
    block_size = tile_size if method == "full_bispectrum" else 1024
    specification = dict(
        block_size=block_size,
        device=device if method == "full_bispectrum" else "cpu",
        precision=np.dtype(dtype).name,
        count=n,
    )
    if progress_path.exists():
        progress = _read_json(progress_path)
        start = progress["rows"]
        if start != n and any(progress[k] != v for k, v in specification.items()):
            raise ValueError(
                "Resume incomplete distances with the same device and distance tile size"
            )
        matrix = np.lib.format.open_memmap(path, mode="r" if start == n else "r+")
        if matrix.shape != (n, n) or matrix.dtype != dtype:
            raise ValueError("Invalid cached distance matrix")
    else:
        matrix = np.lib.format.open_memmap(path, mode="w+", shape=(n, n), dtype=dtype)
        start = 0
    if start == n:
        return matrix
    if method == "full_bispectrum":
        calculator = DistanceCalculator(
            values,
            device=device,
            workers=jobs,
            precision="float32"
            if dataset == "ppmnist" and device == "cuda"
            else "float64",
            storage=np.dtype(dtype).name,
        )
    elif dataset == "ppmnist":
        values = np.ascontiguousarray(values - values.mean(axis=0), dtype=np.float64)
    for lo in range(start, n, block_size):
        hi = min(lo + block_size, n)
        if method == "full_bispectrum":
            for c in range(lo, n, tile_size):
                stop = min(c + tile_size, n)
                block = calculator.distance(slice(lo, hi), slice(c, stop))
                if c == lo:
                    upper = np.triu(block, k=1)
                    matrix[lo:hi, c:stop] = upper + upper.T
                else:
                    matrix[lo:hi, c:stop] = block
                    matrix[c:stop, lo:hi] = block.T
        else:
            block = _explicit_distances(values[lo:hi], values, dataset)
            block[np.arange(hi - lo), np.arange(lo, hi)] = 0
            matrix[lo:hi] = block
        matrix.flush()
        _json(progress_path, dict(**specification, rows=hi))
        print(f"{method}: training distances {hi}/{n}", flush=True)
    return matrix


def _distance_scale(matrix, indices):
    total = 0.0
    for lo in range(0, len(indices), 256):
        rows = indices[lo : lo + 256]
        total += matrix[np.ix_(rows, indices)].sum(dtype=np.float64)
    scale = total / len(indices) ** 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid mean fitting distance")
    return scale


def _kernel(matrix, rows, columns, factor, scale, dataset):
    result = np.empty((len(rows), len(columns)), dtype=np.float64)
    for lo in range(0, len(rows), 256):
        hi = min(lo + 256, len(rows))
        block = result[lo:hi]
        block[:] = matrix[np.ix_(rows[lo:hi], columns)]
        if dataset == "starlight":
            block /= scale
            block *= -factor
        else:
            block *= -(factor / scale)
        np.exp(block, out=block)
    return result


def _scales(matrix, groups, output, dataset):
    path = output / "scales.json"
    if path.exists():
        return _read_json(path)
    n = len(matrix)
    if dataset == "starlight":
        scales = [float(matrix[np.ix_(fit, fit)].mean()) for fit, _ in groups]
        final = float(matrix.mean())
    else:
        row_sums = np.empty(n, dtype=np.float64)
        col_sums = np.zeros(n, dtype=np.float64)
        for lo in range(0, n, 256):
            hi = min(lo + 256, n)
            rows = matrix[lo:hi]
            if not np.isfinite(rows).all() or np.min(rows) < 0:
                raise ValueError("Invalid stored distances")
            row_sums[lo:hi] = rows.sum(axis=1, dtype=np.float64)
            col_sums += rows.sum(axis=0, dtype=np.float64)
        total = float(row_sums.sum())
        final = total / n**2
        scales = [
            (
                total
                - float(row_sums[held].sum() + col_sums[held].sum())
                + _distance_scale(matrix, held) * len(held) ** 2
            )
            / len(fit) ** 2
            for fit, held in groups
        ]
    if not all(np.isfinite(s) and s > 0 for s in [*scales, final]):
        raise ValueError("Invalid kernel normalization")
    record = dict(fold_training_mean=scales, full_training_mean=final)
    _json(path, record)
    return record


def _groups(folds):
    return [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(5)]


def _cv_group(dataset, matrix, labels, groups, scales, output, fold, gamma_index):
    fit, held = groups[fold]
    factor = GAMMA_GRID[gamma_index]
    paths = [
        output / "cv" / f"fold_{fold}" / f"gamma_{gamma_index}" / f"C_{i}.json"
        for i in range(len(C_GRID))
    ]
    pending = [i for i, path in enumerate(paths) if not path.exists()]
    if not pending:
        return
    scale = scales["fold_training_mean"][fold]
    train_kernel = _kernel(matrix, fit, fit, factor, scale, dataset)
    held_kernel = _kernel(matrix, held, fit, factor, scale, dataset)
    for i in pending:
        model = SVC(
            C=C_GRID[i],
            kernel="precomputed",
            cache_size=1024 if dataset == "ppmnist" else 200,
        )
        model.fit(train_kernel, labels[fit])
        correct = int(np.count_nonzero(model.predict(held_kernel) == labels[held]))
        _json(
            paths[i],
            dict(
                fold=fold,
                C=C_GRID[i],
                gamma_factor=factor,
                validation_examples=len(held),
                correct=correct,
            ),
        )
        print(
            f"fold {fold}, factor {factor:g}, C {C_GRID[i]:g}: {correct}/{len(held)}",
            flush=True,
        )


def _refit(dataset, matrix, labels, scales, output):
    record_path = output / "model.json"
    model_path = output / "model.joblib"
    if record_path.exists():
        return _read_json(record_path)
    rows = []
    for gamma_i, factor in enumerate(GAMMA_GRID):
        for c_i, C in enumerate(C_GRID):
            scores = [
                _read_json(
                    output
                    / "cv"
                    / f"fold_{fold}"
                    / f"gamma_{gamma_i}"
                    / f"C_{c_i}.json"
                )
                for fold in range(5)
            ]
            correct = sum(r["correct"] for r in scores)
            rows.append(
                dict(
                    C=C,
                    gamma_factor=factor,
                    validation_correct=correct,
                    validation_accuracy_percent=100 * correct / len(labels),
                    fold_results=scores,
                )
            )
    winner = max(rows, key=lambda row: row["validation_correct"])
    ids = np.arange(len(labels))
    scale = scales["full_training_mean"]
    kernel = _kernel(matrix, ids, ids, winner["gamma_factor"], scale, dataset)
    model = SVC(
        C=winner["C"],
        kernel="precomputed",
        cache_size=1024 if dataset == "ppmnist" else 200,
    )
    model.fit(kernel, labels)
    del kernel
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / model_path.name
        joblib.dump(model, path)
        path.replace(model_path)
    _json(output / "validation_grid.json", rows)
    record = dict(
        C=winner["C"],
        gamma_factor=winner["gamma_factor"],
        final_gamma=winner["gamma_factor"] / scale,
        full_training_mean=scale,
        validation_accuracy_percent=winner["validation_accuracy_percent"],
        support_vectors=len(model.support_),
    )
    _json(record_path, record)
    return record


def _noise_inputs(dataset, clean, noise, scale, level):
    if level == 0:
        return np.asarray(clean, dtype=np.float64)
    sigma = (level / 100) * scale if dataset == "starlight" else scale * level / 100
    values = np.asarray(clean, dtype=np.float64) + sigma * noise
    if dataset == "starlight":
        values -= values.mean(axis=1, keepdims=True)
    return values


def _predict(
    dataset,
    method,
    clean,
    noisy,
    output,
    model,
    winner,
    *,
    device,
    jobs,
    tile_size,
    checkpoint=None,
):
    features = _load(output / "train_features.npy")
    supports = np.sort(model.support_)
    count = len(clean)
    ref = features[supports]
    if method == "full_bispectrum":
        signals = np.concatenate([ref, noisy])
        dtype = "float32" if dataset == "ppmnist" else "float64"
        calc = DistanceCalculator(
            signals,
            device=device,
            workers=jobs,
            precision="float32"
            if dataset == "ppmnist" and device == "cuda"
            else "float64",
            storage=dtype,
        )
    elif dataset == "ppmnist":
        center = features.mean(axis=0)
        ref = np.ascontiguousarray(ref - center, dtype=np.float64)
    first = 0
    if checkpoint is None:
        prediction = np.empty(len(noisy), dtype=np.int64)
    else:
        partial = checkpoint.with_suffix(".partial.npy")
        progress = checkpoint.with_suffix(".progress.json")
        if progress.exists():
            info = _read_json(progress)
            if info["device"] != device or info["tile_size"] != tile_size:
                raise ValueError(
                    "Resume unfinished scoring with the same device and tile size"
                )
            first = info["rows"]
            prediction = np.lib.format.open_memmap(partial, mode="r+")
        else:
            prediction = np.lib.format.open_memmap(
                partial, mode="w+", dtype=np.int64, shape=(len(noisy),)
            )
    step = tile_size if method == "full_bispectrum" else 128
    for lo in range(first, len(noisy), step):
        hi = min(lo + step, len(noisy))
        if method == "full_bispectrum":
            squared = np.empty((hi - lo, len(supports)), dtype=np.float64)
            for c in range(0, len(supports), tile_size):
                stop = min(c + tile_size, len(supports))
                squared[:, c:stop] = calc.distance(
                    slice(len(supports) + lo, len(supports) + hi), slice(c, stop)
                )
        else:
            query = _encode(method, noisy[lo:hi], jobs)
            if dataset == "ppmnist":
                query -= center
            squared = _explicit_distances(query, ref, dataset).astype(
                np.float64, copy=False
            )
        if dataset == "starlight":
            squared /= winner["full_training_mean"]
            squared *= -winner["gamma_factor"]
        else:
            squared *= -winner["final_gamma"]
        np.exp(squared, out=squared)
        kernel = np.zeros((hi - lo, count), dtype=np.float64)
        kernel[:, supports] = squared
        prediction[lo:hi] = model.predict(kernel)
        if checkpoint is not None:
            prediction.flush()
            _json(progress, dict(rows=hi, device=device, tile_size=tile_size))
    if checkpoint is not None:
        del prediction
        predicted = np.array(_load(partial))
        partial.unlink()
        progress.unlink()
        return predicted
    return prediction


def _score(dataset, method, inputs, output, winner, level, *, device, jobs, tile_size):
    record = output / f"noise_{level:02d}.json"
    if record.exists():
        return _read_json(record)
    train, clean, labels, test_y, z, metadata = inputs
    noisy = _noise_inputs(dataset, clean, z, metadata["median_range"], level)
    model = joblib.load(output / "model.joblib")
    predicted = _predict(
        dataset,
        method,
        train,
        noisy,
        output,
        model,
        winner,
        device=device,
        jobs=jobs,
        tile_size=tile_size,
        checkpoint=record,
    )
    _save_array(output / f"predictions_{level:02d}.npy", predicted)
    hits = int(np.count_nonzero(predicted == test_y))
    m = train.shape[1]
    result = dict(
        method=method,
        noise_percent=level,
        sigma=metadata["median_range"] * level / 100,
        train_examples=len(train),
        test_examples=len(clean),
        input_points=m,
        output_entries=m**2 if method == "full_bispectrum" else m,
        entry_type="complex" if method == "full_bispectrum" else "real",
        correct=hits,
        accuracy_percent=100 * hits / len(clean),
        balanced_accuracy_percent=100 * balanced_accuracy_score(test_y, predicted),
        **winner,
    )
    _json(record, result)
    print(f"{method}, noise {level}%: {result['accuracy_percent']:.4f}%", flush=True)
    return result


def report(output, methods=METHODS):
    """Write the paper's noise-accuracy curve and its numeric CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output = Path(output)
    rows = [
        _read_json(output / method / f"noise_{level:02d}.json")
        for method in methods
        for level in LEVELS
    ]
    with (output / "accuracy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = {
        "radial_sketch": "Radial sketch",
        "max_filter": "Max-filter",
        "full_bispectrum": "Full bispectrum",
    }
    styles = {
        "radial_sketch": ("#2166ac", "-", "o"),
        "max_filter": ("#d68024", "--", "s"),
        "full_bispectrum": ("#676c73", "-.", "^"),
    }
    dataset = _read_json(output / "data" / "metadata.json")["dataset"]
    settings = {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(settings):
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        for method in methods:
            selected = [row for row in rows if row["method"] == method]
            color, line, marker = styles[method]
            ax.plot(
                LEVELS,
                [r["accuracy_percent"] for r in selected],
                color=color,
                linestyle=line,
                marker=marker,
                label=names[method],
                linewidth=2.2,
                markersize=5,
            )
        ax.set_xlabel("Noise (%)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(LEVELS)
        ax.set_xlim(-0.25, 7.25)
        minimum = max(
            0, 5 * math.floor((min(r["accuracy_percent"] for r in rows) - 2) / 5)
        )
        ax.set_ylim(minimum, 100)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(axis="y", alpha=0.25)
        legend = ax.legend(
            loc="best", frameon=False, fontsize=10 if dataset == "starlight" else 9.5
        )
        if methods[0] == "radial_sketch":
            legend.get_texts()[0].set_fontweight("bold")
        fig.tight_layout()
        name = f"{dataset}_gaussian_test_only_shared_grid"
        for extension in ("pdf", "png"):
            path = output / f"{name}.{extension}"
            fig.savefig(path, bbox_inches="tight", dpi=220)
            copyfile(path, output / f"{dataset}.{extension}")
        plt.close(fig)
    _json(
        output / "summary.json",
        dict(
            dataset=dataset,
            methods=list(methods),
            C_grid=list(C_GRID),
            gamma_factor_grid=list(GAMMA_GRID),
            noise_levels=list(LEVELS),
            results=rows,
        ),
    )
    return rows


def run(
    dataset,
    data,
    output,
    *,
    methods=None,
    device="cpu",
    jobs=1,
    stage="all",
    tile_size=128,
    fold=None,
    gamma_index=None,
    level=None,
):
    """Run all stages or resume one distance/CV/refit/noise stage.

    The PP-MNIST precomputed SVM kernels require at least 40 GB of RAM;
    the full-bispectrum distance computation is intended for a CUDA cluster.
    Separate output directories avoid mixing independent executions.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Choose one of {tuple(DATASETS)}")
    if device not in ("cpu", "cuda") or jobs < 1 or tile_size < 1:
        raise ValueError("Invalid device, jobs or tile size")
    if dataset == "starlight" and device != "cpu":
        raise ValueError("StarLightCurves used CPU float64 distances")
    methods = tuple(methods or METHODS)
    if any(m not in METHODS for m in methods):
        raise ValueError(f"Choose methods from {METHODS}")
    if stage not in ("all", "prepare", "distances", "cv", "refit", "noise", "report"):
        raise ValueError("Unknown stage")
    if fold is not None and fold not in range(5):
        raise ValueError("Fold must be 0 through 4")
    if gamma_index is not None and gamma_index not in range(len(GAMMA_GRID)):
        raise ValueError("Gamma index must be 0 through 9")
    if level is not None and level not in LEVELS:
        raise ValueError("Noise level must be 0 through 7")
    output = Path(output)
    if stage == "report":
        return report(output, methods)
    data_dir = output / "data"
    metadata = prepare(dataset, data, data_dir)
    if stage == "prepare":
        return metadata
    train, clean, labels, test_y, z, folds = [
        _load(data_dir / f"{k}.npy")
        for k in ("train", "test", "train_labels", "test_labels", "noise", "folds")
    ]
    groups = _groups(folds)
    inputs = (train, clean, labels, test_y, z, metadata)
    with threadpool_limits(limits=jobs):
        for method in methods:
            folder = output / method
            folder.mkdir(parents=True, exist_ok=True)
            if stage in ("all", "distances", "cv", "refit"):
                matrix = training_distances(
                    dataset,
                    method,
                    train,
                    folder,
                    device=device,
                    jobs=jobs,
                    tile_size=tile_size,
                )
                scales = _scales(matrix, groups, folder, dataset)
                if stage == "distances":
                    continue
                if stage in ("all", "cv"):
                    for i in range(5) if fold is None else (fold,):
                        for j in (
                            range(len(GAMMA_GRID))
                            if gamma_index is None
                            else (gamma_index,)
                        ):
                            _cv_group(
                                dataset, matrix, labels, groups, scales, folder, i, j
                            )
                if stage == "cv":
                    continue
                winner = _refit(dataset, matrix, labels, scales, folder)
                del matrix
            else:
                winner = _read_json(folder / "model.json")
            if stage == "refit":
                continue
            for p in LEVELS if level is None else (level,):
                _score(
                    dataset,
                    method,
                    inputs,
                    folder,
                    winner,
                    p,
                    device=device,
                    jobs=jobs,
                    tile_size=tile_size,
                )
    if stage == "all":
        return report(output, methods)
    return None
