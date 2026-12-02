"""ETH-80 and Swedish Leaf classification on the fixed paper splits."""

from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
from filelock import FileLock
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.svm import SVC

from .descriptors import describe_image
from .images import decode_scan, rotate_decoded_scan
from .io import digest, protocol, source_bytes, source_index, write_csv, write_json


METHODS = (
    "combined", "boundary_sketch", "radial_sketch", "max_filter",
    "full_bispectrum", "zernike", "zahn_fourier", "zahn_fourier_sampled",
)
C_VALUES = tuple(2.0**e for e in range(-5, 16, 2))
GAMMA_VALUES = tuple(2.0**e for e in range(-15, 4, 2))
GRID = tuple((c, gamma) for gamma in GAMMA_VALUES for c in C_VALUES)
VARIANTS = 13


def methods_for(dataset, entries):
    if dataset not in ("eth80", "leaf"):
        raise ValueError("Expected eth80 or leaf")
    if entries == 768:
        return ("combined",)
    if entries != 128:
        raise ValueError("The paper compares 128 and 768 entries")
    return METHODS[:-1] if dataset == "eth80" else METHODS


def select_methods(dataset, entries, methods=None):
    allowed = methods_for(dataset, entries)
    selected = tuple(methods) if methods is not None else allowed
    if not selected or len(set(selected)) != len(selected) or any(m not in allowed for m in selected):
        raise ValueError(f"Choose methods from {', '.join(allowed)}")
    return selected


def view_records(dataset, entries=128):
    methods_for(dataset, entries)
    if dataset == "leaf" and entries == 768:
        return protocol("leaf_views")
    return [
        dict(source_index=i, view_id=r["id"], transformation="original",
             angle_degrees=0, input_sha256=r["sha256"])
        for i, r in enumerate(protocol(dataset)["sources"])
    ]


def augmented_bytes(raw, row):
    if row["transformation"] == "original":
        return raw
    image = decode_scan(raw)
    if row["transformation"] in ("left_right_rotation", "up_down_rotation"):
        image = cv2.flip(image, 1 if row["transformation"] == "left_right_rotation" else 0)
    return rotate_decoded_scan(image, float(row["angle_degrees"]))


def width(method, entries):
    return {"zernike": 132, "full_bispectrum": entries**2}.get(method, entries)


def feature_path(output, method, entries):
    return Path(output) / "features" / f"{method}_{entries}.npy"


def _cohort_path(output, entries):
    return Path(output) / "features" / f"cohort_{entries}.json"


def _read_cohort(output, entries):
    config = json.loads(_cohort_path(output, entries).read_text())
    if config.get("protocol") != "paper_cv5_85_15" or config.get("entries") != entries:
        raise ValueError("Existing features use a different experiment protocol")
    return config


def extract(dataset, data, output, methods=None, entries=128, shard=0, shards=1, limit=None):
    methods = select_methods(dataset, entries, methods)
    if not 0 <= shard < shards or (limit is not None and limit < 1):
        raise ValueError("Expected 0 <= shard < shards and a positive limit")
    sources, views = protocol(dataset)["sources"], view_records(dataset, entries)
    if limit is not None:
        views = views[:limit]
    count = len(views)
    indices = range(shard, count, shards)
    if not len(indices):
        raise ValueError("This shard contains no images")
    index = source_index(data, (".png",) if dataset == "eth80" else (".tif", ".tiff"))
    config = dict(
        dataset=dataset, entries=entries, views=count, shards=shards,
        protocol="paper_cv5_85_15",
    )
    cohort = _cohort_path(output, entries)
    cohort.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cohort.with_suffix(".lock"))):
        if cohort.exists() and json.loads(cohort.read_text()) != config:
            raise ValueError("Existing feature cohort differs; use a fresh output folder")
        write_json(cohort, config)
    for method in methods:
        target = feature_path(output, method, entries)
        marker = target.with_suffix(f".shard{shard}-of-{shards}.json")
        if marker.exists():
            if not target.exists() or json.loads(marker.read_text()) != config:
                raise ValueError(f"Existing shard is incompatible: {marker}")
            print(f"Reusing {method}, shard {shard + 1}/{shards}", flush=True)
            continue
        shape = (count, width(method, entries))
        dtype = np.dtype("complex128" if method == "full_bispectrum" else "float64")
        with FileLock(str(target.with_suffix(".lock"))):
            if not target.exists():
                matrix = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=shape)
                matrix.flush()
            else:
                matrix = np.lib.format.open_memmap(target, mode="r+")
            if matrix.shape != shape or matrix.dtype != dtype:
                raise ValueError(f"Existing feature shape/type differs: {target}")
        previous_source, raw = None, None
        elapsed = []
        for number, i in enumerate(indices):
            view = views[i]
            s = int(view["source_index"])
            if s != previous_source:
                raw = source_bytes(index, sources[s])
                previous_source = s
            image = augmented_bytes(raw, view)
            if digest(image) != view["input_sha256"]:
                raise ValueError(f"Augmentation replay differs: {view['view_id']}")
            if number == 0:
                describe_image(image, dataset, method, entries)
            start = perf_counter_ns()
            values = describe_image(image, dataset, method, entries)
            elapsed.append(perf_counter_ns() - start)
            if values.shape != (shape[1],) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {method} output at {i}")
            matrix[i] = values
            if number % 50 == 0:
                matrix.flush()
                print(f"{method}: {number + 1}/{len(indices)}", flush=True)
        matrix.flush()
        del matrix
        np.save(target.with_suffix(f".shard{shard}-of-{shards}.timing.npy"),
                np.asarray(elapsed, dtype=np.int64))
        write_json(marker, config)


def real_features(matrix):
    if np.iscomplexobj(matrix):
        return np.concatenate((matrix.real, matrix.imag), axis=1)
    return np.asarray(matrix)


def load_features(output, method, entries):
    path = feature_path(output, method, entries)
    config = _read_cohort(output, entries)
    markers = list(path.parent.glob(path.stem + ".shard*-of-*.json"))
    completed = set()
    for marker in markers:
        tag = marker.name.removeprefix(path.stem + ".shard").removesuffix(".json")
        a, b = map(int, tag.split("-of-"))
        if b != config["shards"] or json.loads(marker.read_text()) != config:
            raise ValueError("Mixed shard settings; use a fresh output folder")
        completed.add(a)
    if completed != set(range(config["shards"])):
        raise ValueError(f"Incomplete feature shards for {method}: {path}")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    dtype = np.dtype("complex128" if method == "full_bispectrum" else "float64")
    if matrix.shape != (config["views"], width(method, entries)) or matrix.dtype != dtype:
        raise ValueError(f"Feature shape or type differs: {path}")
    return matrix


def distances(output, method, entries):
    """Cache direct squared Euclidean distances on the stored coordinates."""
    features = load_features(output, method, entries)
    folder = Path(output) / "distances" / f"{method}_{entries}"
    folder.mkdir(parents=True, exist_ok=True)
    radial_width = 64 if entries == 128 else 512
    columns = ((slice(0, radial_width), slice(radial_width, None))
               if method == "combined" else (slice(None),))
    paths = []
    for i, column in enumerate(columns):
        path = folder / f"block{i}.npy"
        paths.append(path)
        with FileLock(str(path.with_suffix(".lock"))):
            complete = path.with_suffix(".complete")
            n = len(features)
            if complete.exists():
                cached = np.load(path, mmap_mode="r", allow_pickle=False)
                if cached.shape != (n, n) or cached.dtype != np.float64:
                    raise ValueError(f"Invalid distance cache: {path}")
                continue
            values = np.ascontiguousarray(real_features(features[:, column]))
            # The combined coordinates already preserve the archived input
            # precision and weighted boundary compression. Do not round again.
            if n <= 3280:
                matrix = squareform(pdist(values, metric="sqeuclidean"))
                np.save(path, matrix, allow_pickle=False)
            else:
                matrix = np.lib.format.open_memmap(path, mode="w+", dtype="float64", shape=(n, n))
                for start in range(0, n, 64):
                    rows = values[start:start + 64]
                    matrix[start:start + len(rows)] = cdist(rows, values, metric="sqeuclidean")
                matrix.flush()
            del matrix
            complete.write_text("Complete\n")
    return [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]


def _gather(matrix, rows, columns):
    out = np.empty((len(rows), len(columns)), dtype=np.float64)
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        out[start:start + len(batch)] = matrix[np.ix_(batch, columns)]
    return out


def scaled_blocks(blocks, fit, query, weight=0.5, *, normalize_single=False):
    """Scale the selected distance blocks using only the fitting partition."""
    if len(blocks) == 1:
        fitted = _gather(blocks[0], fit, fit)
        queried = _gather(blocks[0], query, fit)
        if normalize_single:
            mean = float(fitted.mean())
            if not np.isfinite(mean) or mean <= 0:
                raise ValueError("Training distances must have a positive finite mean")
            fitted /= mean
            queried /= mean
            return fitted, queried, [mean]
        return fitted, queried, []
    if len(blocks) != 2 or weight != 0.5:
        raise ValueError("The combined sketch uses two equally weighted blocks")
    means = []
    for i, matrix in enumerate(blocks):
        block = _gather(matrix, fit, fit)
        mean = float(block.mean())
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError("Training distances must have a positive finite mean")
        means.append(mean)
        block /= mean
        block *= 0.5
        if i == 0:
            fitted = block
        else:
            fitted += block
        del block
    queried = np.empty((len(query), len(fit)), dtype=np.float64)
    for start in range(0, len(query), 64):
        rows = query[start:start + 64]
        target = queried[start:start + len(rows)]
        for i, (matrix, mean) in enumerate(zip(blocks, means, strict=True)):
            values = matrix[np.ix_(rows, fit)] / mean
            values *= 0.5
            if i == 0:
                target[:] = values
            else:
                target += values
    return fitted, queried, means


def partition(dataset, entries, run):
    methods_for(dataset, entries)
    if not 1 <= run <= 20:
        raise ValueError("Expected a run from 1 through 20")
    spec = protocol(dataset)
    split = spec["splits"][run - 1]
    if split["run"] != run:
        raise ValueError("Expected a run from 1 through 20")
    train = np.asarray(split["train_indices"], dtype=int)
    test = np.asarray(split["test_indices"], dtype=int)
    folds = [np.asarray(val, dtype=int) for val in split["validation_folds"]]
    if len(folds) != 5 or not np.array_equal(np.sort(np.concatenate(folds)), train):
        raise ValueError("Inner folds must partition the outer training sources")
    if not np.array_equal(np.sort(np.r_[train, test]), np.arange(len(spec["sources"]))):
        raise ValueError("Invalid train/test partition")
    labels = np.asarray([row["label"] for row in spec["sources"]])
    if dataset == "leaf" and entries == 768:
        def expand(rows):
            return (rows[:, None] * VARIANTS + np.arange(VARIANTS)).ravel()
        labels = np.repeat(labels, VARIANTS)
        train, test = expand(train), expand(test)
        folds = [expand(val) for val in folds]
    return labels, train, test, [(np.setdiff1d(train, val), val) for val in folds]


def _kernel(values, gamma, out=None):
    if out is None:
        out = np.empty_like(values)
    np.multiply(values, -gamma, out=out)
    np.exp(out, out=out)
    return out


def search(blocks, labels, folds, checkpoint=None, *, normalize_single=False):
    """Evaluate each grid pair on the same five training/validation folds."""
    rows = [dict(C=c, gamma=gamma) for c, gamma in GRID]
    fold_means = []
    for i, (fit, validation) in enumerate(folds):
        col = f"fold_{i+1}_correct"
        path = Path(checkpoint) / f"fold_{i+1}.json" if checkpoint is not None else None
        previous = json.loads(path.read_text()) if path is not None and path.exists() else None
        hits = []
        if previous is not None:
            if previous["fit"] != fit.tolist() or previous["validation"] != validation.tolist():
                raise ValueError("Existing fold settings differ")
            if previous.get("normalize_single", False) != normalize_single:
                raise ValueError("Existing fold normalization differs")
            hits = previous["correct"]
            if (len(hits) > len(GRID) or len(hits) % len(C_VALUES)
                    or any(not 0 <= h <= len(validation) for h in hits)):
                raise ValueError("Invalid fold checkpoint")
        if len(hits) != len(GRID):
            train_d, val_d, means = scaled_blocks(
                blocks, fit, validation, normalize_single=normalize_single)
            if previous is not None and previous["block_means"] != means:
                raise ValueError("Restarted fold normalization differs")
            train_kernel, val_kernel = np.empty_like(train_d), np.empty_like(val_d)
            for gamma in GAMMA_VALUES[len(hits) // len(C_VALUES):]:
                _kernel(train_d, gamma, train_kernel)
                _kernel(val_d, gamma, val_kernel)
                for c in C_VALUES:
                    model = SVC(C=c, kernel="precomputed", cache_size=256).fit(
                        train_kernel, labels[fit])
                    hits.append(int(np.count_nonzero(model.predict(val_kernel) == labels[validation])))
                    del model
                if path is not None:
                    write_json(path, dict(fit=fit.tolist(), validation=validation.tolist(),
                                          correct=hits, block_means=means,
                                          normalize_single=normalize_single))
            del train_d, val_d, train_kernel, val_kernel
        else:
            means = previous["block_means"]
        fold_means.append(means)
        for row, hit in zip(rows, hits, strict=True):
            row[col] = hit
        print(f"Fold {i+1}/{len(folds)} complete", flush=True)
    sizes = [len(val) for _, val in folds]
    for row in rows:
        score = sum(Fraction(row[f"fold_{i+1}_correct"], n) for i, n in enumerate(sizes))
        row["cv_mean_percent"] = float(100 * score / len(folds))
    # The grid is ordered by ascending gamma, then C. max retains the first tie.
    return max(rows, key=lambda r: r["cv_mean_percent"]), rows, fold_means


def model_folder(output, method, entries):
    suffix = "_mean_scaled" if method == "full_bispectrum" else ""
    return Path(output) / "models" / f"{method}_{entries}{suffix}"


def distance_scaling(method):
    return {"full_bispectrum": "fit_mean", "combined": "equal_weight"}.get(method, "raw")


def classify(dataset, output, methods=None, entries=128, runs=range(1, 21)):
    methods = select_methods(dataset, entries, methods)
    runs = tuple(runs)
    if not runs or any(not 1 <= run <= 20 for run in runs) or len(set(runs)) != len(runs):
        raise ValueError("Choose distinct runs from 1 through 20")
    cohort = _read_cohort(output, entries)
    if cohort["dataset"] != dataset or cohort["views"] != len(view_records(dataset, entries)):
        raise ValueError("Classification requires all views of the selected dataset")
    output = Path(output)
    rows = []
    for method in methods:
        normalize_single = method == "full_bispectrum"
        blocks = distances(output, method, entries)
        for run in runs:
            labels, train, test, folds = partition(dataset, entries, run)
            folder = model_folder(output, method, entries) / f"run{run:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            score_path = folder / "score.json"
            if score_path.exists():
                row = json.loads(score_path.read_text())
                if row.get("dataset") != dataset or row.get("folds") != 5:
                    raise ValueError(f"Existing run uses different settings: {folder}")
                if normalize_single and row.get("distance_scaling") != "fit_mean":
                    raise ValueError(f"Existing run uses different normalization: {folder}")
            else:
                winner, grid, fold_means = search(
                    blocks, labels, folds, checkpoint=folder, normalize_single=normalize_single)
                c, gamma = winner["C"], winner["gamma"]
                train_d, test_d, means = scaled_blocks(
                    blocks, train, test, normalize_single=normalize_single)
                model = SVC(C=c, kernel="precomputed", cache_size=256).fit(
                    _kernel(train_d, gamma, train_d), labels[train])
                prediction = model.predict(_kernel(test_d, gamma, test_d))
                del model, train_d, test_d
                hits = int(np.count_nonzero(prediction == labels[test]))
                row = dict(dataset=dataset, method=method, entries=entries,
                           output_entries=width(method, entries), run=run,
                           folds=5, candidates=len(GRID), C=c, gamma=gamma,
                           cv_mean_percent=winner["cv_mean_percent"],
                           train_views=len(train), correct=hits, test_views=len(test),
                           accuracy=100 * hits / len(test),
                           distance_scaling=distance_scaling(method))
                write_csv(folder / "validation.csv", grid)
                write_json(folder / "normalization.json",
                           dict(fold_train_block_means=fold_means, refit_train_block_means=means))
                write_csv(folder / "predictions.csv", [
                    dict(index=int(i), truth=labels[i], prediction=p)
                    for i, p in zip(test, prediction, strict=True)])
                write_json(score_path, row)
            rows.append(row)
            print(f"{method} run {run}: {row['correct']}/{row['test_views']}", flush=True)
        del blocks
    # Include completed runs from earlier invocations, so separate runs can be resumed.
    all_rows = [json.loads(path.read_text()) for method in methods_for(dataset, entries)
                for path in sorted(model_folder(output, method, entries).glob("run*/score.json"))]
    for row in all_rows:
        if row["method"] == "full_bispectrum" and row.get("distance_scaling") != "fit_mean":
            raise ValueError("Existing bispectrum score uses different normalization")
        row.setdefault("distance_scaling", distance_scaling(row["method"]))
    write_csv(output / f"scores_{entries}.csv", all_rows)
    summary = []
    for method in methods_for(dataset, entries):
        values = [r["accuracy"] for r in all_rows if r["method"] == method]
        if values:
            summary.append(dict(method=method, output_entries=width(method, entries),
                                mean=float(np.mean(values)),
                                sample_std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                                runs=len(values)))
    write_csv(output / f"summary_{entries}.csv", summary)
    return rows
