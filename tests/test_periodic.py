import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from rotation_invariants._periodic_distance import DistanceCalculator
from rotation_invariants._periodic_features import radial_features, max_filter_features
from rotation_invariants.periodic import (
    _encode,
    _explicit_distances,
    _groups,
    _noise_inputs,
    _predict,
    _scales,
    training_distances,
)


class PeriodicExperiments(unittest.TestCase):
    def test_radial_and_max_filter_against_direct_cyclic_formulas(self):
        x = np.random.default_rng(7).normal(size=(3, 9))
        m = x.shape[1]
        direct = np.stack(
            [
                2 * np.pi * np.exp(np.roll(x, -lag, axis=1) - x).mean(axis=1)
                for lag in range(m)
            ],
            axis=1,
        )
        np.testing.assert_allclose(radial_features(x), direct, rtol=1e-12, atol=1e-12)
        rng = np.random.default_rng(np.random.SeedSequence([2028, m]))
        templates = rng.standard_normal((m, m))
        templates -= templates.mean(axis=1, keepdims=True)
        templates /= np.linalg.norm(templates, axis=1, keepdims=True)
        target = np.stack(
            [
                (np.roll(x, lag, axis=1) - x.mean(axis=1, keepdims=True)) @ templates.T
                for lag in range(m)
            ]
        ).max(axis=0)
        np.testing.assert_allclose(
            max_filter_features(x, template_count=m), target, rtol=1e-12, atol=1e-12
        )

    def test_full_bispectrum_keeps_dc_and_matches_direct_distances(self):
        rng = np.random.default_rng(8)
        for m in (9, 10):
            x = rng.normal(size=(4, m)) + 2.0
            x[3] = np.roll(x[0], 3)
            spectrum = np.fft.fft(x, axis=1)
            indices = (np.arange(m)[:, None] + np.arange(m)[None, :]) % m
            b = (
                spectrum[:, :, None]
                * spectrum[:, None, :]
                * spectrum[:, indices].conj()
            )
            direct = np.sum(abs(b[:, None] - b[None, :]) ** 2, axis=(2, 3))
            calculator = DistanceCalculator(x, storage="float64")
            squared = calculator.distance(slice(0, 4), slice(0, 4))
            np.testing.assert_allclose(squared, direct, rtol=1e-12, atol=1e-9)

    def test_shared_noise_and_dataset_specific_centering(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(3, 8)) + 2
        z = rng.standard_normal(x.shape)
        for p in (1, 7):
            noisy = x + 3.2 * p / 100 * z
            np.testing.assert_allclose(_noise_inputs("ppmnist", x, z, 3.2, p), noisy)
            centered = noisy - noisy.mean(axis=1, keepdims=True)
            np.testing.assert_allclose(
                _noise_inputs("starlight", x, z, 3.2, p), centered
            )

    def test_distance_cache_fold_scales_and_support_scoring(self):
        rng = np.random.default_rng(23)
        x, y = rng.normal(size=(30, 10)), rng.normal(size=(6, 10))
        labels = np.arange(30) % 3
        folds = np.empty(30, dtype=np.int8)
        for i, (_, held) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=9).split(x, labels)
        ):
            folds[held] = i
        groups = _groups(folds)
        for dataset in ("starlight", "ppmnist"):
            for method in ("radial_sketch", "max_filter", "full_bispectrum"):
                with TemporaryDirectory() as temporary:
                    folder = Path(temporary)
                    options = dict(device="cpu", jobs=1, tile_size=8)
                    matrix = training_distances(dataset, method, x, folder, **options)
                    np.testing.assert_array_equal(matrix.diagonal(), 0.0)
                    cached = training_distances(dataset, method, x, folder, **options)
                    np.testing.assert_array_equal(cached, matrix)
                    scales = _scales(matrix, groups, folder, dataset)
                    for (fit, _), scale in zip(groups, scales["fold_training_mean"]):
                        self.assertAlmostEqual(
                            scale / matrix[np.ix_(fit, fit)].mean(dtype=np.float64), 1.0
                        )
                    scale, factor = scales["full_training_mean"], 0.5
                    gamma = factor / scale
                    model = SVC(C=2.0, kernel="precomputed").fit(
                        np.exp(-gamma * matrix.astype(np.float64)), labels
                    )
                    winner = dict(
                        full_training_mean=scale, gamma_factor=factor, final_gamma=gamma
                    )
                    result = _predict(
                        dataset,
                        method,
                        x,
                        y,
                        folder,
                        model,
                        winner,
                        **options,
                        checkpoint=folder / "test.json",
                    )
                    if method == "full_bispectrum":
                        calculator = DistanceCalculator(
                            np.concatenate([x, y]), storage=matrix.dtype
                        )
                        d = calculator.distance(
                            slice(len(x), len(x) + len(y)), slice(0, len(x))
                        )
                    else:
                        train = _encode(method, x, 1)
                        query = _encode(method, y, 1)
                        if dataset == "ppmnist":
                            center = train.mean(axis=0)
                            train -= center
                            query -= center
                        d = _explicit_distances(query, train, dataset)
                    expected = model.predict(np.exp(-gamma * d.astype(np.float64)))
                    np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
