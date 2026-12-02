import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist, squareform

from rotation_invariants import classification as c
from rotation_invariants.io import protocol


class ClassificationProtocol(unittest.TestCase):
    def test_paper_methods_and_cohorts(self):
        self.assertNotIn("zahn_fourier_sampled", c.methods_for("eth80", 128))
        self.assertIn("zahn_fourier_sampled", c.methods_for("leaf", 128))
        for dataset, entries, n in (
            ("eth80", 128, 3280), ("eth80", 768, 3280),
            ("leaf", 128, 1125), ("leaf", 768, 14625),
        ):
            self.assertEqual(len(c.view_records(dataset, entries)), n)
            self.assertEqual(c.methods_for(dataset, 768), ("combined",))
        self.assertEqual(c.width("full_bispectrum", 128), 16384)
        self.assertEqual(c.width("zernike", 128), 132)

    def test_shared_folds_and_grouping(self):
        for dataset, expected in (("eth80", (2788, 492)), ("leaf", (956, 169))):
            spec = protocol(dataset)
            for run in range(1, 21):
                labels, train, test, folds = c.partition(dataset, 128, run)
                self.assertEqual((len(train), len(test)), expected)
                self.assertEqual(len(folds), 5)
                np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(labels)))
                np.testing.assert_array_equal(
                    np.sort(np.concatenate([val for _, val in folds])), train)
                for fit, val in folds:
                    self.assertTrue(np.all(np.diff(fit) > 0))
                    self.assertTrue(np.all(np.diff(val) > 0))
                    self.assertEqual(len(np.intersect1d(fit, val)), 0)
                    np.testing.assert_array_equal(np.sort(np.r_[fit, val]), train)
                    self.assertEqual(set(labels[fit]), set(labels[val]))
                _, high_train, high_test, high_folds = c.partition(dataset, 768, run)
                if dataset == "leaf":
                    np.testing.assert_array_equal(high_train[::13] // 13, train)
                    np.testing.assert_array_equal(high_test[::13] // 13, test)
                    for (fit, val), (large_fit, large_val) in zip(folds, high_folds, strict=True):
                        np.testing.assert_array_equal(large_fit[::13] // 13, fit)
                        np.testing.assert_array_equal(large_val[::13] // 13, val)
                        self.assertEqual(len(np.intersect1d(large_fit // 13, large_val // 13)), 0)
                    for a, b in [(train, test), *folds]:
                        hashes = [row["sha256"] for row in spec["sources"]]
                        self.assertFalse({hashes[i] for i in a} & {hashes[i] for i in b})
                else:
                    np.testing.assert_array_equal(high_train, train)
                    np.testing.assert_array_equal(high_test, test)
                    for base, high in zip(folds, high_folds, strict=True):
                        for left, right in zip(base, high, strict=True):
                            np.testing.assert_array_equal(left, right)

    def test_fit_only_scaling(self):
        features = np.array([[0., 1.], [2., 3.], [4., 7.], [30., 50.]])
        blocks = [squareform(pdist(features[:, i:i+1], "sqeuclidean")) for i in range(2)]
        fit, query = np.arange(3), np.array([3])
        train, test, scales = c.scaled_blocks(blocks, fit, query)
        np.testing.assert_array_equal(scales, [b[np.ix_(fit, fit)].mean() for b in blocks])
        np.testing.assert_array_equal(train, sum(0.5 * b[np.ix_(fit, fit)] / s
                                                 for b, s in zip(blocks, scales)))
        np.testing.assert_array_equal(test, sum(0.5 * b[np.ix_(query, fit)] / s
                                                for b, s in zip(blocks, scales)))
        raw_train, raw_test, raw_scales = c.scaled_blocks(blocks[:1], fit, query)
        np.testing.assert_array_equal(raw_train, blocks[0][np.ix_(fit, fit)])
        np.testing.assert_array_equal(raw_test, blocks[0][np.ix_(query, fit)])
        self.assertEqual(raw_scales, [])
        scaled_train, scaled_test, scale = c.scaled_blocks(
            blocks[:1], fit, query, normalize_single=True)
        self.assertEqual(scale, [float(raw_train.mean())])
        np.testing.assert_array_equal(scaled_train, raw_train / scale[0])
        np.testing.assert_array_equal(scaled_test, raw_test / scale[0])
        self.assertAlmostEqual(scaled_train.mean(), 1.)
        np.testing.assert_array_equal(blocks[0][np.ix_(fit, fit)], raw_train)

    def test_grid_and_tie_break(self):
        self.assertEqual(len(c.GRID), 110)
        self.assertEqual(c.GRID[0], (2.**-5, 2.**-15))
        self.assertEqual(c.GRID[-1], (2.**15, 2.**3))
        self.assertEqual(c.GRID, tuple(sorted(c.GRID, key=lambda pair: (pair[1], pair[0]))))
        labels = np.arange(10) % 2
        values = np.arange(10, dtype=float)[:, None]
        blocks = [squareform(pdist(values, "sqeuclidean"))]
        folds = [(np.setdiff1d(np.arange(10), val), val)
                 for val in np.array_split(np.arange(10), 5)]

        class SameScore:
            def __init__(self, **kwargs):
                pass

            def fit(self, training, target):
                return self

            def predict(self, query):
                return np.zeros(len(query), dtype=int)

        with tempfile.TemporaryDirectory() as folder, patch.object(c, "SVC", SameScore):
            winner, grid, _ = c.search(blocks, labels, folds, checkpoint=Path(folder))
            self.assertEqual(winner, grid[0])
            self.assertEqual(winner["cv_mean_percent"], 50.)
            _, resumed, _ = c.search(blocks, labels, folds, checkpoint=Path(folder))
            self.assertEqual(grid, resumed)
            with self.assertRaisesRegex(ValueError, "fold normalization"):
                c.search(blocks, labels, folds, checkpoint=Path(folder),
                         normalize_single=True)
            normalized = Path(folder) / "mean_scaled"
            _, scaled_grid, means = c.search(
                blocks, labels, folds, checkpoint=normalized, normalize_single=True)
            self.assertEqual(grid, scaled_grid)
            self.assertEqual(means, [[float(blocks[0][np.ix_(fit, fit)].mean())]
                                     for fit, _ in folds])
            _, resumed, resumed_means = c.search(
                blocks, labels, folds, checkpoint=normalized, normalize_single=True)
            self.assertEqual(scaled_grid, resumed)
            self.assertEqual(means, resumed_means)
            self.assertEqual(c.model_folder(folder, "full_bispectrum", 128).name,
                             "full_bispectrum_128_mean_scaled")
            self.assertEqual(c.model_folder(folder, "zernike", 128).name, "zernike_128")


if __name__ == "__main__":
    unittest.main()
