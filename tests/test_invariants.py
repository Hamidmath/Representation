import unittest
import numpy as np
from rotation_invariants import sketch, multi_temperature_sketch, describe_outline
from rotation_invariants._geometry import compress_boundary, boundary_sketch
from rotation_invariants._resampling import sampled_polygon


class Invariants(unittest.TestCase):
    def test_fft_matches_direct_lag_definition(self):
        f = np.random.default_rng(31).normal(size=(3, 17))
        direct = np.stack(
            [
                2 * np.pi * np.exp(np.roll(f, -k, axis=-1) - f).mean(axis=-1)
                for k in range(f.shape[-1])
            ],
            axis=-1,
        )
        np.testing.assert_allclose(sketch(f), direct, rtol=2e-13, atol=2e-13)

    def test_cyclic_shift_offset_and_reverse_complement(self):
        f = np.array([0.0, 0.2, 0.9, 0.3, 1.4, 0.7, 0.1])
        v = sketch(f)
        np.testing.assert_allclose(v, sketch(np.roll(f, 3) + 12), atol=1e-12)
        np.testing.assert_allclose(
            v, sketch(-f[(-np.arange(len(f))) % len(f)]), atol=1e-12
        )
        np.testing.assert_allclose(multi_temperature_sketch(f)[0], v, atol=1e-12)

    def test_homometric_example(self):
        f, g = [0, 0, 1, 1, 1, 2], [0, 1, 0, 1, 2, 1]
        np.testing.assert_allclose(abs(np.fft.fft(f)) ** 2, abs(np.fft.fft(g)) ** 2)
        self.assertGreater(np.linalg.norm(sketch(f) - sketch(g)), 1)

    def test_boundary_and_fourier_geometric_invariances(self):
        points = np.array(
            [[0.0, 0.0], [4, 0], [4, 1], [2.4, 1], [2.4, 2.7], [1, 3.4], [0, 2]]
        )
        angle = 0.73
        rot = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        for method in ("boundary_sketch", "zahn_fourier"):
            a = describe_outline(points, method, 64)
            b = describe_outline(3.7 * (points @ rot.T) + [12, -4], method, 64)
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)

    def test_compressed_lags_preserve_squared_distance(self):
        rng = np.random.default_rng(32)
        for m in (7, 8, 15, 16):
            full = boundary_sketch(rng.uniform(-np.pi, np.pi, size=(2, m)))
            reduced = compress_boundary(full)
            self.assertEqual(reduced.shape, (2, m // 2))
            np.testing.assert_allclose(
                np.linalg.norm(full[0] - full[1]) ** 2,
                np.linalg.norm(reduced[0] - reduced[1]) ** 2,
                rtol=1e-14,
            )

    def test_shape_descriptor_dimensions(self):
        points = np.array([[0.0, 0.0], [4.0, 0.0], [3.5, 2.0], [1.0, 3.0]])
        for method, entries, expected in (
            ("combined", 128, 128),
            ("combined", 768, 768),
            ("boundary_sketch", 128, 128),
            ("radial_sketch", 128, 128),
            ("max_filter", 128, 128),
            ("full_bispectrum", 128, 16384),
            ("zahn_fourier", 128, 128),
            ("zahn_fourier_sampled", 128, 128),
        ):
            result = describe_outline(points, method, entries)
            self.assertEqual(result.shape, (expected,))
            self.assertTrue(np.isfinite(result).all())

    def test_resampled_fourier_starts_at_leftmost(self):
        from shapely.geometry import Polygon

        square = np.array([[2.0, 2.0], [0.0, 2.0], [0.0, 0.0], [2.0, 0.0]])
        sample = sampled_polygon(square, 128)
        np.testing.assert_array_equal(sample[0], [0.0, 0.0])
        self.assertEqual(sample.shape, (128, 2))
        self.assertTrue(Polygon(sample).is_valid)


if __name__ == "__main__":
    unittest.main()
