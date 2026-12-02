"""Sampling and invariant descriptors for ordered planar outlines."""

import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.fft import rfft, irfft


def standardize_outline(path):
    points = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if points.shape[1] != 2 or len(points) < 3 or (not np.isfinite(points).all()):
        raise ValueError(f"Invalid point coordinates in {path}")
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]
    if np.array_equal(points[0], points[-1]):
        points = points[:-1]
    polygon = Polygon(points)
    adjustments = []
    if not polygon.is_valid:
        valid = shapely.make_valid(polygon)
        components = [
            part for part in shapely.get_parts(valid) if part.geom_type == "Polygon"
        ]
        if not components:
            raise ValueError(f"Could not recover a polygon from {path}")
        adjustments.append(
            {
                "file": path.name,
                "polygon_areas": [part.area for part in components],
                "action": "Use the exterior of the largest valid polygon.",
            }
        )
        polygon = max(components, key=lambda part: part.area)
        outer = np.asarray(polygon.exterior.coords)[:-1]
        if shapely.is_ccw(polygon.exterior) != shapely.is_ccw(
            shapely.LinearRing(points)
        ):
            outer = outer[::-1]
        start = np.argmin(np.linalg.norm(outer - points[0], axis=1))
        points = np.roll(outer, -start, axis=0)
        polygon = Polygon(points)
    if polygon.area <= 0:
        raise ValueError(f"Expected a positive-area outline in {path}")
    center = polygon.centroid
    if not polygon.contains(center):
        center = polygon.representative_point()
        adjustments.append(
            {
                "file": path.name,
                "center_xy": list(center.coords[0]),
                "action": "Use an interior point because the centroid is not interior.",
            }
        )
    points = points - np.asarray(center.coords)[0]
    return (points / np.max(np.linalg.norm(points, axis=1)), adjustments)


def radial_profiles(shapes, m, hit):
    """Ray/edge intersections in batches to bound temporary memory."""
    angles = np.arange(m) * (2 * np.pi / m)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    profiles = np.empty((len(shapes), m))
    for i, points in enumerate(shapes):
        edges = np.roll(points, -1, axis=0) - points
        numerator = points[:, 0] * edges[:, 1] - points[:, 1] * edges[:, 0]
        for offset in range(0, m, 128):
            direction = rays[offset : offset + 128]
            dx, dy = (direction[:, :1], direction[:, 1:])
            denominator = dx * edges[:, 1] - dy * edges[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                radius = numerator / denominator
                along = (points[:, 0] * dy - points[:, 1] * dx) / denominator
            good = (
                (np.abs(denominator) > 1e-14)
                & (radius >= 0)
                & (along >= -1e-10)
                & (along <= 1 + 1e-10)
            )
            if hit == "farthest":
                result = np.max(radius, axis=1, where=good, initial=-np.inf)
            else:
                result = np.min(radius, axis=1, where=good, initial=np.inf)
            if not np.isfinite(result).all():
                raise ValueError(
                    f"A ray missed outline {i} at resolution {m}; no shapes dropped."
                )
            profiles[i, offset : offset + len(direction)] = result
    return profiles


def exponential_sketch(signals):
    m = signals.shape[-1]
    left = rfft(np.exp(-signals))
    right = rfft(np.exp(signals))
    return 2 * np.pi / m * irfft(left.conj() * right, n=m)


def boundary_samples(shapes, m):
    samples = np.empty((len(shapes), m), dtype=np.complex128)
    for i, points in enumerate(shapes):
        closed = np.vstack((points, points[0]))
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        targets = arc[-1] / m * np.arange(m)
        samples[i].real = np.interp(targets, arc, closed[:, 0])
        samples[i].imag = np.interp(targets, arc, closed[:, 1])
    return samples


def boundary_directions(samples):
    chords = np.roll(samples, -1, axis=1) - samples
    if np.any(np.abs(chords) < 1e-15):
        raise ValueError(
            f"An outline has a zero-length sampled chord at m={samples.shape[1]}"
        )
    return np.arctan2(chords.imag, chords.real)


def boundary_sketch(angles):
    """Exact chord-distance sketch. Even lag symmetry halves the work."""
    count, m = angles.shape
    features = np.empty((count, m))
    features[:, 0] = 2 * np.pi
    indices = np.arange(m)
    for offset in range(1, m // 2 + 1, 16):
        lags = np.arange(offset, min(offset + 16, m // 2 + 1))
        shifted = (indices[None, :] + lags[:, None]) % m
        delta = angles[:, shifted] - angles[:, None, :]
        np.sin(delta * 0.5, out=delta)
        np.abs(delta, out=delta)
        delta *= -2
        np.exp(delta, out=delta)
        values = 2 * np.pi * delta.mean(axis=-1)
        features[:, lags] = values
        features[:, m - lags] = values
    return features


def compress_boundary(values):
    """Drop the constant lag and retain pairwise distances under lag symmetry."""
    values = np.asarray(values, dtype=np.float64)
    m = values.shape[-1]
    if m < 2:
        raise ValueError("At least two boundary lags are required")
    reduced = values[..., 1 : m // 2 + 1].copy()
    reduced[..., : (m - 1) // 2] *= np.sqrt(2.0)
    return reduced


def boundary_descriptor(samples):
    return boundary_sketch(boundary_directions(samples))


def max_filter_templates(m, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, m]))
    templates = rng.standard_normal((2 * m, m))
    templates -= templates.mean(axis=1, keepdims=True)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    return rfft(templates).conj()


def max_filter(signals, templates_fft):
    count, m = signals.shape
    spectra = rfft(signals - signals.mean(axis=1, keepdims=True))
    features = np.empty((count, len(templates_fft)))
    for i, spectrum in enumerate(spectra):
        for offset in range(0, len(templates_fft), 256):
            filters = templates_fft[offset : offset + 256]
            correlations = irfft(filters * spectrum, n=m, axis=1)
            features[i, offset : offset + len(filters)] = correlations.max(axis=1)
    return features
