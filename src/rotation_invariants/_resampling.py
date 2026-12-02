"""Repair only nonsimple uniformly sampled polygons using their native contour."""

import numpy as np
from shapely.geometry import Polygon


def _valid(points):
    polygon = Polygon(points)
    return bool(polygon.is_valid and polygon.area > 0)


def _native_boundary(points):
    vertices = np.asarray(points, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("Expected an ordered planar polygon")
    if not np.isfinite(vertices).all():
        raise ValueError("The native boundary must be finite")
    vertices = vertices[np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]]
    if np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    if len(vertices) < 3:
        raise ValueError("Expected at least three distinct native boundary vertices")
    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    vertices = np.roll(vertices, -start, axis=0)
    if len(vertices) < 3 or not _valid(vertices):
        raise ValueError("Cannot repair from a nonsimple native boundary")
    closed = np.vstack((vertices, vertices[0])).astype(np.longdouble)
    edges = np.diff(closed, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    arc = np.r_[np.longdouble(0), np.cumsum(lengths, dtype=np.longdouble)]
    # Very short but positive native edges can fall below one ulp even in
    # the extended-precision cumulative lengths. Preserve those vertices.
    if (
        not np.isfinite(arc).all()
        or np.any(lengths <= 0)
        or np.any(np.diff(arc) < 0)
        or arc[-1] <= 0
    ):
        raise ValueError("Invalid native boundary arclengths")
    return vertices, arc[:-1], arc[-1]


def _simplify(vertices, positions, preferred, perimeter, m):
    """Delete vertices only when replacing their adjacent edges preserves simplicity."""
    while len(vertices) > m:
        # Prioritize retaining original uniform samples, then avoid unusually
        # large arclength gaps in the surviving ordered sample set.
        incoming = (positions - np.roll(positions, 1)) % perimeter
        outgoing = (np.roll(positions, -1) - positions) % perimeter
        gap = incoming + outgoing
        previous, following = (
            np.roll(vertices, 1, axis=0),
            np.roll(vertices, -1, axis=0),
        )
        deviation = np.linalg.norm(vertices - (previous + following) / 2, axis=1)
        order = np.lexsort((np.arange(len(vertices)), deviation, gap, preferred))
        for index in order:
            if index == 0:  # Keep the exact leftmost starting vertex.
                continue
            candidate = np.delete(vertices, index, axis=0)
            if _valid(candidate):
                vertices = candidate
                positions = np.delete(positions, index)
                preferred = np.delete(preferred, index)
                break
        else:
            raise ValueError("No topology-preserving vertex deletion found")
    return vertices, positions, preferred


def _subdivide_native(vertices, positions, preferred, perimeter, m):
    """Insert interior points on native edges if fewer than m remain initially."""
    while len(vertices) < m:
        steps = (np.roll(positions, -1) - positions) % perimeter
        for index in np.argsort(-steps, kind="stable"):
            point = (vertices[index] + vertices[(index + 1) % len(vertices)]) / 2
            position = positions[index] + steps[index] / 2
            candidate = np.insert(vertices, index + 1, point, axis=0)
            if len(np.unique(candidate, axis=0)) == len(candidate) and _valid(
                candidate
            ):
                vertices = candidate
                positions = np.insert(positions, index + 1, position)
                preferred = np.insert(preferred, index + 1, False)
                break
        else:
            raise ValueError("No valid native edge subdivision found")
    return vertices, positions, preferred


def repair_sample(points, sampled, m=128):
    """Return exactly m original-boundary positions forming a valid polygon.

    Try retaining the original uniform samples via a dense refinement and
    topology-preserving simplification; if floating point error makes the
    refined polygon nonsimple, work from the validated native polygon.
    """
    sampled = np.asarray(sampled, dtype=np.float64)
    if sampled.shape != (m, 2) or not np.isfinite(sampled).all():
        raise ValueError("Unexpected uniformly sampled polygon shape")
    native, native_positions, perimeter = _native_boundary(points)
    if not np.array_equal(sampled[0], native[0]):
        raise ValueError("Uniform samples must begin at the native leftmost vertex")
    uniform = np.arange(m, dtype=np.longdouble) * (perimeter / m)

    if _valid(sampled):
        vertices, positions, retained = sampled, uniform, np.ones(m, dtype=bool)
        method = "already_simple"
    else:
        # Splitting native edges at the uniform sample locations leaves the
        # same contour in exact arithmetic. Keep native vertices at coincident
        # arclengths to avoid losing a corner due to interpolation roundoff.
        positions = np.r_[native_positions, uniform]
        vertices = np.vstack((native, sampled))
        preferred = np.r_[np.zeros(len(native), dtype=bool), np.ones(m, dtype=bool)]
        order = np.argsort(positions, kind="stable")
        positions, vertices, preferred = (
            positions[order],
            vertices[order],
            preferred[order],
        )
        # Deduplicate coordinates, not arclength values: distinct vertices
        # on extremely short native edges may share a rounded position.
        _, first, inverse = np.unique(
            vertices, axis=0, return_index=True, return_inverse=True
        )
        retain_preferred = np.zeros(len(first), dtype=bool)
        np.logical_or.at(retain_preferred, inverse, preferred)
        unique = np.sort(first)
        vertices, positions, preferred = (
            vertices[unique],
            positions[unique],
            retain_preferred[inverse[unique]],
        )

        if len(np.unique(vertices, axis=0)) == len(vertices) and _valid(vertices):
            method = "refine_then_topology_preserving_simplification"
        else:
            # Native polygon is valid by construction. Ear removal provides a
            # topology-preserving deletion while more than three vertices remain.
            vertices, positions = native.copy(), native_positions.copy()
            preferred = np.isin(positions, uniform)
            method = "native_topology_preserving_fallback"

        if len(vertices) > m:
            vertices, positions, retained = _simplify(
                vertices, positions, preferred, perimeter, m
            )
        else:
            vertices, positions, retained = _subdivide_native(
                vertices, positions, preferred, perimeter, m
            )

    if (
        vertices.shape != (m, 2)
        or not np.array_equal(vertices[0], native[0])
        or len(np.unique(vertices, axis=0)) != m
        or not _valid(vertices)
    ):
        raise ValueError("Repaired polygon failed size, anchor, or topology checks")
    displacement = np.abs(positions - uniform)
    spatial_displacement = np.linalg.norm(vertices - sampled, axis=1)
    steps = (np.roll(positions, -1) - positions) % perimeter
    return vertices, {
        "method": method,
        "vertices": int(m),
        "original_uniform_samples_retained": int(retained.sum()),
        "native_perimeter": float(perimeter),
        "target_arclength_step": float(perimeter / m),
        "minimum_arclength_step": float(np.min(steps)),
        "maximum_arclength_step": float(np.max(steps)),
        "max_arclength_displacement": float(np.max(displacement)),
        "rms_arclength_displacement": float(np.sqrt(np.mean(displacement**2))),
        "max_arclength_displacement_in_sample_steps": float(
            np.max(displacement) * m / perimeter
        ),
        "max_spatial_displacement": float(np.max(spatial_displacement)),
        "rms_spatial_displacement": float(np.sqrt(np.mean(spatial_displacement**2))),
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resample_leftmost(points, m=128):
    """Return m samples in the supplied boundary's traversal order.

    The first sample is the vertex with minimum x (minimum image y breaks
    ties). The remaining points are separated by a uniform distance along
    the original closed boundary, including across its closing edge. The
    polygon joining the returned samples need not itself be simple: callers
    requiring simple polygons must verify that property independently.
    """
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 3:
        raise ValueError("The sample count must be an integer of at least three")

    vertices = np.asarray(points, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("Expected at least three ordered boundary vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("Boundary vertices must be finite")

    # Remove only repeated consecutive positions and a repeated closing point.
    # This leaves the original piecewise-linear boundary unchanged.
    keep = np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]
    vertices = vertices[keep]
    if np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    if len(vertices) < 3:
        raise ValueError("A closed boundary needs at least three distinct positions")

    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    vertices = np.roll(vertices, -start, axis=0)
    closed = np.vstack((vertices, vertices[0]))
    edges = np.diff(closed, axis=0)
    edge_lengths = np.hypot(edges[:, 0], edges[:, 1])
    arc = np.r_[0.0, np.cumsum(edge_lengths)]
    if not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0):
        raise ValueError("Boundary arc lengths must be finite and strictly increasing")

    targets = (arc[-1] / m) * np.arange(m)
    samples = np.column_stack(
        [
            np.interp(targets, arc, closed[:, 0]),
            np.interp(targets, arc, closed[:, 1]),
        ]
    )
    if not np.isfinite(samples).all() or len(np.unique(samples, axis=0)) != m:
        raise ValueError(
            "Equal-arc-length sampling did not yield distinct finite positions"
        )
    chords = np.roll(samples, -1, axis=0) - samples
    if np.any(np.hypot(chords[:, 0], chords[:, 1]) <= 0):
        raise ValueError("Equal-arc-length sampling produced a zero-length chord")
    return samples


def precise_sample(points, m):
    vertices = np.asarray(points, dtype=np.longdouble)
    vertices = vertices[np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]]
    if np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    vertices = np.roll(vertices, -start, axis=0)
    closed = np.vstack((vertices, vertices[0]))
    edges = np.diff(closed, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    require(np.all(lengths > 0), "Nonpositive original edge")
    arc = np.r_[np.longdouble(0), np.cumsum(lengths)]
    targets = (arc[-1] / m) * np.arange(m, dtype=np.longdouble)
    segment = np.searchsorted(arc, targets, side="right") - 1
    samples = (
        closed[segment]
        + edges[segment] * ((targets - arc[segment]) / lengths[segment])[:, None]
    )
    samples[0] = vertices[0]
    samples = np.asarray(samples, dtype=np.float64)
    require(
        np.isfinite(samples).all() and len(np.unique(samples, axis=0)) == m,
        "Invalid sampled points after extended-precision interpolation",
    )
    return samples


def sampled_polygon(points, m):
    try:
        polygon = resample_leftmost(points, m)
    except ValueError as error:
        if str(error) != "Boundary arc lengths must be finite and strictly increasing":
            raise
        polygon = precise_sample(points, m)
    if not Polygon(polygon).is_valid:
        polygon, _ = repair_sample(points, polygon, m)
    return polygon
