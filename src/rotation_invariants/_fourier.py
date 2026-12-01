"""Zahn–Roskies polygon Fourier amplitudes (1972, equations 7–8)."""

import math
from fractions import Fraction
import numpy as np


def canonical_clockwise(points):
    """Return a nondegenerate clockwise polygon, preserving native vertices.

    The caller supplies one simple exterior.  Repeated consecutive vertices
    and a repeated closing vertex are removed.  A translation and uniform
    scale improve arithmetic without changing any descriptor coefficient.
    """
    vertices = np.asarray(points, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("Expected at least three ordered 2D boundary vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("Boundary vertices must be finite")
    vertices = vertices[np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]]
    if len(vertices) > 1 and np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    if len(vertices) < 3:
        raise ValueError("Boundary needs three distinct vertices")
    vertices = vertices - vertices[0]
    scale = float(np.max(np.abs(vertices)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Boundary must have nonzero finite extent")
    vertices = vertices / scale
    following = np.roll(vertices, -1, axis=0)
    twice_area = float(
        np.sum(vertices[:, 0] * following[:, 1] - vertices[:, 1] * following[:, 0])
    )
    if twice_area == 0:
        raise ValueError("Boundary must enclose positive area")
    if twice_area > 0:
        vertices = vertices[::-1].copy()
    return vertices


def polygon_terms(points):
    """Return normalized arc positions and signed clockwise vertex turns."""
    vertices = canonical_clockwise(points)
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Boundary has a zero or nonfinite edge length")
    incoming = np.roll(edges, 1, axis=0)
    turns = np.arctan2(
        incoming[:, 0] * edges[:, 1] - incoming[:, 1] * edges[:, 0],
        np.sum(incoming * edges, axis=1),
    )
    total_turn = float(np.sum(turns))
    if not np.isclose(total_turn, -math.tau, rtol=0, atol=1e-08):
        raise ValueError(f"Expected a simple clockwise exterior (turn={total_turn})")
    perimeter = float(np.sum(lengths))
    positions = math.tau * np.r_[0.0, np.cumsum(lengths)[:-1]] / perimeter
    return (positions, turns, lengths / perimeter)


def zahn_coefficients(points, harmonics=64):
    """Return a_n,b_n for n=1..harmonics using original polygon Eqs. 7--8."""
    if isinstance(harmonics, bool) or not isinstance(harmonics, int) or harmonics < 1:
        raise ValueError("harmonics must be a positive integer")
    positions, turns, _ = polygon_terms(points)
    orders = np.arange(1, harmonics + 1, dtype=np.float64)
    phase = orders[:, None] * positions[None, :]
    a = -(np.sin(phase) @ turns) / (math.pi * orders)
    b = np.cos(phase) @ turns / (math.pi * orders)
    return (a, b)


def zahn_amplitudes(points, harmonics=64):
    """Return A_n=sqrt(a_n**2+b_n**2), a real starting-point invariant."""
    a, b = zahn_coefficients(points, harmonics)
    output = np.hypot(a, b)
    if output.shape != (harmonics,) or not np.isfinite(output).all():
        raise ValueError("Invalid Zahn--Roskies amplitude vector")
    return output


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_amplitudes(points, harmonics=128):
    """Evaluate the same polygon equations with edge differences in extended precision."""
    vertices = np.asarray(points, dtype=np.longdouble)
    keep = np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]
    vertices = vertices[keep]
    if np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    require(len(vertices) >= 3, "Fourier contour has fewer than three vertices")
    centered = vertices - vertices[0]
    following = np.roll(centered, -1, axis=0)
    signed_area = np.sum(
        centered[:, 0] * following[:, 1] - centered[:, 1] * following[:, 0]
    )
    require(signed_area != 0, "Fourier contour encloses zero area")
    if signed_area > 0:
        vertices = vertices[::-1]
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    require(
        np.all(lengths > 0) and np.isfinite(lengths).all(),
        "Invalid raw contour edge length",
    )
    incoming = np.roll(edges, 1, axis=0)
    left = incoming[:, 0] * edges[:, 1]
    right = incoming[:, 1] * edges[:, 0]
    cross = left - right
    dot = np.sum(incoming * edges, axis=1)
    error = 16 * np.finfo(np.longdouble).eps * (np.abs(left) + np.abs(right))
    for index in np.flatnonzero((dot < 0) & (np.abs(cross) <= error)):
        a, b, c = (
            tuple((Fraction(float(x)) for x in vertices[i % len(vertices)]))
            for i in (index - 1, index, index + 1)
        )
        cross[index] = float(
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        )
    turns = np.arctan2(cross, dot)
    require(
        np.isclose(turns.sum(), -math.tau, rtol=0, atol=1e-08),
        f"Expected a simple clockwise exterior in extended precision (turn={turns.sum()})",
    )
    positions = np.asarray(
        math.tau * np.r_[np.longdouble(0), np.cumsum(lengths)[:-1]] / lengths.sum(),
        dtype=np.float64,
    )
    turns = np.asarray(turns, dtype=np.float64)
    orders = np.arange(1, harmonics + 1, dtype=np.float64)
    phase = orders[:, None] * positions[None, :]
    sine = -(np.sin(phase) @ turns) / (math.pi * orders)
    cosine = np.cos(phase) @ turns / (math.pi * orders)
    return np.hypot(sine, cosine)
