"""Trace SQUID contours including thin protrusions."""

import cv2
from ._contours import trace_contour


def trace_squid(gray):
    """Use the native tracer and retry on subdivided pixels if it fails."""
    try:
        points, audit = trace_contour(gray)
        return (points, dict(audit, trace_grid_scale=1))
    except ValueError:
        if gray is None or gray.ndim != 2:
            raise
    padding, scale = (2, 2)
    padded = cv2.copyMakeBorder(
        gray, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255
    )
    subdivided = cv2.resize(
        padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    points, audit = trace_contour(subdivided)
    points = (points + 0.5) / scale - 0.5 - padding
    return (points, dict(audit, trace_grid_scale=scale))
