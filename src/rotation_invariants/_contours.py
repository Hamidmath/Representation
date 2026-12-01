"""Trace supplied black-on-white contour images."""

import json
import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

KERNELS = (0, 3, 5, 7, 9)
COVERAGE_MINIMUM = 0.999
AREA_HULL_MINIMUM = 0.05


def candidate(mask, original, dominant, dominant_hull_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    boundary = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(boundary) < 3:
        return None
    raw_polygon = Polygon(boundary)
    geometry = raw_polygon if raw_polygon.is_valid else shapely.make_valid(raw_polygon)
    polygons = [
        part for part in shapely.get_parts(geometry) if part.geom_type == "Polygon"
    ]
    if not polygons:
        return None
    polygon = max(polygons, key=lambda part: part.area)
    points = np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1]
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 0:
        return None
    filled = np.zeros_like(mask)
    cv2.fillPoly(filled, [np.rint(points).astype(np.int32)], 1)
    tolerance = cv2.dilate(filled, np.ones((3, 3), dtype=np.uint8))
    dominant_coverage = float(
        np.count_nonzero(tolerance & dominant) / np.count_nonzero(dominant)
    )
    hull_ratio = float(polygon.area / dominant_hull_area)
    if dominant_coverage < COVERAGE_MINIMUM or hull_ratio < AREA_HULL_MINIMUM:
        return None
    signed_area = (
        np.sum(
            points[:, 0] * np.roll(points[:, 1], -1)
            - points[:, 1] * np.roll(points[:, 0], -1)
        )
        / 2
    )
    if signed_area < 0:
        points = points[::-1]
    start = int(np.lexsort((points[:, 0], points[:, 1]))[0])
    points = np.roll(points, -start, axis=0)
    return (
        points,
        tolerance,
        {
            "candidate_external_contours": len(contours),
            "candidate_original_validity": bool(raw_polygon.is_valid),
            "geometry_repair": not bool(raw_polygon.is_valid),
            "polygon_area": float(polygon.area),
            "dominant_hull_area_ratio": hull_ratio,
            "dominant_foreground_coverage_within_one_pixel": dominant_coverage,
            "all_foreground_coverage_within_one_pixel": float(
                np.count_nonzero(tolerance & original) / np.count_nonzero(original)
            ),
        },
    )


def trace_contour(gray):
    """Return points and audit details without writing any files."""
    if gray is None or gray.ndim != 2:
        raise ValueError("Expected a readable grayscale contour image")
    original = (gray < 128).astype(np.uint8)
    if not original.any():
        raise ValueError("The image contains no black foreground")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(original, connectivity=8)
    dominant_id = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    dominant = (labels == dominant_id).astype(np.uint8)
    hull_area = float(cv2.contourArea(cv2.convexHull(cv2.findNonZero(dominant))))
    if hull_area <= 0:
        raise ValueError("Dominant contour pixels have no two-dimensional extent")
    raw_contours, _ = cv2.findContours(
        original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    raw_boundary = max(raw_contours, key=cv2.contourArea).reshape(-1, 2)
    raw_valid = len(raw_boundary) >= 3 and Polygon(raw_boundary).is_valid
    for kernel in KERNELS:
        mask = (
            original
            if kernel == 0
            else cv2.morphologyEx(
                original, cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8)
            )
        )
        result = candidate(mask, original, dominant, hull_area)
        if result is None:
            continue
        points, tolerance, details = result
        outside = (original > 0) & (tolerance == 0)
        outside_counts = np.bincount(labels[outside], minlength=count)
        fragments = [
            {
                "component_id": component,
                "component_pixels": int(stats[component, cv2.CC_STAT_AREA]),
                "pixels_outside_selected_exterior": int(outside_counts[component]),
            }
            for component in range(1, count)
            if outside_counts[component] > 0
        ]
        details.update(
            {
                "width": int(gray.shape[1]),
                "height": int(gray.shape[0]),
                "source_black_pixels": int(np.count_nonzero(original)),
                "source_black_components": count - 1,
                "dominant_component_black_pixels": int(
                    stats[dominant_id, cv2.CC_STAT_AREA]
                ),
                "raw_external_contours": len(raw_contours),
                "raw_selected_polygon_valid": bool(raw_valid),
                "closing_kernel": kernel,
                "added_pixels": int(np.count_nonzero((mask > 0) & (original == 0))),
                "deleted_pixels": int(np.count_nonzero((mask == 0) & (original > 0))),
                "points": len(points),
                "discarded_external_fragment_pixels": int(np.count_nonzero(outside)),
                "discarded_external_fragments": json.dumps(
                    fragments, separators=(",", ":")
                ),
            }
        )
        return (points, details)
    raise ValueError(
        "No valid exterior passes the documented coverage and enclosed-area checks"
    )
