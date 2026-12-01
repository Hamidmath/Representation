"""Decode, rotate, and extract ordered boundaries from color images."""

from collections import Counter
from pathlib import Path
import json
import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

GEOMETRY_BUFFER_PIXELS = 0.5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry] if geometry.area > 0 else []
    if hasattr(geometry, "geoms"):
        return [polygon for part in geometry.geoms for polygon in polygon_parts(part)]
    return []


def geometry_part_types(geometry):
    if hasattr(geometry, "geoms"):
        return [kind for part in geometry.geoms for kind in geometry_part_types(part)]
    return [geometry.geom_type]


def border_sides(mask):
    return [
        side
        for side, pixels in (
            ("top", mask[0]),
            ("bottom", mask[-1]),
            ("left", mask[:, 0]),
            ("right", mask[:, -1]),
        )
        if pixels.any()
    ]


def trace_otsu_bytes(data, view):
    path = Path(view["source_path"])
    image = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    require(
        image is not None
        and image.ndim == 3
        and (image.shape[2] == 3)
        and (image.dtype == np.uint8),
        f"Invalid original scan: {path}",
    )
    gray_sum = image.sum(axis=2, dtype=np.uint16)
    threshold, mask16 = cv2.threshold(
        gray_sum, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    mask = mask16.astype(np.uint8)
    foreground_pixels = int(mask.sum())
    require(foreground_pixels > 0, f"Otsu produced no foreground: {path}")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    require(count > 1, f"No foreground component: {path}")
    dominant_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    dominant = (labels == dominant_id).astype(np.uint8)
    dominant_pixels = int(stats[dominant_id, cv2.CC_STAT_AREA])
    borders = border_sides(dominant)
    contours, _ = cv2.findContours(dominant, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    require(bool(contours), f"No external contour: {path}")
    raw_points = max(contours, key=cv2.contourArea).reshape(-1, 2)
    require(len(raw_points) >= 3, f"Fewer than three exterior vertices: {path}")
    raw_polygon = Polygon(raw_points)
    repaired = not raw_polygon.is_valid
    geometry = shapely.make_valid(raw_polygon) if repaired else raw_polygon
    before_buffer_types = Counter(geometry_part_types(geometry))
    buffered = geometry.buffer(
        GEOMETRY_BUFFER_PIXELS, join_style="mitre", mitre_limit=2
    )
    polygons = polygon_parts(buffered)
    require(bool(polygons), f"No valid positive-area exterior polygon: {path}")
    polygon = max(polygons, key=lambda part: part.area)
    points = np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1]
    points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
    signed_area = float(
        np.sum(
            points[:, 0] * np.roll(points[:, 1], -1)
            - points[:, 1] * np.roll(points[:, 0], -1)
        )
        / 2
    )
    if signed_area < 0:
        points = points[::-1]
    points = np.roll(points, -int(np.lexsort((points[:, 0], points[:, 1]))[0]), axis=0)
    exterior = Polygon(points)
    require(
        len(points) >= 3
        and np.isfinite(points).all()
        and exterior.is_valid
        and (exterior.area > 0),
        f"Invalid saved exterior: {path}",
    )
    component_fraction = dominant_pixels / foreground_pixels
    foreground_fraction = foreground_pixels / mask.size
    flags = []
    if component_fraction < 0.9:
        flags.append("largest component contains below 90% of Otsu foreground")
    if foreground_fraction > 0.8:
        flags.append("Otsu foreground occupies over 80% of scan")
    if borders:
        flags.append("foreground touches scan border")
    metadata = dict(
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        otsu_threshold_channel_sum=float(threshold),
        otsu_threshold_mean=float(threshold / 3),
        foreground_pixels=foreground_pixels,
        foreground_fraction=foreground_fraction,
        foreground_components=count - 1,
        largest_component_pixels=dominant_pixels,
        largest_component_fraction=component_fraction,
        largest_component_borders=";".join(borders),
        raw_exterior_points=len(raw_points),
        geometry_repair=bool(repaired),
        geometry_types_before_buffer=json.dumps(
            dict(before_buffer_types), sort_keys=True
        ),
        uniform_geometry_buffer_pixels=GEOMETRY_BUFFER_PIXELS,
        buffered_polygon_count=len(polygons),
        selected_polygon_fraction=float(
            polygon.area / sum((part.area for part in polygons))
        ),
        exterior_points=len(points),
        exterior_area=float(exterior.area),
        qc_flags=";".join(flags),
    )
    return (points, metadata)


def decode_scan(data):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    require(
        image is not None
        and image.ndim == 3
        and (image.shape[2] == 3)
        and (image.dtype == np.uint8),
        "Expected an 8-bit leaf scan",
    )
    return image


def rotate_decoded_scan(image, angle):
    """Rotate a scan on a padded white canvas and encode a lossless TIFF."""
    h, w = image.shape[:2]
    center = ((w - 1) / 2, (h - 1) / 2)
    rotation = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    corners = np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
    )
    transformed = corners @ rotation[:, :2].T + rotation[:, 2]
    minimum = np.floor(transformed.min(axis=0))
    maximum = np.ceil(transformed.max(axis=0))
    size = tuple((maximum - minimum + 8).astype(int))
    rotation[:, 2] += 4 - minimum
    rotated = cv2.warpAffine(
        image,
        rotation,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    valid, encoded = cv2.imencode(".tif", rotated, [cv2.IMWRITE_TIFF_COMPRESSION, 5])
    require(valid, "Could not encode the lossless rotated TIFF")
    return encoded.tobytes()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input image")
    parser.add_argument(
        "output", type=Path, help="Output text file with x and y coordinates"
    )
    parser.add_argument(
        "--metadata", type=Path, help="Optional extraction metadata JSON"
    )
    args = parser.parse_args()
    points, metadata = trace_otsu_bytes(
        args.input.read_bytes(), {"source_path": str(args.input)}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, points, fmt="%.17g")
    if args.metadata is not None:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
