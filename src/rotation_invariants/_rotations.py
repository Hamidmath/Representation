"""Rotate binary contour rasters without clipping."""

import cv2
import numpy as np


def rotate_contour_raster(gray, angle):
    """Use one fixed rotation/rethresholding rule for all input images."""
    require(
        gray is not None and gray.ndim == 2 and (gray.dtype == np.uint8),
        "Expected a uint8 grayscale contour PNG",
    )
    h, w = gray.shape
    center = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    corners = np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
    )
    transformed = corners @ matrix[:, :2].T + matrix[:, 2]
    mins, maxs = (np.floor(transformed.min(0)), np.ceil(transformed.max(0)))
    shape = (maxs - mins + 8).astype(int)
    matrix[:, 2] -= mins - 4
    warped = cv2.warpAffine(
        gray,
        matrix,
        tuple(shape),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    foreground = (warped < 248).astype(np.uint8)
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5))
    )
    rotated = np.where(foreground, 0, 255).astype(np.uint8)
    require(
        np.all(rotated[0] == 255)
        and np.all(rotated[-1] == 255)
        and np.all(rotated[:, 0] == 255)
        and np.all(rotated[:, -1] == 255),
        "Rotation should produce a white border without clipping",
    )
    return rotated


def require(condition, message):
    if not condition:
        raise ValueError(message)
