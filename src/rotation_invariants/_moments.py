"""Native-image Zernike magnitudes."""

import math
import numpy as np


def prepare_native_zernike(mask):
    """Return the original native binary mask and centroid/disk metadata.

    No pixels are cropped, resized, filled, or otherwise changed. Input must
    have one nonzero foreground level, as in a conventional binary mask.
    Existing uint8 masks are returned without copying. Foreground values 1
    and 255 are equivalent because Mahotas normalizes image mass.
    """
    import cv2

    image = np.asarray(mask)
    if image.ndim != 2 or image.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_)):
        raise ValueError("Expected a two-dimensional uint8 or bool binary mask")
    if image.dtype == np.bool_:
        image = image.astype(np.uint8)
    values = np.unique(image)
    if len(values[values > 0]) > 1:
        raise ValueError("Expected one positive foreground level in binary mask")
    moments = cv2.moments(image, binaryImage=True)
    count = float(moments["m00"])
    if count <= 0:
        raise ValueError("The silhouette must contain foreground pixels")
    center_y = float(moments["m01"] / count)
    center_x = float(moments["m10"] / count)
    rows, columns = np.nonzero(image)
    maximum_distance = float(np.hypot(rows - center_y, columns - center_x).max())
    radius = maximum_distance + math.sqrt(0.5)
    metadata = {
        "source_shape": [int(v) for v in image.shape],
        "prepared_shape": [int(v) for v in image.shape],
        "pipeline": "native binary image; no crop, resize, or resampling",
        "cm": [center_y, center_x],
        "radius": radius,
        "positive_pixels": int(count),
        "maximum_normalized_pixel_radius": maximum_distance / radius,
        "foreground_pixels_outside_disk": 0,
    }
    return (image, metadata)


def native_zernike_descriptor(mask, degree=8):
    """Map a ready native binary mask to moment magnitudes, including prep."""
    return zernike_descriptor(prepare_native_zernike(mask), degree=degree)


def zernike_descriptor(image, metadata=None, degree=8):
    """Return all Mahotas absolute moments through degree, normally 25.

    Accept either zernike_descriptor(image, metadata) or
    zernike_descriptor(prepare_native_zernike(mask)).  Mahotas is imported
    lazily so this module can be inspected/compiled without that dependency.
    """
    import mahotas

    if metadata is None:
        image, metadata = image
    if (
        isinstance(degree, bool)
        or not isinstance(degree, (int, np.integer))
        or degree < 0
    ):
        raise ValueError("degree must be a nonnegative integer")
    output = np.asarray(
        mahotas.features.zernike_moments(
            image, metadata["radius"], degree=int(degree), cm=metadata["cm"]
        ),
        dtype=np.float64,
    ).copy()
    expected = sum((n // 2 + 1 for n in range(int(degree) + 1)))
    if (
        output.shape != (expected,)
        or not np.isfinite(output).all()
        or np.any(output < 0)
    ):
        raise ValueError("Invalid Zernike magnitude vector")
    return output
