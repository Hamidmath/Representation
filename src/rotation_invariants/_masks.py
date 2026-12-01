"""Image masks and Hu moments used in the comparisons."""

import cv2
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_mask(image, dataset):
    if dataset == "eth80":
        require(image.ndim == 2, "ETH-80 map must decode as grayscale")
        mask = (image >= 128).astype(np.uint8)
    else:
        require(image.ndim == 3 and image.shape[2] == 3, "Leaf scan must decode as BGR")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        foreground = (otsu | (saturation >= 40) & (gray < 245)).astype(np.uint8)
        dilated = cv2.dilate(foreground, np.ones((3, 3), dtype=np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            dilated, connectivity=8
        )
        require(count > 1, "Leaf scan has no foreground component")
        dominant = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == dominant).astype(np.uint8)
    require(
        mask.ndim == 2 and mask.dtype == np.uint8 and mask.flags.c_contiguous,
        "Expected a contiguous uint8 binary image",
    )
    require(0 < int(np.count_nonzero(mask)) < mask.size, "Empty or all-foreground mask")
    return mask


def hu_raw(mask):
    return cv2.HuMoments(cv2.moments(mask, binaryImage=True)).reshape(7).copy()
