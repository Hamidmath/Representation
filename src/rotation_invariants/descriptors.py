"""The representations and comparison descriptors used in the paper."""

import io
import math
from functools import lru_cache
import cv2
import numpy as np
import torch
from . import _fourier
from ._geometry import (
    standardize_outline,
    boundary_samples,
    boundary_directions,
    compress_boundary,
    max_filter_templates,
)
from ._native import radial_batch, star_sketch
from ._masks import prepare_mask
from ._resampling import sampled_polygon
from ._moments import native_zernike_descriptor
from .images import decode_scan, trace_otsu_bytes
from ._contours import trace_contour
from ._squid_trace import trace_squid

METHODS = (
    "combined",
    "boundary_sketch",
    "radial_sketch",
    "max_filter",
    "full_bispectrum",
    "zernike",
    "zahn_fourier",
    "zahn_fourier_sampled",
)


class Kernels:
    def __init__(self, m, seed=2028):
        self.m = m
        angles = np.arange(m) * (math.tau / m)
        self.rays = torch.from_numpy(np.column_stack((np.cos(angles), np.sin(angles))))
        self.templates = torch.from_numpy(max_filter_templates(m, seed))
        indices = torch.arange(m)
        self.shifts = (indices[: m // 2 + 1, None] + indices[None, :]) % m
        self.folded = torch.minimum(indices, m - indices)
        self.sums = (indices[:, None] + indices[None, :]) % m

    def boundary(self, directions):
        differences = directions[:, self.shifts] - directions[:, None, :]
        differences.mul_(0.5).sin_().abs_().mul_(-2).exp_()
        return math.tau * differences.mean(dim=-1)[:, self.folded]

    def max_filter(self, radial):
        centered = radial - radial.mean(dim=1, keepdim=True)
        spectra = torch.fft.rfft(centered)
        correlations = torch.fft.irfft(
            spectra[:, None] * self.templates[None], n=self.m
        )
        return correlations.amax(dim=-1)

    def bispectrum(self, radial):
        spectrum = torch.fft.fft(radial)
        return (
            spectrum[:, :, None] * spectrum[:, None, :] * spectrum[:, self.sums].conj()
        )


@lru_cache(maxsize=32)
def kernels(m):
    return Kernels(m)


def normalized(points):
    stream = io.BytesIO()
    stream.name = "outline.pts"
    np.savetxt(stream, points, fmt="%.17g")
    stream.seek(0)
    return standardize_outline(stream)[0]


def fourier(points, harmonics):
    try:
        return _fourier.zahn_amplitudes(points, harmonics)
    except ValueError as error:
        if not str(error).startswith(
            (
                "Boundary has a zero or nonfinite edge length",
                "Expected a simple clockwise exterior",
            )
        ):
            raise
        return _fourier.stable_amplitudes(points, harmonics)


@torch.inference_mode()
def describe_outline(
    points,
    method="combined",
    entries=128,
    *,
    standardized=False,
    radial_samples=None,
    boundary_samples_count=None,
):
    """Encode an ordered planar boundary at the requested resolution."""
    if entries < 2:
        raise ValueError("At least two entries are required")
    if method == "zahn_fourier":
        return fourier(points, entries)
    if method == "zahn_fourier_sampled":
        return fourier(sampled_polygon(points, entries), entries)

    if method == "combined":
        if radial_samples is None and boundary_samples_count is None:
            radial_samples, boundary_samples_count = (
                (512, 512) if entries == 768 else (entries // 2, entries)
            )
        elif radial_samples is None or boundary_samples_count is None:
            raise ValueError("Specify both sample counts for a custom combined sketch")
        if radial_samples + boundary_samples_count // 2 != entries:
            raise ValueError(
                "Combined width must equal radial samples plus half the boundary samples"
            )
    elif method == "boundary_sketch":
        boundary_samples_count = boundary_samples_count or 2 * entries
        if boundary_samples_count // 2 != entries:
            raise ValueError("Boundary width must equal half the boundary samples")
    else:
        radial_samples = radial_samples or (
            entries // 2 if method == "max_filter" else entries
        )

    outline = np.asarray(points) if standardized else normalized(points)
    if method in ("boundary_sketch", "combined"):
        m = boundary_samples_count
        if m < 2:
            raise ValueError("At least two boundary samples are required")
        angles = torch.from_numpy(boundary_directions(boundary_samples([outline], m)))
        boundary = kernels(m).boundary(angles).numpy().ravel()
        if method == "boundary_sketch":
            return compress_boundary(boundary)
        boundary = compress_boundary(boundary.astype(np.float32).astype(np.float64))

    m = radial_samples
    if m < 2:
        raise ValueError("At least two radial samples are required")
    kernel = kernels(m)
    block = max(1, min(m, 2_000_000 // len(outline)))
    radial = torch.cat(
        [
            radial_batch([outline], kernel.rays[start : start + block])
            for start in range(0, m, block)
        ],
        dim=1,
    )
    if not torch.isfinite(radial).all():
        raise ValueError("A radial ray missed its outline")
    if method == "radial_sketch":
        return star_sketch(radial).numpy().ravel()
    if method == "combined":
        radial_part = (
            star_sketch(radial).numpy().ravel().astype(np.float32).astype(np.float64)
        )
        return np.concatenate((radial_part, boundary))
    if method == "max_filter":
        return kernel.max_filter(radial).numpy().ravel()
    if method == "full_bispectrum":
        return kernel.bispectrum(radial).numpy().ravel()
    raise ValueError(f"Unknown outline descriptor: {method}")


def describe_image(data, dataset, method, entries=128, **kwargs):
    """Decode image bytes and return one descriptor."""
    if dataset == "leaf":
        if method == "zernike":
            mask = prepare_mask(decode_scan(data), "swedish_leaf")
        else:
            points, _ = trace_otsu_bytes(data, {"source_path": "leaf.tif"})
    else:
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Could not decode contour image")
        if method == "zernike":
            mask = (gray < 128).astype(np.uint8)
        else:
            points, _ = trace_squid(gray) if dataset == "squid" else trace_contour(gray)
    if method == "zernike":
        return native_zernike_descriptor(mask, degree=21)
    return describe_outline(points, method, entries, **kwargs)
