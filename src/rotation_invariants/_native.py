"""CPU kernels used for the classification experiments."""

import math
import numpy as np
import torch


def radial_batch(shapes, rays):
    """Find the nearest nonnegative ray/edge intersection on each outline."""
    packed = np.zeros((len(shapes), max(map(len, shapes)), 4), dtype=np.float64)
    for index, points in enumerate(shapes):
        packed[index, : len(points), :2] = points
        packed[index, : len(points), 2:] = np.roll(points, -1, axis=0) - points
    x, y, ex, ey = torch.from_numpy(packed).to(rays.device).unbind(-1)
    dx, dy = rays.T
    dx, dy = (dx[None, :, None], dy[None, :, None])
    denominator = dx * ey[:, None, :] - dy * ex[:, None, :]
    valid = denominator.abs() > 1e-14
    denominator.masked_fill_(~valid, 1)
    radius = (x * ey - y * ex)[:, None, :] / denominator
    along = (x[:, None, :] * dy - y[:, None, :] * dx) / denominator
    valid &= (radius >= 0) & (along >= -1e-10) & (along <= 1 + 1e-10)
    return radius.masked_fill_(~valid, torch.inf).amin(dim=-1)


def star_sketch(radial):
    samples = radial.size(1)
    negative = torch.fft.rfft(torch.exp(-radial))
    positive = torch.fft.rfft(torch.exp(radial))
    return math.tau / samples * torch.fft.irfft(negative.conj() * positive, n=samples)
