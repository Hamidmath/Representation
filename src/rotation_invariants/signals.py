"""Exponential lag sketches computed by circular correlation."""

import numpy as np


def sketch(signal, temperature=1.0):
    """Return the all-moment sketch along the last axis of a real array."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite signals of length at least two")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    values = temperature * (values - values.mean(axis=-1, keepdims=True))
    with np.errstate(over="raise", invalid="raise"):
        left = np.fft.rfft(np.exp(-values), axis=-1)
        right = np.fft.rfft(np.exp(values), axis=-1)
        result = (2 * np.pi / values.shape[-1]) * np.fft.irfft(
            left.conj() * right, n=values.shape[-1], axis=-1
        )
    return result


def multi_temperature_sketch(signal, temperature=1.0):
    """Stack temperatures lambda, 2*lambda, ..., m*lambda before the lag axis."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 0:
        raise ValueError("Expected a signal array")
    return np.stack(
        [sketch(values, temperature * r) for r in range(1, values.shape[-1] + 1)],
        axis=-2,
    )
