"""Scalar sketch and Gaussian max-filter bank for native cyclic signals."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.fft import irfft, rfft


TEMPLATE_SEED = 2028


def _signals(values, workers):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or values.shape[1] < 2:
        raise ValueError(
            "Expected a nonempty matrix of signals with at least two samples each"
        )
    if not np.isfinite(values).all():
        raise ValueError("Signal samples must be finite")
    if workers < 1:
        raise ValueError("workers must be positive")
    return values


def radial_features(signals, workers=1):
    """Return the m-lag exponential sketch for cyclic signals."""
    signals = _signals(signals, workers)
    m = signals.shape[1]
    negative = rfft(np.exp(-signals), workers=workers)
    positive = rfft(np.exp(signals), workers=workers)
    positive *= negative.conj()
    features = irfft(positive, n=m, workers=workers)
    features *= math.tau / m
    if not np.isfinite(features).all():
        raise ValueError("The exponential sketch overflowed for these signal values")
    return features


def _template_spectra(m, template_count):
    rng = np.random.default_rng(np.random.SeedSequence([TEMPLATE_SEED, m]))
    templates = rng.standard_normal((template_count, m))
    templates -= templates.mean(axis=1, keepdims=True)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    return rfft(templates).conj()


def _filter_rows(spectra, templates, m, output):
    products = np.empty_like(templates)
    for spectrum, features in zip(spectra, output, strict=True):
        np.multiply(templates, spectrum, out=products)
        features[:] = irfft(products, n=m, axis=-1, workers=1).max(axis=-1)


def max_filter_features(signals, workers=1, *, template_count=None):
    """Return maximum circular correlations for the fixed Gaussian template bank."""
    signals = _signals(signals, workers)
    count, m = signals.shape
    if template_count is None:
        template_count = 2 * m
    if not isinstance(template_count, int) or not 1 <= template_count <= 2 * m:
        raise ValueError("Template count must be an integer from 1 to 2m")
    templates = _template_spectra(m, template_count)
    centered = signals - signals.mean(axis=1, keepdims=True)
    spectra = rfft(centered, workers=workers)
    features = np.empty((count, template_count), dtype=np.float64)

    # Bound memory by one signal's correlations per worker, rather than by
    # the full set of curves, templates, and shifts.
    if workers == 1:
        _filter_rows(spectra, templates, m, features)
    else:
        chunk_size = (count + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
            jobs = [
                pool.submit(
                    _filter_rows,
                    spectra[start : start + chunk_size],
                    templates,
                    m,
                    features[start : start + chunk_size],
                )
                for start in range(0, count, chunk_size)
            ]
            for job in jobs:
                job.result()
    if not np.isfinite(features).all():
        raise ValueError("The max-filter bank produced nonfinite correlations")
    return features
