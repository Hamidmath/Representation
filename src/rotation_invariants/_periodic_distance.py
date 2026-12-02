"""Tiled full-bispectrum distances, without explicitly storing the descriptors.

For the unnormalized DFT, B_x[k,l] = X[k] X[l] conj(X[k+l]) (mod m).
The real Frobenius inner product with B_y is m**2 sum(c**3),
where c = irfft(X conj(Y)). The separate DC terms prevent cancellation.
"""

import numpy as np
from scipy.fft import irfft, rfft
from scipy.spatial.distance import cdist


def zero_weights(samples):
    weights = np.full(samples // 2, np.sqrt(6.0))
    if samples % 2 == 0:
        weights[-1] = np.sqrt(3.0)
    return weights


def blocks_numpy(signals, workers):
    """Keep DC-axis contributions separately to avoid cancellation."""
    samples = signals.shape[1]
    spectrum = rfft(signals, axis=1, workers=workers)
    dc = spectrum[:, :1].real.copy()
    axis = dc * np.square(np.abs(spectrum[:, 1:])) * zero_weights(samples)
    zero_terms = np.concatenate([dc**3, axis], axis=1)
    spectrum[:, 0] = 0
    autocorrelation = irfft(np.square(np.abs(spectrum)), n=samples, workers=workers)
    norms = samples**2 * np.einsum(
        "ik,ik,ik->i", autocorrelation, autocorrelation, autocorrelation
    )
    return spectrum, norms, zero_terms


class DistanceCalculator:
    def __init__(
        self,
        signals,
        device="cpu",
        workers=1,
        precision="float64",
        *,
        storage="float32",
    ):
        signals = np.asarray(signals, dtype=np.float64)
        self.storage = storage
        self.samples = signals.shape[1]
        self.workers = workers
        self.device = device
        self.precision = precision
        # Double precision data also support reliable recomputation of
        # very small distances whose subtraction is ill-conditioned in FP32.
        self.spectrum, self.norms, self.zero = blocks_numpy(signals, workers)
        self.conjugate = self.spectrum.conj()
        self.recomputed = 0
        self.signals = signals
        self.full_recomputed = 0
        self.index_sums = (
            np.arange(self.samples)[:, None] + np.arange(self.samples)
        ) % self.samples
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("The requested CUDA device is unavailable.")
            self.torch = torch
            torch.set_float32_matmul_precision("highest")
            real = torch.float32 if precision == "float32" else torch.float64
            complex_ = torch.complex64 if precision == "float32" else torch.complex128
            self.gpu_spectrum = torch.as_tensor(
                self.spectrum, device=device, dtype=complex_
            )
            self.gpu_conjugate = torch.as_tensor(
                self.conjugate, device=device, dtype=complex_
            )
            self.gpu_norms = torch.as_tensor(self.norms, device=device, dtype=real)
            self.gpu_zero = torch.as_tensor(self.zero, device=device, dtype=real)
        elif precision != "float64":
            raise ValueError("CPU calculations use float64.")

    def _cpu(self, rows, columns):
        correlation = irfft(
            self.spectrum[rows, None, :] * self.conjugate[None, columns, :],
            n=self.samples,
            workers=self.workers,
        )
        cross = self.samples**2 * np.einsum(
            "...k,...k,...k->...", correlation, correlation, correlation
        )
        norm_sum = self.norms[rows, None] + self.norms[None, columns]
        squared = np.maximum(norm_sum - 2 * cross, 0)
        squared += cdist(self.zero[rows], self.zero[columns], "sqeuclidean")
        near = np.argwhere(squared <= norm_sum * 1e-12)
        self._resolve_extremely_close(squared, near, rows.start, columns.start)
        return squared

    def _explicit(self, row):
        spectrum = np.fft.fft(self.signals[row])
        return spectrum[:, None] * spectrum[None, :] * spectrum[self.index_sums].conj()

    def _resolve_extremely_close(self, values, pairs, row_start, column_start):
        for i, j in pairs:
            row, column = row_start + int(i), column_start + int(j)
            if row == column:
                values[i, j] = 0.0
            else:
                delta = self._explicit(row) - self._explicit(column)
                values[i, j] = np.vdot(delta, delta).real
                self.full_recomputed += 1

    def _pairs_double(self, rows, columns):
        """Recompute cancellation-prone pairs directly in float64."""
        output = np.empty(len(rows), dtype=np.float64)
        for start in range(0, len(rows), 4096):
            stop = min(start + 4096, len(rows))
            ri, ci = rows[start:stop], columns[start:stop]
            correlation = irfft(
                self.spectrum[ri] * self.conjugate[ci],
                n=self.samples,
                workers=self.workers,
            )
            cross = self.samples**2 * np.einsum(
                "ik,ik,ik->i", correlation, correlation, correlation
            )
            squared = np.maximum(self.norms[ri] + self.norms[ci] - 2 * cross, 0)
            difference = self.zero[ri] - self.zero[ci]
            squared += np.einsum("ik,ik->i", difference, difference)
            # A cyclically shifted duplicate can have (almost) zero
            # bispectrum distance. For these rare pairs avoid subtraction
            # even in float64 by constructing the two full bispectra.
            for index in np.flatnonzero(
                squared <= (self.norms[ri] + self.norms[ci]) * 1e-12
            ):
                row, column = int(ri[index]), int(ci[index])
                if row == column:
                    squared[index] = 0.0
                else:
                    delta = self._explicit(row) - self._explicit(column)
                    squared[index] = np.vdot(delta, delta).real
                    self.full_recomputed += 1
            output[start:stop] = squared
        self.recomputed += len(rows)
        return output

    def _gpu(self, rows, columns):
        torch = self.torch
        with torch.inference_mode():
            cross = (
                self.gpu_spectrum[rows, None, :] * self.gpu_conjugate[None, columns, :]
            )
            correlation = torch.fft.irfft(cross, n=self.samples, dim=-1)
            del cross
            cross_gram = correlation.pow_(3).sum(dim=-1).mul_(self.samples**2)
            del correlation
            norm_sum = self.gpu_norms[rows, None] + self.gpu_norms[None, columns]
            squared = norm_sum - 2 * cross_gram
            threshold = 2e-4 if self.precision == "float32" else 1e-12
            near = squared <= norm_sum * threshold
            # Use direct pairwise Euclidean differences for the DC terms,
            # avoiding a second potentially ill-conditioned Gram subtraction.
            zero_distance = torch.cdist(
                self.gpu_zero[rows],
                self.gpu_zero[columns],
                p=2,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).square_()
            result = (squared.clamp_min_(0) + zero_distance).cpu().numpy()
            pairs = near.nonzero().cpu().numpy()
        if len(pairs):
            result[pairs[:, 0], pairs[:, 1]] = self._pairs_double(
                pairs[:, 0] + rows.start, pairs[:, 1] + columns.start
            )
        return result

    def distance(self, rows, columns):
        result = (
            self._gpu(rows, columns)
            if self.device == "cuda"
            else self._cpu(rows, columns)
        )
        if not np.isfinite(result).all() or np.min(result) < 0:
            raise ValueError("Expected finite nonnegative distances.")
        converted = result.astype(self.storage, copy=False)
        if not np.isfinite(converted).all():
            raise ValueError(
                "Squared bispectrum distances must fit in the requested storage precision."
            )
        return converted
