"""Spatial statistics for live, partially visited activity maps."""

import numpy as np


def _pearson_at_lag(field, dy, dx):
    """Recheck a near-flat overlap directly when FFT precision is insufficient."""
    height, width = np.array(field.shape) - np.abs((dy, dx))
    first_y = max(dy, 0)
    first_x = max(dx, 0)
    second_y = max(-dy, 0)
    second_x = max(-dx, 0)
    first = field[first_y : first_y + height, first_x : first_x + width]
    second = field[second_y : second_y + height, second_x : second_x + width]
    shared = np.isfinite(first) & np.isfinite(second)
    pairs = np.stack((first[shared], second[shared]))

    # Shift and scale each side independently to resolve very small variation.
    pairs -= pairs.min(axis=1, keepdims=True)
    scales = pairs.max(axis=1, keepdims=True)
    if np.any(scales == 0):
        return np.nan
    return np.corrcoef(pairs / scales)[0, 1]


def spatial_autocorrelation(field):
    """Pearson correlation of a 2D field with itself at each nonwrapping lag.

    Output axes are (y lag, x lag), with zero lag at the center. Each lag uses
    only bins visited in both copies. It needs at least three pairs and variation
    on both sides; otherwise it remains NaN. FFT correlations give the paired
    count, sum, sum of squares and cross product needed for Pearson correlation.
    """
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 2 or min(field.shape) == 0:
        raise ValueError("field must be a nonempty 2D array")
    correlation_shape = tuple(2 * size - 1 for size in field.shape)
    result = np.full(correlation_shape, np.nan)
    visited = np.isfinite(field)
    observed = field[visited]
    if observed.size < 3 or observed.min() == observed.max():
        return result

    values = np.zeros_like(field)
    observed = observed / np.max(np.abs(observed))
    values[visited] = observed - observed.mean()

    # Pad to avoid wrapping at the edges. Transform the three inputs together;
    # the mask ensures unvisited bins never contribute to any paired sum.
    mask_spectrum, activity_spectrum, squared_spectrum = np.fft.rfft2(
        [visited, values, values**2], s=correlation_shape, axes=(-2, -1)
    )
    products = [
        mask_spectrum * mask_spectrum.conj(),
        activity_spectrum * mask_spectrum.conj(),
        squared_spectrum * mask_spectrum.conj(),
        activity_spectrum * activity_spectrum.conj(),
    ]
    moments = np.fft.irfft2(products, s=correlation_shape, axes=(-2, -1))
    pair_count, total, sum_squared, cross_product = np.fft.fftshift(
        moments, axes=(-2, -1)
    )
    pair_count = np.rint(pair_count)
    divisor = np.maximum(pair_count, 1)

    # The other side's mean and variance are those of the opposite lag.
    reverse_total = total[::-1, ::-1]
    variance = sum_squared - total**2 / divisor
    reverse_variance = variance[::-1, ::-1]
    covariance = cross_product - total * reverse_total / divisor

    # Roundoff in the moment subtraction can hide variation in nearly flat tails.
    tolerance = 32 * np.finfo(float).eps * np.sum(values**2)
    enough_pairs = pair_count >= 3
    valid = enough_pairs & (variance > tolerance) & (reverse_variance > tolerance)
    denominator = np.sqrt(variance[valid] * reverse_variance[valid])
    result[valid] = covariance[valid] / denominator

    center_y, center_x = np.array(field.shape) - 1
    for y, x in np.argwhere(enough_pairs & ~valid):
        result[y, x] = _pearson_at_lag(field, y - center_y, x - center_x)
    return np.clip(result, -1, 1)
