"""Spatial statistics for live, partially visited activity maps."""

import numpy as np


def _pearson_at_lag(field, dy, dx):
    """Recheck a near-flat overlap directly when FFT precision is insufficient."""
    height, width = np.array(field.shape) - np.abs((dy, dx))
    y, x = max(dy, 0), max(dx, 0)
    first = field[y : y + height, x : x + width]
    y, x = max(-dy, 0), max(-dx, 0)
    second = field[y : y + height, x : x + width]
    shared = np.isfinite(first) & np.isfinite(second)
    pairs = np.stack((first[shared], second[shared]))
    pairs -= pairs.min(axis=1, keepdims=True)
    scales = pairs.max(axis=1, keepdims=True)
    if np.any(scales == 0):
        return np.nan
    return np.corrcoef(pairs / scales)[0, 1]


def spatial_autocorrelation(field):
    """Pearson correlation of a 2D field with itself at each nonwrapping lag.

    Output axes are (y lag, x lag), with zero lag at the center. Lags need
    three paired finite bins and variation on both sides. Others remain NaN.
    """
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 2 or min(field.shape) == 0:
        raise ValueError("field must be a nonempty 2D array")
    shape = tuple(2 * size - 1 for size in field.shape)
    result = np.full(shape, np.nan)
    visited = np.isfinite(field)
    observed = field[visited]
    if observed.size < 3 or observed.min() == observed.max():
        return result

    values = np.zeros_like(field)
    observed = observed / np.max(np.abs(observed))
    values[visited] = observed - observed.mean()
    # Padding gives linear correlations. Each product below sums one moment
    # over paired visits at all lags in a single inverse transform.
    mask, activity, squared = np.fft.rfft2(
        [visited, values, values**2], s=shape, axes=(-2, -1)
    )
    products = [
        mask * mask.conj(),
        activity * mask.conj(),
        squared * mask.conj(),
        activity * activity.conj(),
    ]
    moments = np.fft.irfft2(products, s=shape, axes=(-2, -1))
    count, total, energy, cross = np.fft.fftshift(moments, axes=(-2, -1))
    count = np.rint(count)
    divisor = np.maximum(count, 1)
    # The other side's mean and variance are those of the opposite lag.
    variance = energy - total**2 / divisor
    reverse = variance[::-1, ::-1]
    covariance = cross - total * total[::-1, ::-1] / divisor

    # Roundoff in the moment subtraction can hide variation in nearly flat tails.
    tolerance = 32 * np.finfo(float).eps * np.sum(values**2)
    valid = (count >= 3) & (variance > tolerance) & (reverse > tolerance)
    result[valid] = covariance[valid] / np.sqrt(variance[valid] * reverse[valid])
    center_y, center_x = np.array(field.shape) - 1
    for y, x in np.argwhere((count >= 3) & ~valid):
        result[y, x] = _pearson_at_lag(field, y - center_y, x - center_x)
    return np.clip(result, -1, 1)
