"""
timeseries.py
-------------
Per-pixel NDVI curve preparation (pure NumPy / pandas).
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def fill_clouds(curves, sigma=1.0):
    """curves: (n_pixels, T), NaN where cloudy / no data.

    The production "strong fill": linear interpolation across interior gaps,
    constant extrapolation at both ends, then Gaussian smoothing (sigma=1).
    Vectorised over all pixels; rows with no valid value stay NaN."""
    curves = np.asarray(curves, dtype=np.float32)
    if curves.ndim == 1:
        curves = curves[None, :]
    empty = np.isnan(curves).all(axis=1)
    filled = (pd.DataFrame(curves.T)
              .interpolate(method="linear", axis=0, limit_direction="both")
              .to_numpy(dtype=np.float32, copy=True).T)
    if sigma and sigma > 0:
        filled = gaussian_filter1d(np.nan_to_num(filled), sigma=sigma, axis=1, mode="nearest")
    filled[empty] = np.nan
    return filled


def znormalize(curves):
    """Per-curve z-score: keeps the SHAPE of the seasonal curve, removes its
    absolute level and amplitude."""
    curves = np.asarray(curves, dtype=np.float32)
    mean = np.nanmean(curves, axis=1, keepdims=True)
    std = np.nanstd(curves, axis=1, keepdims=True)
    std[std == 0] = 1.0
    return ((curves - mean) / std).astype(np.float32)


def resample_rows(curves, target_len):
    """Linearly resample every row to `target_len` time steps."""
    curves = np.asarray(curves, dtype=np.float32)
    if curves.shape[1] == target_len:
        return curves
    x_in = np.linspace(0, 1, curves.shape[1])
    x_out = np.linspace(0, 1, target_len)
    return np.vstack([np.interp(x_out, x_in, r) for r in curves]).astype(np.float32)


def not_barren_median(curves, threshold):
    """Sentinel-2 production rule: keep pixels whose median NDVI > threshold."""
    return np.nanmedian(curves, axis=1) > threshold


def not_barren_count(curves, min_ndvi, min_count):
    """Landsat production rule: keep pixels with NDVI > min_ndvi in at
    least `min_count` composites."""
    return (np.nan_to_num(curves, nan=-1) > min_ndvi).sum(axis=1) >= min_count
