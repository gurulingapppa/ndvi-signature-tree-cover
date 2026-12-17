"""
classify.py
-----------
Step 2 of the method: per-pixel tree / non-tree by NDVI signature matching.

  raw NDVI curve -> strong cloud fill -> green-duration pre-filter
  -> z-normalise -> nearest signature centroid (Euclidean)
  -> tree if the nearest centroid belongs to a tree class
     (production: plantation or forest signatures)
"""
import numpy as np
from scipy.spatial.distance import cdist

from .timeseries import fill_clouds, not_barren_count, not_barren_median, resample_rows, znormalize


def nearest_centroid(curves_norm, centroids, chunk_size=500_000):
    """Index of, and distance to, the nearest centroid for every curve.
    Processed in chunks so millions of pixels never build one huge
    distance matrix (the production out-of-memory fix)."""
    curves_norm = np.asarray(curves_norm, dtype=np.float32)
    if curves_norm.shape[1] != centroids.shape[1]:
        curves_norm = resample_rows(curves_norm, centroids.shape[1])
    n = len(curves_norm)
    best_idx = np.full(n, -1, dtype=np.int32)
    best_dist = np.full(n, np.inf, dtype=np.float32)
    for s in range(0, n, chunk_size):
        d = cdist(curves_norm[s:s + chunk_size], centroids, metric="euclidean").astype(np.float32)
        best_idx[s:s + chunk_size] = d.argmin(axis=1)
        best_dist[s:s + chunk_size] = d[np.arange(len(d)), best_idx[s:s + chunk_size]]
    return best_idx, best_dist


def is_tree_class(name, tree_keywords=("forest", "plantation", "tree")):
    return any(k in name.lower() for k in tree_keywords)


def classify_curves(raw_curves, centroids, centroid_class, class_names,
                    tree_keywords=("forest", "plantation", "tree"), sigma=1.0,
                    prefilter=None, chunk_size=500_000):
    """raw_curves: (n, T) NDVI, NaN for cloud/no data.

    prefilter: {"rule": "count", "min_ndvi": 0.20, "min_count": 20}
               (production: green in >= 20 of 36 composites), or
               {"rule": "median", "threshold": 0.22}, or None.

    Returns dict with:
      tree  (n,) uint8   1 = tree
      cls   (n,) int16   class index (-1 = filtered out / no data)
      dist  (n,) float32 distance to nearest signature (NaN if not matched)"""
    filled = fill_clouds(raw_curves, sigma=sigma)
    valid = ~np.isnan(filled).any(axis=1)
    if prefilter:
        if prefilter["rule"] == "median":
            valid &= not_barren_median(filled, prefilter["threshold"])
        elif prefilter["rule"] == "count":
            valid &= not_barren_count(filled, prefilter["min_ndvi"], prefilter["min_count"])
        else:
            raise ValueError(f"unknown prefilter rule {prefilter['rule']!r}")

    cls = np.full(len(filled), -1, dtype=np.int16)
    dist = np.full(len(filled), np.nan, dtype=np.float32)
    if valid.any():
        idx, d = nearest_centroid(znormalize(filled[valid]), centroids, chunk_size)
        cls[valid] = centroid_class[idx]
        dist[valid] = d
    tree_idx = [i for i, n in enumerate(class_names) if is_tree_class(n, tree_keywords)]
    tree = np.isin(cls, tree_idx).astype(np.uint8)
    return {"tree": tree, "cls": cls, "dist": dist}
