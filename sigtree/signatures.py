"""
signatures.py
-------------
Step 1 of the method: build reference NDVI signatures by k-means clustering
of z-normalised curve shapes, name each cluster, and save one .npy file per
class. Also loads signature files (yours or generated) for prediction.

File format: `<order>_<class>.npy`, a 2-D array (n_curves, T) of
z-normalised curves, e.g. `1_agriculture.npy`, `2_forest.npy`. Files are
read in sorted order, so the numeric prefix fixes the class order.
"""
import glob
import os
import re

import numpy as np
from sklearn.cluster import KMeans

from .timeseries import resample_rows


def build_signatures(curves_norm, reference_labels, n_clusters=6, random_state=44,
                     label_map=None, default_class="other", mode="per_class", min_pixels=50):
    """curves_norm: (n, T) z-normalised curves of sampled pixels.
    reference_labels: (n,) land-cover codes (ESA WorldCover) of the same pixels.

    mode="per_class" (default, mirrors production): k-means separately
        inside each reference class -- like clustering pixels inside known
        forest / plantation / agriculture areas -- giving n_clusters
        signatures per class.
    mode="majority": one k-means on all pixels, each cluster named by the
        majority reference class of its members (fully unsupervised shapes;
        fails where a class is a small minority of the AOI).

    Returns ({class_name: (k_c, T) centroids}, report rows)."""
    label_map = label_map or {}
    keep = ~np.isnan(curves_norm).any(axis=1)
    curves_norm, reference_labels = curves_norm[keep], np.asarray(reference_labels)[keep]
    names = np.array([label_map.get(int(c), default_class) for c in reference_labels])
    if mode == "per_class":
        sigs, report = {}, []
        for name in sorted(set(names)):
            sub = curves_norm[names == name]
            if len(sub) < min_pixels:
                continue
            k = int(min(n_clusters, len(sub)))
            km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(sub)
            sigs[name] = km.cluster_centers_.astype(np.float32)
            counts = np.bincount(km.labels_, minlength=k)
            report += [{"class": str(name), "cluster": j, "pixels": int(counts[j])} for j in range(k)]
        return sigs, report
    if mode != "majority":
        raise ValueError(f"unknown mode {mode!r}")
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit(curves_norm)
    sigs, report = {}, []
    for k in range(n_clusters):
        members = reference_labels[km.labels_ == k]
        codes, counts = np.unique(members, return_counts=True)
        top = int(codes[counts.argmax()])
        name = label_map.get(top, default_class)
        sigs.setdefault(name, []).append(km.cluster_centers_[k])
        report.append({"cluster": k, "pixels": int(len(members)), "majority_worldcover": top,
                       "majority_share": round(float(counts.max() / len(members)), 3),
                       "tree_share": round(float((members == 10).mean()), 3), "class": str(name)})
    return {n: np.vstack(c).astype(np.float32) for n, c in sigs.items()}, report


def save_signatures(sigs, directory, order=("agriculture", "forest", "other")):
    os.makedirs(directory, exist_ok=True)
    names = [n for n in order if n in sigs] + sorted(n for n in sigs if n not in order)
    paths = []
    for i, name in enumerate(names, start=1):
        p = os.path.join(directory, f"{i}_{name}.npy")
        np.save(p, sigs[name])
        paths.append(p)
    return paths


def _as_curve(x):
    try:
        arr = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 1 and arr.size:
        return arr
    if arr.ndim == 2 and 1 in arr.shape:
        return arr.reshape(-1)
    return None


def load_centroid_file(path):
    """One signature file -> (n_curves, T), values used as stored.

    Accepts a single 1-D curve, a 2-D stack of curves, or an object array of
    curves with different lengths (resampled to the longest), like the
    production loader."""
    raw = np.load(path, allow_pickle=True)
    if raw.dtype == object:
        items = list(raw.ravel())
    elif raw.ndim == 1:
        items = [raw]
    elif raw.ndim == 2:
        items = list(raw)
    else:
        items = [raw.reshape(-1)]
    curves = [c for c in (_as_curve(i) for i in items) if c is not None]
    if not curves:
        raise ValueError(f"No usable signature curves in {path}")
    t = max(len(c) for c in curves)
    return np.vstack([resample_rows(c[None, :], t) for c in curves])


def class_name_from_file(path):
    """'2_forest.npy' -> 'forest'; '3.Forest_profiles.npy' -> 'forest';
    '1.Agri_profiles.npy' -> 'agri'."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    stem = re.sub(r"^\d+[._-]*", "", stem)
    while True:
        new = re.sub(r"[._-]*(profiles?|signatures?|master|final|flat|znorm)$", "", stem)
        if new == stem:
            break
        stem = new
    return stem or "class"


def load_signature_dir(directory, classes=None):
    """Load every .npy in `directory` (sorted). Returns (centroids (m, T),
    centroid_class_index (m,), class_names). `classes` keeps only those
    class names, in file order."""
    files = sorted(glob.glob(os.path.join(directory, "*.npy")))
    if classes is not None:
        files = [f for f in files if class_name_from_file(f) in set(classes)]
    if not files:
        raise FileNotFoundError(f"No matching .npy signature files in {directory}")
    arrays = [load_centroid_file(f) for f in files]
    t = max(a.shape[1] for a in arrays)
    centroids = np.vstack([resample_rows(a, t) for a in arrays]).astype(np.float32)
    idx = np.concatenate([np.full(len(a), i, dtype=np.int16) for i, a in enumerate(arrays)])
    return centroids, idx, [class_name_from_file(f) for f in files]
