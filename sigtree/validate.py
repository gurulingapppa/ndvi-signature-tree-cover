"""
validate.py
-----------
Accuracy against an independent reference (ESA WorldCover tree class),
two ways:

* stratified  -- equal points per PREDICTED class (Olofsson et al. 2014
                 good practice; same protocol as the companion
                 sentinel2-tree-cover-mapping repo: 150 + 150 points)
* all pixels  -- every valid pixel of the AOI (no sampling noise)
"""
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, jaccard_score,
                             precision_score, recall_score)


def metrics(reference, predicted):
    reference = np.asarray(reference).astype(int).ravel()
    predicted = np.asarray(predicted).astype(int).ravel()
    return {
        "OA": round(float(accuracy_score(reference, predicted)), 4),
        "kappa": round(float(cohen_kappa_score(reference, predicted)), 4),
        "tree_IoU": round(float(jaccard_score(reference, predicted, zero_division=0)), 4),
        "tree_precision": round(float(precision_score(reference, predicted, zero_division=0)), 4),
        "tree_recall": round(float(recall_score(reference, predicted, zero_division=0)), 4),
        "n": int(len(reference)),
    }


def stratified_metrics(reference, predicted, valid=None, n_per_class=150, seed=42):
    reference = np.asarray(reference).ravel()
    predicted = np.asarray(predicted).ravel()
    valid = np.ones_like(predicted, bool) if valid is None else np.asarray(valid).ravel()
    rng = np.random.default_rng(seed)
    picks = []
    for c in (0, 1):
        idx = np.flatnonzero(valid & (predicted == c))
        if len(idx):
            picks.append(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
    idx = np.concatenate(picks)
    return metrics(reference[idx], predicted[idx])


def all_pixel_metrics(reference, predicted, valid=None):
    reference = np.asarray(reference).ravel()
    predicted = np.asarray(predicted).ravel()
    valid = np.ones_like(predicted, bool) if valid is None else np.asarray(valid).ravel()
    return metrics(reference[valid], predicted[valid])
