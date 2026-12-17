"""
pipeline.py
-----------
Two steps, mirroring the production jobs:

  build_signatures(...)  k-means on NDVI curve shapes -> named .npy signatures
  predict(...)           nearest-signature tree / non-tree map + accuracy

`load_inputs` downloads (and caches) the NDVI stack and the ESA WorldCover
reference for an AOI on one shared pixel grid.
"""
import json
import os
import time

import numpy as np
import rasterio

from . import config, layers
from .classify import classify_curves
from .grid import aoi_mask, fetch, grid_for_aoi, load_aoi
from .signatures import build_signatures as _build, load_signature_dir, save_signatures
from .timeseries import fill_clouds, znormalize
from .validate import all_pixel_metrics, stratified_metrics


def _tag(aoi_path, year, sensor):
    return f"{os.path.splitext(os.path.basename(aoi_path))[0]}_{year}_{sensor}"


def load_inputs(aoi_path, year, sensor="sentinel2", cache_dir=None):
    """Returns dict(grid, inside (H,W) bool, ndvi (T,H,W) float32,
    worldcover (H,W) int16). Cached as .npz when cache_dir is given."""
    gdf = load_aoi(aoi_path)
    scale = config.SENSORS[sensor]["scale_m"]
    grid = grid_for_aoi(gdf, scale=scale)
    inside = aoi_mask(gdf, grid)
    cache = os.path.join(cache_dir, _tag(aoi_path, year, sensor) + ".npz") if cache_dir else None
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {"grid": grid, "inside": inside, "ndvi": z["ndvi"], "worldcover": z["worldcover"],
                "n_scenes": int(z["n_scenes"])}

    layers.init_ee()
    region = layers.aoi_geometry(gdf)
    wc = fetch(layers.worldcover(region), grid)[0][0]
    if sensor == "sentinel2":
        ndvi, _ = fetch(layers.s2_ndvi_composites(region, year, config.SENSORS[sensor]["n_composites"]), grid)
        n_scenes = -1
    else:
        from .landsat import landsat_ndvi_composites
        ndvi, n_scenes = landsat_ndvi_composites(grid, gdf, year, config.SENSORS["landsat"]["composite_days"])
    wc = np.nan_to_num(wc, nan=0).astype(np.int16)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(cache, ndvi=ndvi, worldcover=wc, n_scenes=n_scenes)
    return {"grid": grid, "inside": inside, "ndvi": ndvi, "worldcover": wc, "n_scenes": n_scenes}


def _curves(ndvi, mask):
    return ndvi.reshape(ndvi.shape[0], -1)[:, np.asarray(mask).ravel()].T


def build_signatures(inputs, out_dir, params=None, seed=None):
    """Sample pixels inside the AOI, cluster their z-normalised NDVI curves,
    name clusters by majority WorldCover class, save .npy files."""
    p = dict(config.payload["signatures"], **(params or {}))
    rng = np.random.default_rng(p["random_state"] if seed is None else seed)
    idx = np.flatnonzero(inputs["inside"].ravel())
    idx = rng.choice(idx, min(p["sample_pixels"], len(idx)), replace=False)
    raw = inputs["ndvi"].reshape(inputs["ndvi"].shape[0], -1)[:, idx].T
    curves = znormalize(fill_clouds(raw, sigma=config.payload["predict"]["gaussian_sigma"]))
    sigs, report = _build(curves, inputs["worldcover"].ravel()[idx], n_clusters=p["n_clusters"],
                          random_state=p["random_state"], label_map=p["worldcover_to_class"],
                          default_class=p["default_class"], mode=p["mode"])
    paths = save_signatures(sigs, out_dir)
    with open(os.path.join(out_dir, "clusters.json"), "w") as f:
        json.dump(report, f, indent=2)
    return sigs, report, paths


def predict(inputs, signature_dir, sensor="sentinel2", classes=None, prefilter="default"):
    """Classify every pixel inside the AOI. Returns (tree map, class map,
    class names). prefilter="default" uses the production rule for the
    sensor; pass a dict to override or None to disable."""
    p = config.payload["predict"]
    classes = classes if classes is not None else p["classes"]
    centroids, cidx, names = load_signature_dir(signature_dir, classes=classes)
    if prefilter == "default":
        if sensor == "landsat":
            s = config.SENSORS["landsat"]
            prefilter = {"rule": "count", "min_ndvi": s["barren_min_ndvi"], "min_count": s["barren_min_count"]}
        else:
            prefilter = p["prefilter"]
    inside = inputs["inside"]
    out = classify_curves(_curves(inputs["ndvi"], inside), centroids, cidx, names,
                          tree_keywords=p["tree_keywords"], sigma=p["gaussian_sigma"],
                          prefilter=prefilter, chunk_size=p["chunk_size"])
    tree = np.zeros(inside.shape, dtype=np.uint8)
    cls = np.full(inside.shape, -1, dtype=np.int16)
    tree[inside], cls[inside] = out["tree"], out["cls"]
    return tree, cls, names


def evaluate(tree, inputs):
    ref = (inputs["worldcover"] == config.WORLDCOVER_TREE).astype(np.uint8)
    valid = inputs["inside"] & (inputs["worldcover"] > 0)
    return {"stratified_150x2": stratified_metrics(ref, tree, valid),
            "all_pixels": all_pixel_metrics(ref, tree, valid)}


def write_tif(path, array, grid, nodata=None):
    profile = {"driver": "GTiff", "dtype": str(array.dtype), "count": 1, "compress": "lzw",
               "height": grid.height, "width": grid.width, "crs": grid.crs,
               "transform": grid.transform, "nodata": nodata}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)


def run(aoi_path, year, out_dir=None, sensor="sentinel2", signature_dir=None, classes=None,
        cache_dir=None):
    """Full run: (build signatures unless given) -> predict -> GeoTIFF +
    summary JSON with accuracy vs ESA WorldCover."""
    t0 = time.time()
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    tag = _tag(aoi_path, year, sensor)
    inputs = load_inputs(aoi_path, year, sensor, cache_dir=cache_dir)
    print(f"[{time.time() - t0:5.0f}s] {tag}: NDVI {inputs['ndvi'].shape}, "
          f"{np.isnan(inputs['ndvi'][:, inputs['inside']]).mean():.0%} cloud/no-data")
    report = None
    if signature_dir is None:
        signature_dir = os.path.join(out_dir, f"{tag}_signatures")
        _, report, _ = build_signatures(inputs, signature_dir)
        print(f"[{time.time() - t0:5.0f}s] signatures -> {signature_dir}: "
              f"{sorted(set(r['class'] for r in report))}")
    tree, cls, names = predict(inputs, signature_dir, sensor, classes)
    tif = os.path.join(out_dir, f"{tag}_tree_cover.tif")
    write_tif(tif, tree, inputs["grid"])
    summary = {"aoi": aoi_path, "year": year, "sensor": sensor, "signature_dir": signature_dir,
               "classes": names, "tree_fraction": round(float(tree[inputs["inside"]].mean()), 4),
               "accuracy_vs_worldcover": evaluate(tree, inputs), "clusters": report}
    with open(os.path.join(out_dir, f"{tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{time.time() - t0:5.0f}s] wrote {tif}  tree={summary['tree_fraction']:.1%}  "
          f"{summary['accuracy_vs_worldcover']}")
    return {"tif": tif, "summary": summary, "tree": tree, "cls": cls, "inputs": inputs}
