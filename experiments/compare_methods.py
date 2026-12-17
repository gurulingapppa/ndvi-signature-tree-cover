"""
compare_methods.py
------------------
Head-to-head evaluation on the same pixels, against ESA WorldCover (tree):

  * Method 1 variants (this repo): signatures built in the same AOI
      - production     : agriculture + forest signatures, green-duration
                         pre-filter (NDVI > 0.20 in >= 20 of 36 composites)
      - + other class  : also match shrub/grass/bare "other" signatures
      - median filter  : earlier pre-filter variant (median NDVI > 0.22)
      - no pre-filter
  * Method 1, transferred : signatures pooled from the OTHER AOIs only
                            (leave-one-AOI-out; no information from the
                            target AOI's reference map)
  * Method 2 (optional)   : the Dynamic World hybrid from the companion repo
                            sentinel2-tree-cover-mapping, read from its
                            output GeoTIFFs and resampled onto the same grid

Usage:
  python experiments/compare_methods.py --year 2025 \
      [--method2-dir /path/to/tree-cover-mapping/outputs] [--cache cache/]
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

from sigtree import config
from sigtree.grid import read_raster_onto_grid
from sigtree.pipeline import build_signatures, evaluate, load_inputs, predict
from sigtree.signatures import load_signature_dir, save_signatures

AOIS = {  # repo AOI -> AOI name used by the companion repo's outputs
    "kodagu_east": "kodagu_east",
    "bundi_forest": "bundi_forest_verified",
    "hisar_mixed": "hisar_mixed",
    "sirohi_mixed": "sirohi_mixed",
}
NO_OTHER = ["agriculture", "forest"]


def flat(name, ev):
    return {"method": name,
            **{f"strat_{k}": v for k, v in ev["stratified_150x2"].items() if k != "n"},
            **{f"all_{k}": v for k, v in ev["all_pixels"].items()}}


def pool_signatures(sig_dirs, out_dir):
    """Concatenate per-class signature files from several AOIs."""
    pooled = {}
    for d in sig_dirs:
        cents, idx, names = load_signature_dir(d)
        for i, n in enumerate(names):
            pooled.setdefault(n, []).append(cents[idx == i])
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    save_signatures({n: np.vstack(v) for n, v in pooled.items()}, out_dir)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--method2-dir", default=None)
    ap.add_argument("--cache", default="outputs/cache")
    ap.add_argument("--out", default="outputs/compare")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    inputs, sig_dirs, rows, clusters = {}, {}, [], {}
    for aoi in AOIS:
        inputs[aoi] = load_inputs(f"aois/{aoi}.geojson", a.year, "sentinel2", cache_dir=a.cache)
        sig_dirs[aoi] = os.path.join(a.out, f"{aoi}_signatures")
        _, clusters[aoi], _ = build_signatures(inputs[aoi], sig_dirs[aoi])
        print(aoi, [(c["class"], c["pixels"]) for c in clusters[aoi]], flush=True)

    maps = {}
    for aoi, inp in inputs.items():
        wc_tree = float((inp["worldcover"][inp["inside"]] == 10).mean())
        variants = {
            "M1 production (agri+forest, green>=20/36)": dict(classes=NO_OTHER),
            "M1 + other class": dict(classes=None),
            "M1 median-NDVI pre-filter": dict(classes=NO_OTHER,
                                               prefilter=config.payload["predict"]["prefilter_median_variant"]),
            "M1 no pre-filter": dict(classes=NO_OTHER, prefilter=None),
        }
        for name, kw in variants.items():
            tree, _, _ = predict(inp, sig_dirs[aoi], **kw)
            if name.startswith("M1 production"):
                maps[(aoi, "m1")] = tree
            rows.append({"aoi": aoi, "worldcover_tree_share": round(wc_tree, 3),
                         "tree_share_predicted": round(float(tree[inp["inside"]].mean()), 3),
                         **flat(name, evaluate(tree, inp))})

        others = [sig_dirs[o] for o in AOIS if o != aoi]
        pooled = pool_signatures(others, os.path.join(a.out, f"{aoi}_transfer_signatures"))
        tree, _, _ = predict(inp, pooled, classes=NO_OTHER)
        maps[(aoi, "m1_transfer")] = tree
        rows.append({"aoi": aoi, "worldcover_tree_share": round(wc_tree, 3),
                     "tree_share_predicted": round(float(tree[inp["inside"]].mean()), 3),
                     **flat("M1 transferred (leave-one-AOI-out)", evaluate(tree, inp))})

        if a.method2_dir:
            p = os.path.join(a.method2_dir, f"{AOIS[aoi]}_{a.year}_local_tree_cover.tif")
            if os.path.exists(p):
                m2 = np.nan_to_num(read_raster_onto_grid(p, inp["grid"]), nan=0).astype(np.uint8)
                m2[~inp["inside"]] = 0
                maps[(aoi, "m2")] = m2
                rows.append({"aoi": aoi, "worldcover_tree_share": round(wc_tree, 3),
                             "tree_share_predicted": round(float(m2[inp["inside"]].mean()), 3),
                             **flat("M2 Dynamic World hybrid", evaluate(m2, inp))})
        print(pd.DataFrame([r for r in rows if r["aoi"] == aoi])[
            ["method", "tree_share_predicted", "strat_OA", "strat_kappa", "all_kappa", "all_tree_IoU"]
        ].to_string(index=False), flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(a.results, exist_ok=True)
    df.to_csv(os.path.join(a.results, f"method_comparison_{a.year}.csv"), index=False)
    with open(os.path.join(a.results, f"signature_clusters_{a.year}.json"), "w") as f:
        json.dump(clusters, f, indent=1)
    np.savez_compressed(os.path.join(a.out, "maps.npz"),
                        **{f"{k[0]}__{k[1]}": v for k, v in maps.items()})
    print(df.pivot_table(index="aoi", columns="method", values="all_kappa").round(3).to_string())
    return df


if __name__ == "__main__":
    main()
