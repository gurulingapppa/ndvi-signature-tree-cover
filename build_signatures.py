"""
Step 1: build reference NDVI signatures for an AOI.

  python build_signatures.py --aoi aois/kodagu_east.geojson --year 2025 --out signatures/kodagu_east
"""
import argparse

from sigtree.pipeline import build_signatures, load_inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aoi", required=True, help="GeoJSON / shapefile of the area")
    ap.add_argument("--year", type=int, required=True, help="monitoring year Y = 1 May Y .. 30 Apr Y+1")
    ap.add_argument("--out", required=True, help="output folder for the .npy signature files")
    ap.add_argument("--sensor", choices=["sentinel2", "landsat"], default="sentinel2")
    ap.add_argument("--n-clusters", type=int, default=None)
    ap.add_argument("--mode", choices=["per_class", "majority"], default=None)
    ap.add_argument("--cache", default="outputs/cache")
    a = ap.parse_args()
    params = {k: v for k, v in {"n_clusters": a.n_clusters, "mode": a.mode}.items() if v is not None}
    inputs = load_inputs(a.aoi, a.year, a.sensor, cache_dir=a.cache)
    sigs, _, paths = build_signatures(inputs, a.out, params)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
