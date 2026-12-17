"""
Step 2: tree-cover map for an AOI by NDVI signature matching.

  # build signatures in the same AOI, then classify
  python run.py --aoi aois/kodagu_east.geojson --year 2025

  # use an existing signature library (yours or from build_signatures.py)
  python run.py --aoi aois/bundi_forest.geojson --year 2025 --signatures signatures/kodagu_east

  # Landsat 8/9 (Planetary Computer), e.g. for years before Sentinel-2
  python run.py --aoi aois/bundi_forest.geojson --year 2016 --sensor landsat --signatures my_landsat_sigs/
"""
import argparse

from sigtree.pipeline import run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--signatures", default=None, help="folder of .npy signature files (default: build in AOI)")
    ap.add_argument("--classes", nargs="*", default=None, help="only use these signature classes")
    ap.add_argument("--sensor", choices=["sentinel2", "landsat"], default="sentinel2")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="outputs/cache")
    a = ap.parse_args()
    run(a.aoi, a.year, out_dir=a.out, sensor=a.sensor, signature_dir=a.signatures,
        classes=a.classes, cache_dir=a.cache)


if __name__ == "__main__":
    main()
