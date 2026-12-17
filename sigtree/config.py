"""
config.py
---------
Method parameters, laid out like the original production payload:
one block for signature building ("clustering") and one for prediction.
No credentials here: the Earth Engine project comes from GEE_PROJECT.
"""
import os

GEE_PROJECT = os.environ.get("GEE_PROJECT")
OUTPUT_DIR = os.environ.get("SIGTREE_OUTPUT_DIR", "outputs")

# Monitoring year Y = 1 May Y -> 30 Apr Y+1 (one Kharif + one Rabi season).
MONITOR_START_MONTH_DAY = (5, 1)

payload = {
    # Step 1 -- build reference signatures (k-means on NDVI curve shapes)
    "signatures": {
        "n_clusters": 6,              # as in production
        "sample_pixels": 30_000,      # pixels sampled per AOI for k-means
        "random_state": 44,           # as in production
        # Reference classes. Production clustered pixels inside known forest,
        # plantation and agriculture areas; here ESA WorldCover provides
        # them. "per_class" = k-means inside each class (production-like);
        # "majority" = one k-means, clusters named by majority class.
        "mode": "per_class",
        "worldcover_to_class": {10: "forest", 40: "agriculture"},
        "default_class": "other",     # shrub, grass, built-up, bare, water ...
    },
    # Step 2 -- classify every pixel by nearest signature
    "predict": {
        # None = use every signature file in the folder. The production
        # library had three: 1.Agri, 2.Plantation, 3.Forest profiles.
        # Generated libraries also contain an "other" class (shrub, grass,
        # bare, built-up); keeping it was the most accurate variant in all
        # four test AOIs (see results/). Use ["agriculture", "forest"] for
        # the strict two-class production setup.
        "classes": None,
        # A pixel is tree if its nearest signature's class name contains
        # one of these (production: plantation OR forest -> tree).
        "tree_keywords": ["forest", "plantation", "tree"],
        "gaussian_sigma": 1.0,                  # cloud-gap smoothing
        # Pre-filter before shape matching. NDVI was stored as uint8 =
        # NDVI*100 + 100, so stored 120 = NDVI 0.20.
        #   production (v2.5.x): NDVI > 0.20 in >= 20 of 36 composites,
        #                        i.e. green for ~200 days of the year
        #   earlier variant:     median NDVI > 0.22 (stored 122)
        "prefilter": {"rule": "count", "min_ndvi": 0.20, "min_count": 20},
        "prefilter_median_variant": {"rule": "median", "threshold": 0.22},
        "chunk_size": 500_000,                  # memory-safe distance blocks
    },
}

SENSORS = {
    "sentinel2": {
        "scale_m": 10,
        "n_composites": 36,           # ~10-day composites
    },
    "landsat": {
        "scale_m": 30,
        "composite_days": 16,          # 16-day max-NDVI composites
        # Landsat barren rule from production: NDVI > 0.11 in at least
        # 14 of the ~23 composites of the year.
        "barren_min_ndvi": 0.11,
        "barren_min_count": 14,
        "stac_url": "https://planetarycomputer.microsoft.com/api/stac/v1",
        "collection": "landsat-c2-l2",
        "platforms": ["landsat-8", "landsat-9"],
    },
}

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SCL_CLOUD_CLASSES = [3, 8, 9, 10]
WORLDCOVER = "ESA/WorldCover/v200"
WORLDCOVER_TREE = 10

# Earth Engine pixel fetching (used by grid.py)
SCALE_M = 10
EE_MAX_BYTES = 48 * 1024 * 1024
EE_BYTES_SAFETY = 0.6
FETCH_WORKERS = 8
NODATA = -9999.0
