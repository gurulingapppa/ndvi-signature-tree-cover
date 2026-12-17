"""
layers.py
---------
Earth Engine image builders (Sentinel-2 NDVI composites, ESA WorldCover,
true colour). Nothing is downloaded here; see grid.fetch.
"""
import ee
import pandas as pd

from . import config


def init_ee():
    if not config.GEE_PROJECT:
        raise RuntimeError("Set the GEE_PROJECT environment variable to your Earth Engine-enabled "
                           "Google Cloud project ID (see README).")
    try:
        ee.Initialize(project=config.GEE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=config.GEE_PROJECT)


def monitor_window(year):
    m, d = config.MONITOR_START_MONTH_DAY
    return f"{year}-{m:02d}-{d:02d}", f"{year + 1}-{m:02d}-{d:02d}"


def aoi_geometry(gdf):
    return ee.Geometry(gdf.to_crs("EPSG:4326").union_all().__geo_interface__)


def _mask_clouds(img):
    keep = img.select("SCL").remap(config.SCL_CLOUD_CLASSES, [0] * len(config.SCL_CLOUD_CLASSES), 1)
    return img.updateMask(keep)


def _ndvi(img):
    # normalizedDifference drops properties: keep the timestamp so the
    # per-period filterDate below still matches.
    return (img.normalizedDifference(["B8", "B4"]).toFloat().rename("NDVI")
            .copyProperties(img, ["system:time_start"]))


def s2_ndvi_composites(region, year, n=36):
    """n equal-length median NDVI composites over the monitoring year.
    Periods without a clear observation stay masked (NaN after fetch)."""
    start, end = monitor_window(year)
    s2 = (ee.ImageCollection(config.S2_COLLECTION).filterBounds(region)
          .filterDate(start, end).map(_mask_clouds).map(_ndvi))
    empty = ee.ImageCollection([ee.Image.constant(0).toFloat().rename("NDVI").updateMask(0)])
    edges = pd.date_range(start, end, periods=n + 1)
    return ee.Image.cat([
        s2.filterDate(edges[i].strftime("%Y-%m-%d"), edges[i + 1].strftime("%Y-%m-%d"))
        .merge(empty).median().rename(f"ndvi_{i:02d}") for i in range(n)])


def worldcover(region):
    return ee.ImageCollection(config.WORLDCOVER).filterBounds(region).first().select("Map").rename("worldcover")


def true_colour(region, year):
    """Cloud-masked dry-season (Jan-Apr) RGB median, reflectance 0-1."""
    return (ee.ImageCollection(config.S2_COLLECTION).filterBounds(region)
            .filterDate(f"{year + 1}-01-01", f"{year + 1}-04-30")
            .map(_mask_clouds).select(["B4", "B3", "B2"]).median().divide(10000))
