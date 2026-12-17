"""
landsat.py
----------
Landsat 8/9 Collection-2 Level-2 NDVI composites from Microsoft Planetary
Computer (free, no account needed). This is the production path for years
before Sentinel-2 coverage and for long back-casts.

Differences from the original Landsat loader, both deliberate:
* Surface-reflectance scale/offset (x 0.0000275 - 0.2) is applied before
  NDVI. Raw DN NDVI is biased low because of the offset.
* Clouds are masked with the QA_PIXEL bit flags (fill, dilated cloud,
  cirrus, cloud, cloud shadow) in addition to the original bright-pixel rule.
"""
import numpy as np
import pandas as pd

from . import config
from .layers import monitor_window

QA_BITS = (0, 1, 2, 3, 4)   # fill, dilated cloud, cirrus, cloud, cloud shadow


def landsat_ndvi_composites(grid, gdf, year, composite_days=16):
    """Return (T, H, W) float32 max-NDVI composites on `grid` (30 m)."""
    import planetary_computer as pc
    import pystac_client
    from odc.geo.geobox import GeoBox
    from odc.stac import load

    cfg = config.SENSORS["landsat"]
    start, end = monitor_window(year)
    bbox = list(gdf.to_crs("EPSG:4326").total_bounds)
    catalog = pystac_client.Client.open(cfg["stac_url"], modifier=pc.sign_inplace)
    items = catalog.search(collections=[cfg["collection"]], bbox=bbox, datetime=f"{start}/{end}",
                           query={"platform": {"in": cfg["platforms"]}}).item_collection()
    if not len(items):
        raise RuntimeError(f"No Landsat scenes for {bbox} {start}..{end}")

    geobox = GeoBox(grid.shape, grid.transform, grid.crs)
    ds = load(items, bands=["red", "nir08", "green", "blue", "qa_pixel"], geobox=geobox,
              groupby="solar_day", chunks={})
    qa = ds["qa_pixel"].astype("uint16")
    cloudy = sum(((qa >> b) & 1) for b in QA_BITS) > 0
    bright = (ds["blue"] >= 17500) | (ds["green"] >= 17500)       # original rule
    red = ds["red"].where(ds["red"] > 0) * 0.0000275 - 0.2
    nir = ds["nir08"].where(ds["nir08"] > 0) * 0.0000275 - 0.2
    ndvi = ((nir - red) / (nir + red + 1e-6)).where(~cloudy & ~bright)
    comp = ndvi.resample(time=f"{composite_days}D", origin=pd.Timestamp(start)).max(dim="time")
    arr = comp.compute().to_numpy().astype(np.float32)
    arr[(arr < -1) | (arr > 1)] = np.nan
    return arr, len(items)
