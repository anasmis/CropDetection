"""Fetch a static 2021 crop/non-crop label per AOI (ESA WorldCover, class 40).

Why WorldCover and not WorldCereal:
  WorldCereal's 2021 product is only published as ~4-25 GB per-AEZ zips on Zenodo
  (no per-tile COG / STAC), so subsetting one AOI means pulling multi-GB archives.
  ESA WorldCover 2021 (v200) is the same kind of Sentinel-1/2 10 m product, lives
  on the SAME Planetary Computer STAC catalog we already use for Landsat, and its
  Cropland class (40) is a clean binary crop mask.

This is NOT a temporal cube: it is one 2021 raster per AOI. We still load it onto
the AOI's fixed GeoBox so it overlays the imagery, but co-registration is a
convenience here, not a requirement (see downloader.target_geobox).
"""
import odc.stac
import planetary_computer as pc
import rioxarray  # noqa: F401  (registers the .rio accessor)

import config
from downloader import target_geobox


def _search_worldcover(catalog, bbox, year):
    """Return the WorldCover items (one per 3x3 deg tile) overlapping the AOI."""
    search = catalog.search(
        collections=[config.WORLDCOVER_COLLECTION],
        bbox=list(bbox),
        datetime=f"{year}-01-01/{year}-12-31",   # 2021 -> v200 (2020 -> v100)
    )
    return list(search.items())


def fetch_crop_mask(catalog, aoi, res=config.TARGET_RES):
    """Load the ESA WorldCover crop mask for one AOI onto its fixed GeoBox.

    Returns (mask, epsg) where mask is a uint8 (band-less) DataArray:
        1   = cropland  (WorldCover class 40)
        0   = non-crop
        255 = nodata (outside any WorldCover tile)
    or (None, epsg) if no tile covers the AOI. `res` is the output pixel size in
    metres (default 30 to match the Landsat imagery; pass 10 for native).
    """
    geobox = target_geobox(aoi.center_lon, aoi.center_lat, res=res)
    epsg = int(geobox.crs.to_epsg())

    items = _search_worldcover(catalog, aoi.bbox, config.WORLDCOVER_YEAR)
    if not items:
        return None, epsg

    ds = odc.stac.load(
        items,
        bands=[config.WORLDCOVER_ASSET],
        geobox=geobox,
        resampling="mode",          # majority vote is the right downsample for classes
        patch_url=pc.sign,
        chunks={},
    ).load()
    if "time" in ds.dims:
        ds = ds.isel(time=0)

    lc = ds[config.WORLDCOVER_ASSET]                       # 10 = tree ... 40 = crop ...
    crop = (lc == config.WORLDCOVER_CROP_CLASS).astype("uint8")
    mask = crop.where(lc != 0, other=255).astype("uint8")  # WorldCover nodata (0) -> 255
    mask.attrs["long_name"] = f"worldcover_{config.WORLDCOVER_YEAR}_cropland_mask"
    return mask, epsg


def save_crop_mask(da, path, epsg):
    """Write the crop mask as a uint8 DEFLATE COG (nodata = 255).

    write_nodata(255) is mandatory: the array inherits WorldCover's source nodata
    of 0 from odc.stac, and 0 is our *non-crop* class -- without this override the
    file would tag every non-crop pixel as nodata.
    """
    da = da.rio.write_crs(f"EPSG:{epsg}")
    if "time" in da.coords:
        da = da.drop_vars("time")
    da = da.rio.write_nodata(255)
    da.rio.to_raster(
        path,
        driver="COG",
        dtype="uint8",
        compress="DEFLATE",
        BIGTIFF="IF_SAFER",
    )
