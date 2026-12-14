"""Load selected scenes via odc-stac onto a fixed grid, scale, write COGs.

The temporal guarantee lives here: every date of an AOI is loaded onto one
`target_geobox` built solely from the AOI's fixed center, so all dates share a
byte-identical grid (same CRS, transform, width, height) regardless of which
scene supplied them.
"""
import math

import numpy as np
import xarray as xr
import odc.stac
import planetary_computer as pc
import rioxarray  # noqa: F401  (registers the .rio accessor)
from affine import Affine
from odc.geo.geobox import GeoBox
from pyproj import Transformer

import config
from qa import valid_mask

_QA_FILL = 1 << 0  # Landsat C2 QA_PIXEL bit 0 = fill


def utm_epsg(lon, lat):
    """Return the UTM EPSG code for a lon/lat (north 326xx, south 327xx)."""
    zone = int((lon + 180) // 6) + 1
    base = 32700 if lat < 0 else 32600
    return base + zone


def target_geobox(center_lon, center_lat, side_km=config.BBOX_LEN_KM, res=config.TARGET_RES):
    """Build the fixed square GeoBox for an AOI.

    Deterministic by construction: the grid depends only on the AOI center, the
    side length, and the resolution -- never on a per-date scene footprint. The
    origin is snapped to a multiple of `res` so repeated builds are identical.
    """
    epsg = utm_epsg(center_lon, center_lat)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    cx, cy = tr.transform(center_lon, center_lat)

    n = round(side_km * 1000.0 / res)          # pixels per side (3333 @100km/30m)
    half = n * res / 2.0
    minx = math.floor((cx - half) / res) * res  # snap origin to grid
    maxy = math.ceil((cy + half) / res) * res
    transform = Affine(res, 0, minx, 0, -res, maxy)
    return GeoBox((n, n), transform, f"EPSG:{epsg}")


def load_group(items, geobox):
    """Load one solar-day group onto the fixed AOI GeoBox.

    Same-day scenes (e.g. two adjacent rows) are mosaicked by odc-stac. Passing
    an explicit `geobox` (not crs/resolution/bbox) is what pins every date to
    the identical grid.
    """
    ds = odc.stac.load(
        items,
        bands=config.SR_BANDS + [config.QA_BAND],
        geobox=geobox,
        groupby="solar_day",
        patch_url=pc.sign,
        dtype="uint16",
        nodata=0,
        chunks={},
    )
    if "time" in ds.dims:
        ds = ds.isel(time=0)
    return ds


def covered_fraction(ds):
    """Fraction of the box that holds an actual observation (in-swath, non-fill).

    This measures *footprint* completeness, NOT clear sky: a date is skipped
    only when the box is partly outside the scene (off-nadir/edge shortfall ->
    QA fill or nodata). Clouds are intentionally counted as "covered" because
    crop_mask.py masks them per-pixel per-date via the `valid` band, so a mostly
    cloudy date still contributes valid pixels to the temporal stack.
    """
    qa = np.asarray(ds[config.QA_BAND].values).astype(np.uint16)
    if qa.size == 0:
        return 0.0
    # qa == 0 is the out-of-swath / nodata pad; bit 0 is the QA fill flag.
    observed = (qa != 0) & ((qa & _QA_FILL) == 0)
    return float(observed.mean())


def to_reflectance_stack(ds):
    """Scale SR bands to reflectance and append a validity band.

    Output: float32 DataArray with dims (band, y, x); bands are
    [blue, green, red, nir08, swir16, swir22, valid].
    """
    layers = []
    for b in config.SR_BANDS:
        arr = ds[b].astype("float32")
        arr = arr.where(arr != 0)                       # fill -> NaN
        arr = arr * config.SR_SCALE + config.SR_OFFSET  # DN -> reflectance
        arr = arr.clip(0.0, 1.0)
        layers.append(arr)
    sr = xr.concat(layers, dim="band").assign_coords(band=config.SR_BANDS)

    valid = xr.apply_ufunc(valid_mask, ds[config.QA_BAND]).astype("float32")
    valid = valid.assign_coords(band="valid").expand_dims("band")

    out = xr.concat([sr, valid], dim="band")
    out.attrs["long_name"] = config.SR_BANDS + ["valid"]
    return out


def save_cog(da, path, crs):
    """Write the (band, y, x) stack as a DEFLATE-compressed float32 COG."""
    da = da.rio.write_crs(f"EPSG:{crs}")
    if "time" in da.coords:
        da = da.drop_vars("time")
    da.rio.to_raster(
        path,
        driver="COG",
        dtype="float32",
        compress="DEFLATE",
        predictor=3,
        BIGTIFF="IF_SAFER",
    )
