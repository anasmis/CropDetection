"""CLI: build the NON-TEMPORAL, globally-dispersed crop-mapping dataset from
Google Earth Engine (free, no requester-pays egress).

GEE-native twin of sample_sites.py. Same site list, same CLI/output (images/,
masks/, manifest.csv). ONE backend (Earth Engine) for both the imagery and the
label:

    x = Landsat 8/9 Collection-2 LEVEL-1 TOA reflectance (LANDSAT/LC0{8,9}/C02/T1_TOA)
    y = ESA WorldCover 2021 v200 cropland mask (ESA/WorldCover/v200)

Resolution: imagery is written at its NATIVE 30 m on the 1560 x 2936 frame
(dcfg.NATIVE_SHAPE_PX) -- NO on-the-fly 43 m resample here; a separate script
resamples 30 m -> 43 m (1088 x 2048) downstream. The 30 m grid origin is snapped
to the 43 m Gecko grid so that downstream resample lands cleanly on 1088 x 2048.
The WorldCover label is aggregated 10 m -> 30 m (mode) onto the SAME 30 m grid so
image and mask stay pixel-aligned.

Radiometry: T1_TOA is already TOA reflectance (sun-corrected), so this is just
clip[0, SR_REFLECTANCE_MAX] -> 8-bit stretch (matches the deploy bit depth and
keeps each frame under GEE's 48 MiB getDownloadURL cap).

Speed: cloud/fill/valid fractions are computed SERVER-SIDE and the whole window's
candidates are scored in ONE request (not one-by-one), so only kept scenes are
downloaded and scene selection costs a single round-trip per window.

Auth (once):
    ..\\.venv\\Scripts\\earthengine.exe authenticate
Run:
    python sample_sites_gee.py --gee-project YOUR_PROJECT_ID                       # all regions, 700
    python sample_sites_gee.py --gee-project ... --regions na_kansas_5 --total-budget 3
"""

import argparse
import csv
import hashlib
import math
import os
import random
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

import ee
import rioxarray  # noqa: F401  (.rio accessor)
import xarray as xr
from pyproj import Transformer

import dataset_config as dcfg
from qa import _REJECT  # same CFMask reject bitmask as the STAC pipeline

# Landsat OLI (L8/L9) TOA band numbers for the common names in dcfg.SR_BANDS.
GEE_BAND_MAP = {
    "blue": "B2", "green": "B3", "red": "B4",
    "nir08": "B5", "swir16": "B6", "swir22": "B7",
}
GEE_QA_BAND = "QA_PIXEL"
L8 = "LANDSAT/LC08/C02/T1_TOA"
L9 = "LANDSAT/LC09/C02/T1_TOA"
WORLDCOVER_IC = "ESA/WorldCover/v200"

# Coarse scale for the server-side QA/coverage fractions. The fractions are
# identical to ~3 decimals vs the native 30 m scale but ~2x cheaper to reduce.
STAT_SCALE_M = 90


def retry(fn, attempts=3, delay=5):
    """Run fn with simple exponential backoff (transient EE / network errors)."""
    last = None
    for k in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(delay * (k + 1))
    raise last


def utm_epsg(lon, lat):
    """UTM EPSG for a lon/lat (north 326xx, south 327xx)."""
    return (32700 if lat < 0 else 32600) + int((lon + 180) // 6) + 1


def stable_seed(*parts):
    """Deterministic 64-bit seed from parts (independent of PYTHONHASHSEED)."""
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def chip_grid(center_lon, center_lat):
    """The native 30 m chip grid for a region seed.

    Returns (epsg, transform, region). The grid is 1560 x 2936 @ 30 m. Its origin
    is snapped to the 43 m Gecko grid so a downstream 30 m -> 43 m resample lands
    exactly on the 1088 x 2048 frame.
    """
    epsg = utm_epsg(center_lon, center_lat)
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    cx, cy = fwd.transform(center_lon, center_lat)

    # Snap the origin to the 43 m target grid (clean downstream 43 m resample).
    tstep = dcfg.TARGET_GSD_M
    tH, tW = dcfg.DEPLOY_SHAPE_PX
    minx = math.floor((cx - tW * tstep / 2.0) / tstep) * tstep
    maxy = math.ceil((cy + tH * tstep / 2.0) / tstep) * tstep

    # Native 30 m grid covering that footprint.
    step = dcfg.NATIVE_GSD_M
    H, W = dcfg.NATIVE_SHAPE_PX
    maxx = minx + W * step
    miny = maxy - H * step
    transform = [step, 0, minx, 0, -step, maxy]
    region = ee.Geometry.Rectangle(
        [minx, miny, maxx, maxy], proj=f"EPSG:{epsg}", geodesic=False, evenOdd=True)
    return epsg, transform, region


def _download(url, path):
    """Fetch a GEE GeoTIFF URL to a local file (with retry)."""
    def go():
        with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as fh:
            fh.write(r.read())
    retry(go)


# GEE's getDownloadURL rejects any request whose size exceeds this many bytes,
# and it counts pixels at 2 bytes/band regardless of the output dtype. The native
# 30 m 7-band frame is ~64 MB > cap, so downloads are split into row-tiles.
_GEE_REQ_CAP_BYTES = 50331648
_GEE_BYTES_PER_BAND_PX = 2


def _tile_rows(height, width, nbands):
    """Max output rows per getDownloadURL request that stays under the size cap."""
    max_px = int((_GEE_REQ_CAP_BYTES / (nbands * _GEE_BYTES_PER_BAND_PX)) * 0.95)
    return max(1, min(height, max_px // width))


def _download_grid(out_img, epsg, transform, bands, path, band_names, dtype, nodata,
                   max_tile_rows=None):
    """Download an EE image over the chip grid (row-tiled) and save one COG.

    getDownloadURL caps request SIZE, so tall frames are fetched in row-blocks and
    concatenated along y. `max_tile_rows` additionally caps rows/request for
    COMPUTE-heavy graphs (e.g. the mask's reduceResolution, which blows GEE's
    per-request memory limit on the full frame even though its output is tiny).
    """
    step, minx, maxy = transform[0], transform[2], transform[5]
    H, W = dcfg.NATIVE_SHAPE_PX
    tile_h = _tile_rows(H, W, len(bands))
    if max_tile_rows is not None:
        tile_h = min(tile_h, max_tile_rows)

    tiles = []
    y = 0
    while y < H:
        th = min(tile_h, H - y)
        t_transform = [step, 0, minx, 0, -step, maxy - y * step]
        url = retry(lambda tt=t_transform, hh=th: out_img.getDownloadURL({
            "bands": bands, "crs": f"EPSG:{epsg}", "crs_transform": tt,
            "dimensions": [W, hh], "format": "GEO_TIFF",
        }))
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            _download(url, tmp_path)
            # Read fully into memory INSIDE the context so GDAL releases the file
            # handle before we delete it (Windows locks open files -> WinError 32).
            with rioxarray.open_rasterio(tmp_path) as src:
                tiles.append(src.load())
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        y += th

    da = xr.concat(tiles, dim="y") if len(tiles) > 1 else tiles[0]
    if band_names is not None:
        da = da.assign_coords(band=band_names)
    elif da.sizes.get("band", 1) == 1:
        da = da.squeeze("band", drop=True)
    da = da.rio.write_crs(f"EPSG:{epsg}")
    if nodata is not None:
        da = da.rio.write_nodata(nodata)
    da.rio.to_raster(path, driver="COG", dtype=dtype, compress="DEFLATE", BIGTIFF="IF_SAFER")


# ------------------------------------------------------------------ imagery ---
def toa_collection(region, start, end, max_cloud):
    """Merged L8+L9 TOA collection over the chip region and window."""
    ic = ee.ImageCollection(L8).merge(ee.ImageCollection(L9)) \
        .filterBounds(region).filterDate(start, end)
    if max_cloud is not None:
        ic = ic.filter(ee.Filter.lt("CLOUD_COVER", max_cloud))
    return ic


def window_candidates(region, epsg, start, end, max_cloud):
    """All candidate scenes in a window WITH their server-side QA fractions.

    ONE round-trip: each scene's coverage (cov) and clear-sky (val) fractions over
    the chip are reduced server-side and returned together. Returns a list of dicts
    {id, t, cloud, cov, val}.
    """
    ic = toa_collection(region, start, end, max_cloud)
    crs = f"EPSG:{epsg}"

    def per(im):
        cov = im.select("B4").mask()
        clear = im.select(GEE_QA_BAND).bitwiseAnd(_REJECT).eq(0)
        d = ee.Image.cat([cov.rename("cov"), clear.And(cov).unmask(0).rename("val")]) \
            .reduceRegion(ee.Reducer.mean(), region, scale=STAT_SCALE_M, crs=crs, maxPixels=1e9)
        return ee.Feature(None, {
            "id": im.get("system:id"), "t": im.get("system:time_start"),
            "cloud": im.get("CLOUD_COVER"), "cov": d.get("cov"), "val": d.get("val"),
        })

    feats = retry(lambda: ic.map(per).getInfo())["features"]
    out = []
    for f in feats:
        p = f["properties"]
        if p.get("id") and p.get("t") is not None:
            out.append(p)
    return out


def pick_scene(cands, args, rng):
    """Random clear-enough, fully-covering scene (client-side); (cand, val) or Nones.

    fill = 1 - cov must be <= max_fill_frac (off-nadir / scene-edge guard) AND the
    clear-sky fraction val must be >= min_valid_frac.
    """
    order = list(cands)
    rng.shuffle(order)
    for c in order[:args.max_scene_tries]:
        fill = 1.0 - (c.get("cov") or 0.0)
        val = c.get("val") or 0.0
        if fill <= args.max_fill_frac and val >= args.min_valid_frac:
            return c, val
    return None, None


def build_image(img, epsg):
    """Server-side native-30 m uint8 output: [SR_BANDS..., valid].

    TOA reflectance clipped to [0, SR_REFLECTANCE_MAX] and stretched to the deploy
    bit depth; a clear-sky validity band appended. No resampling: the frame is the
    scene's native 30 m, placed onto the chip's 30 m grid at download time.
    """
    gee_bands = [GEE_BAND_MAP[b] for b in dcfg.SR_BANDS]
    sr = img.select(gee_bands).rename(dcfg.SR_BANDS)
    dn = sr.clamp(0.0, dcfg.SR_REFLECTANCE_MAX) \
        .divide(dcfg.SR_REFLECTANCE_MAX).multiply(dcfg.DN_MAX).round()
    cov = img.select("B4").mask()
    valid = img.select(GEE_QA_BAND).bitwiseAnd(_REJECT).eq(0).And(cov)
    out = dn.addBands(valid.rename("valid")).unmask(0).toUint8()
    return out.select(dcfg.SR_BANDS + ["valid"])


def download_image(img, epsg, transform, path):
    """Build + download one scene's native-30 m frame, saved as a COG."""
    out = build_image(img, epsg)
    bands = dcfg.SR_BANDS + ["valid"]
    _download_grid(out, epsg, transform, bands, path, bands, "uint8", nodata=0)


# --------------------------------------------------------------------- mask ---
def mask_stats(region, epsg):
    """Server-side (coverage_frac, crop_frac) of the WorldCover chip."""
    wc = ee.ImageCollection(WORLDCOVER_IC).first().select("Map")
    crop = wc.eq(dcfg.WORLDCOVER_CROP_CLASS)
    d = retry(lambda: ee.Image.cat([
        wc.mask().rename("cov"), crop.unmask(0).rename("crop"),
    ]).reduceRegion(ee.Reducer.mean(), region, scale=dcfg.NATIVE_GSD_M,
                    crs=f"EPSG:{epsg}", maxPixels=1e9).getInfo())
    cov = d.get("cov") or 0.0
    crop_frac = (d.get("crop") or 0.0) / cov if cov > 0 else 0.0
    return cov, crop_frac


def download_mask(epsg, transform, path):
    """WorldCover cropland mask aggregated 10 m -> 30 m (mode): {1, 0, 255 nd}."""
    crs = f"EPSG:{epsg}"
    wc = ee.ImageCollection(WORLDCOVER_IC).first().select("Map")
    crop10 = wc.eq(dcfg.WORLDCOVER_CROP_CLASS).reproject(crs=crs, scale=dcfg.WORLDCOVER_GSD_M)
    crop30 = crop10.reduceResolution(ee.Reducer.mode(), True).reproject(crs=crs, crsTransform=transform)
    out = crop30.toUint8().unmask(255)                 # 255 where WorldCover has no land
    # reduceResolution(mode) over 10 m is memory-heavy: cap rows/request (2 tiles
    # already clears the limit; 512 -> 3 tiles for margin across regions).
    _download_grid(out, epsg, transform, ["Map"], path, None, "uint8", nodata=255,
                   max_tile_rows=512)


# ------------------------------------------------------------------ region ----
def _clamp_lonlat(lon, lat):
    lat = max(-75.0, min(75.0, lat))
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lon, lat


def _candidate_centers(region):
    """Seed center first, then nearby offsets to recover sparse-scene areas."""
    offsets = [(0.0, 0.0), (1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5)]
    for dlon, dlat in offsets:
        yield _clamp_lonlat(region.center_lon + dlon, region.center_lat + dlat)


def _date(cand):
    return datetime.fromtimestamp(cand["t"] / 1000.0, tz=timezone.utc).strftime("%Y%m%d")


def fill_missing_dates(region, region_geom, epsg, args, selected, used_dates):
    """Fallback: fill missing dates from the full imagery year when windows are sparse."""
    if len(selected) >= args.dates_per_site:
        return selected
    cands = retry(lambda: window_candidates(
        region_geom, epsg, f"{dcfg.IMAGERY_YEAR}-01-01", f"{dcfg.IMAGERY_YEAR}-12-31", args.max_cloud))
    rng = random.Random(stable_seed(args.seed, region.name, "fallback"))
    rng.shuffle(cands)
    for c in cands:
        if len(selected) >= args.dates_per_site:
            break
        d = _date(c)
        if d in used_dates:
            continue
        fill = 1.0 - (c.get("cov") or 0.0)
        val = c.get("val") or 0.0
        if fill > args.max_fill_frac or val < args.min_valid_frac:
            continue
        used_dates.add(d)
        selected.append((-1, c, val))
    return selected


def process_region(region, args, writer, budget_left):
    """Process one globally dispersed region seed; return kept image+mask pairs."""
    windows = region.windows or dcfg.SAMPLE_WINDOWS
    img_dir = os.path.join(args.output, "images")
    mask_dir = os.path.join(args.output, "masks")

    for center_lon, center_lat in _candidate_centers(region):
        if budget_left is not None and budget_left <= 0:
            return 0
        epsg, transform, region_geom = chip_grid(center_lon, center_lat)

        # --- mask (y): filter on cropland fraction before touching imagery ----
        try:
            cov, crop_frac = mask_stats(region_geom, epsg)
        except Exception:  # noqa: BLE001
            continue
        if args.require_full_mask and cov < 0.999:
            continue
        if not (dcfg.MIN_CROP_FRAC <= crop_frac <= dcfg.MAX_CROP_FRAC):
            continue

        # --- image (x): one clear scene per window, then full-year fallback ---
        selected = []            # list of (window_idx, cand, val)
        used_dates = set()
        for wi, (start, end) in enumerate(windows):
            cands = retry(lambda s=start, e=end: window_candidates(region_geom, epsg, s, e, args.max_cloud))
            if not cands:
                continue
            rng = random.Random(stable_seed(args.seed, region.name, wi))
            cand, val = pick_scene(cands, args, rng)
            if cand is None:
                continue
            d = _date(cand)
            if d in used_dates:
                continue
            used_dates.add(d)
            selected.append((wi, cand, val))

        selected = fill_missing_dates(region, region_geom, epsg, args, selected, used_dates)
        if len(selected) < args.dates_per_site:
            continue

        # --- write the chip: mask once, then each kept date --------------------
        site_id = f"{region.name}_r00c00"
        mask_path = os.path.join(mask_dir, f"{site_id}.tif")
        mask_saved = False
        pairs = 0
        for wi, cand, val in selected[:args.dates_per_site]:
            if budget_left is not None and pairs >= budget_left:
                break
            d = _date(cand)
            img_path = os.path.join(img_dir, f"{site_id}_{d}.tif")
            if os.path.exists(img_path) and not args.overwrite:
                continue
            try:
                if not mask_saved:
                    download_mask(epsg, transform, mask_path)
                    mask_saved = True
                download_image(ee.Image(cand["id"]), epsg, transform, img_path)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{site_id} {d}] FAILED: {exc}")
                continue
            writer.writerow([site_id, region.name, region.country,
                             f"{center_lon:.4f}", f"{center_lat:.4f}", wi, d,
                             f"{(cand.get('cloud') or -1.0):.1f}", epsg, f"{val:.4f}",
                             f"{crop_frac:.4f}", img_path, mask_path])
            pairs += 1

        if pairs:
            print(f"[{region.name}] kept {pairs} pairs (crop {crop_frac:.2f})")
            return pairs

    return 0


def main():
    p = argparse.ArgumentParser(
        description="Build the non-temporal global crop dataset (native 30 m) from Google Earth Engine.")
    p.add_argument("-o", "--output", default="data/sites")
    p.add_argument("--gee-project", default=os.environ.get("EE_PROJECT"),
                   help="Google Cloud project id for ee.Initialize (or set EE_PROJECT)")
    p.add_argument("--regions", default=None, help="comma-separated subset, e.g. na_kansas_5")
    p.add_argument("--total-budget", type=int, default=dcfg.TOTAL_CHIP_BUDGET,
                   help="stop after this many kept image+mask pairs across all regions")
    p.add_argument("--min-valid-frac", type=float, default=dcfg.MIN_VALID_FRAC)
    p.add_argument("--max-fill-frac", type=float, default=dcfg.MAX_FILL_FRAC)
    p.add_argument("--max-scene-tries", type=int, default=dcfg.MAX_SCENE_TRIES)
    p.add_argument("--dates-per-site", type=int, default=dcfg.REQUIRED_DATES_PER_SITE)
    p.add_argument("--max-cloud", type=float, default=dcfg.DEFAULT_MAX_CLOUD)
    p.add_argument("--seed", type=int, default=dcfg.RANDOM_SEED)
    p.add_argument("--allow-partial-mask", dest="require_full_mask",
                   action="store_false", default=dcfg.REQUIRE_FULL_MASK)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if not args.gee_project:
        sys.exit("Pass --gee-project YOUR_PROJECT_ID (or set EE_PROJECT).")
    if args.dates_per_site > len(dcfg.SAMPLE_WINDOWS):
        sys.exit("dates-per-site cannot exceed number of SAMPLE_WINDOWS.")

    regions = list(dcfg.REGIONS)
    if args.regions:
        want = {n.strip().lower() for n in args.regions.split(",")}
        regions = [r for r in regions if r.name in want]
    if not regions:
        sys.exit("No regions selected.")

    ee.Initialize(project=args.gee_project)

    os.makedirs(os.path.join(args.output, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.output, "masks"), exist_ok=True)
    manifest = os.path.join(args.output, "manifest.csv")
    is_new = not os.path.exists(manifest)

    total = 0
    with open(manifest, "a", newline="") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(["site_id", "region", "country", "lon", "lat", "window",
                             "date", "cloud_pct", "epsg", "valid_frac", "crop_frac",
                             "image_path", "mask_path"])
        for region in regions:
            left = None if args.total_budget is None else args.total_budget - total
            if left is not None and left <= 0:
                break
            total += process_region(region, args, writer, left)

    print(f"\nDone. {total} image+mask pairs -> {manifest}")


if __name__ == "__main__":
    main()
