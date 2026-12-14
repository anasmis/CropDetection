"""CLI: build a NON-TEMPORAL, globally-dispersed crop-mapping dataset.

Each region in dataset_config.REGIONS is one independent agricultural site around
the globe. For each site and each SAMPLE_WINDOW (half-year windows spanning
2021), we pick ONE randomly chosen clear-enough Landsat scene (x), paired with
an ESA WorldCover 2021 crop mask (y) over the same footprint.

Image AND mask are resampled onto ONE shared geobox at the deploy sensor's grid
(dataset_config.TARGET_GSD_M, 43 m Gecko) so every pair is pixel-aligned and
matches the onboard 1088 x 2048 frame shape (sensor_config.yaml is the single
source of truth for grid, footprint and bit depth):
    - Landsat 30 m   -> 43 m via "average"  (x)
    - WorldCover 10 m -> 43 m via "mode"     (y, category-safe)

Radiometry: imagery is written 8-bit (deploy sensor bit depth), NOT 16-bit SR.
Off-nadir: a scene is used only if its WRS-2 footprint fully contains the chip
and leaves no fill wedge, so no image is cropped into an irregular parallelogram.

Output:
        data/sites/
            manifest.csv
            images/<region>_rNNcNN_<YYYYMMDD>.tif  uint8 COG, [SR_BANDS..., valid]
            masks/<region>_rNNcNN.tif              uint8 COG, {1 crop, 0 non-crop, 255 nd}
        (the mask is the annual 2021 label, shared by every date of the same chip;
         image and mask are byte-for-byte co-registered on the same grid.)

Examples:
    python sample_sites.py                                   # all regions
    python sample_sites.py --regions egypt_nile_delta        # one region
    python sample_sites.py --total-budget 500 -o data/sites
"""

import argparse
import csv
import hashlib
import math
import os
import random
import sys
import time

import numpy as np
import xarray as xr
import odc.stac
import odc.geo.xr  # noqa: F401  (.odc accessor for reproject)
import planetary_computer as pc
import rioxarray  # noqa: F401  (.rio accessor)
from affine import Affine
from odc.geo.geobox import GeoBox
from pyproj import Transformer
from pystac_client import Client
from shapely.geometry import shape, box

import dataset_config as dcfg
from qa import fill_mask, valid_mask


def retry(fn, attempts=3, delay=5):
    """Run fn with simple exponential backoff (transient Azure/network errors)."""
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


def iter_chips(center_lon, center_lat):
    """Yield one independent chip geobox centered on the region seed.

    The chip is snapped to the deploy-sensor (Gecko) pixel grid in local UTM at
    dcfg.TARGET_GSD_M. Image (Landsat) and mask (WorldCover) are both loaded onto
    THIS geobox, so they are pixel-identical by construction and already sit on
    the exact onboard frame shape.
    """
    epsg = utm_epsg(center_lon, center_lat)
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    cx, cy = fwd.transform(center_lon, center_lat)

    step = dcfg.TARGET_GSD_M
    height_px, width_px = dcfg.DEPLOY_SHAPE_PX
    half_w = (width_px * step) / 2.0
    half_h = (height_px * step) / 2.0
    minx = math.floor((cx - half_w) / step) * step
    maxy = math.ceil((cy + half_h) / step) * step
    transform = Affine(step, 0, minx, 0, -step, maxy)
    gb = GeoBox((height_px, width_px), transform, f"EPSG:{epsg}")
    yield 0, 0, gb, epsg


def chip_lonlat_bbox(gb, epsg):
    """Axis-aligned EPSG:4326 bbox (and center) of a chip geobox."""
    bb = gb.boundingbox
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    xs, ys = [], []
    for x in (bb.left, bb.right):
        for y in (bb.bottom, bb.top):
            lon, lat = inv.transform(x, y)
            xs.append(lon)
            ys.append(lat)
    bbox = (min(xs), min(ys), max(xs), max(ys))
    center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
    return bbox, center


def stable_seed(*parts):
    """Deterministic 64-bit seed from parts (independent of PYTHONHASHSEED)."""
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def scenes_in_window(catalog, lon, lat, start, end, max_cloud=None):
    """All L8/L9 scenes over a center within [start, end]."""
    bbox = dcfg.search_bbox(lon, lat)
    kwargs = {
        "collections": [dcfg.LANDSAT_COLLECTION],
        "bbox": list(bbox),
        "datetime": f"{start}/{end}",
    }
    if max_cloud is not None:
        kwargs["query"] = {"eo:cloud_cover": {"lt": max_cloud}}
    search = catalog.search(**kwargs)
    return [
        it for it in search.items()
        # PC reports "landsat-8", USGS landsatlook reports "LANDSAT_8": match both.
        if str(it.properties.get("platform", "")).lower().startswith("landsat")
        and it.datetime is not None
    ]


def _clamp_lonlat(lon, lat):
    lat = max(-75.0, min(75.0, lat))
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lon, lat


def _candidate_centers(region):
    """Try seed center first, then nearby offsets to recover sparse-scene areas."""
    offsets = [
        (0.0, 0.0),
        (1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5),
        (3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0),
        (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0),
    ]
    for dlon, dlat in offsets:
        yield _clamp_lonlat(region.center_lon + dlon, region.center_lat + dlat)


def find_site_center_and_windows(catalog, region, windows):
    """Find a nearby center that yields scenes for all required windows.

    Pass 1: cloud-prefiltered search.
    Pass 2: relaxed search (no cloud-prefilter) for sparse locations.
    """
    best = None
    best_count = -1
    required = dcfg.REQUIRED_DATES_PER_SITE

    for max_cloud in (dcfg.DEFAULT_MAX_CLOUD, None):
        for lon, lat in _candidate_centers(region):
            win_items = []
            for start, end in windows:
                items = retry(lambda s=start, e=end, lo=lon, la=lat, mc=max_cloud:
                              scenes_in_window(catalog, lo, la, s, e, mc))
                win_items.append(items)
            ok = sum(1 for items in win_items if items)
            if ok > best_count:
                best = (lon, lat, win_items)
                best_count = ok
            if ok >= required:
                return lon, lat, win_items

    return best


def scenes_full_year(catalog, lon, lat, max_cloud=None):
    """All L8/L9 scenes over a center for full imagery year."""
    return scenes_in_window(
        catalog,
        lon,
        lat,
        f"{dcfg.IMAGERY_YEAR}-01-01",
        f"{dcfg.IMAGERY_YEAR}-12-31",
        max_cloud=max_cloud,
    )


def fill_missing_dates(catalog, center_lon, center_lat, gb, chip_poly, args, selected, used_dates, region_name):
    """Fallback: fill missing dates from full-year scene pool when windows are sparse."""
    missing = args.dates_per_site - len(selected)
    if missing <= 0:
        return selected

    extra_items = retry(lambda: scenes_full_year(catalog, center_lon, center_lat, dcfg.DEFAULT_MAX_CLOUD))
    if not extra_items:
        extra_items = retry(lambda: scenes_full_year(catalog, center_lon, center_lat, None))
    if not extra_items:
        return selected

    rng = random.Random(stable_seed(args.seed, region_name, "fallback"))
    order = list(extra_items)
    rng.shuffle(order)

    for it in order:
        if len(selected) >= args.dates_per_site:
            break
        if it.datetime is None:
            continue
        date = it.datetime.strftime("%Y%m%d")
        if date in used_dates:
            continue
        if not scene_covers_chip(it, chip_poly):
            continue  # same off-nadir containment guard as the window pass
        try:
            ds = retry(lambda it=it: load_scene_chip(it, gb))
        except Exception:  # noqa: BLE001
            continue
        qa = np.asarray(ds[dcfg.QA_BAND].values).astype("uint16")
        if float(fill_mask(qa).mean()) > args.max_fill_frac:
            continue
        vfrac = float(valid_mask(qa).mean())
        if vfrac < args.min_valid_frac:
            continue
        selected.append((-1, ds, it, vfrac))
        used_dates.add(date)

    return selected


# Native (30 m) fetch resampling: pull each band onto the native grid as-is. The
# fetch grid and the Landsat source are both 30 m, so "nearest" keeps the source
# DN untouched; QA must be nearest anyway so bit flags are never blended.
_NATIVE_RESAMPLING = {b: "nearest" for b in dcfg.SR_BANDS}
_NATIVE_RESAMPLING[dcfg.QA_BAND] = "nearest"


def _to_s3(url):
    """Rewrite a landsatlook https band href to its requester-pays s3:// twin.

    landsatlook serves the band COGs from the requester-pays `usgs-landsat` bucket;
    the https href needs an authenticated session, the s3:// alternate only needs
    AWS credentials + requester-pays (configured in main()).
    """
    return url.replace("https://landsatlook.usgs.gov/data/", "s3://usgs-landsat/")


def _native_geobox(gb):
    """A 30 m geobox covering the exact extent of the 43 m target geobox `gb`."""
    bb = gb.boundingbox
    step = dcfg.NATIVE_GSD_M
    transform = Affine(step, 0, bb.left, 0, -step, bb.top)
    h, w = dcfg.NATIVE_SHAPE_PX
    return GeoBox((h, w), transform, gb.crs)


def load_scene_chip(item, gb):
    """Load one L1 scene at native 30 m, then resample onto the 43 m target `gb`.

    Two-step by design: the imagery is fetched on the native 30 m grid
    (dcfg.NATIVE_SHAPE_PX ~ 1560 x 2936, sized to cover the 1088 x 2048 @ 43 m
    footprint), then the SR bands are area-averaged and QA nearest-resampled down
    to the 43 m frame. The returned dataset sits on `gb` (1088 x 2048), exactly as
    the downstream QA/stretch/save steps expect.
    """
    gb_native = _native_geobox(gb)
    ds = odc.stac.load(
        [item],
        bands=dcfg.SR_BANDS + [dcfg.QA_BAND],
        geobox=gb_native,
        resampling=_NATIVE_RESAMPLING,
        patch_url=_to_s3,
        dtype="uint16",
        nodata=0,
        chunks={},
    ).load()
    if "time" in ds.dims:
        ds = ds.isel(time=0)
    # 30 m -> 43 m: SR bands area-average (downsample), QA nearest (bit-safe).
    out = {b: ds[b].odc.reproject(gb, resampling="average") for b in dcfg.SR_BANDS}
    out[dcfg.QA_BAND] = ds[dcfg.QA_BAND].odc.reproject(gb, resampling="nearest")
    return xr.Dataset(out)


def _toa_to_dn(arr, sun_elev_deg):
    """Landsat L1 TOA scaled DN -> deploy-sensor DN in [0, DN_MAX].

    reflectance = (DN*TOA_REFL_MULT + TOA_REFL_ADD) / sin(sun_elevation), clipped
    to [0, SR_REFLECTANCE_MAX], then linearly stretched to the deploy bit depth.
    Fill (0) -> reflectance<0 -> 0.
    """
    refl = arr.astype("float32") * dcfg.TOA_REFL_MULT + dcfg.TOA_REFL_ADD
    refl = refl / math.sin(math.radians(sun_elev_deg))  # sun-angle correction
    refl = refl.clip(0.0, dcfg.SR_REFLECTANCE_MAX)
    dn = (refl / dcfg.SR_REFLECTANCE_MAX) * dcfg.DN_MAX
    return (dn + 0.5).astype(dcfg.OUTPUT_DTYPE)  # round-to-nearest


def to_training_uint8(ds, sun_elev_deg):
    """Stretch L1 TOA to the deploy sensor's bit depth and append a validity band.

    Output is dcfg.OUTPUT_DTYPE (uint8 for the 8-bit Gecko), band order
    SR_BANDS + ["valid"]. Attrs record the exact reflectance<->DN mapping so the
    stretch is reversible / auditable downstream. sun_elev_deg is the scene's
    view:sun_elevation (needed for the L1 TOA-reflectance correction).
    """
    layers = [_toa_to_dn(ds[b], sun_elev_deg) for b in dcfg.SR_BANDS]
    sr = xr.concat(layers, dim="band").assign_coords(band=dcfg.SR_BANDS)
    v = xr.apply_ufunc(valid_mask, ds[dcfg.QA_BAND]).astype(dcfg.OUTPUT_DTYPE)
    v = v.assign_coords(band="valid").expand_dims("band")
    out = xr.concat([sr, v], dim="band")
    out.attrs["long_name"] = dcfg.SR_BANDS + ["valid"]
    out.attrs["bit_depth"] = dcfg.BIT_DEPTH
    out.attrs["dn_max"] = dcfg.DN_MAX
    out.attrs["reflectance_max"] = dcfg.SR_REFLECTANCE_MAX
    out.attrs["dn_to_reflectance"] = dcfg.SR_REFLECTANCE_MAX / dcfg.DN_MAX
    return out


def load_mask_chip(catalog, bbox, gb):
    """WorldCover 2021 crop mask resampled onto the chip geobox: {1, 0, 255}.

    Loaded on the SAME geobox as the image (so it is pixel-aligned and identically
    shaped) with "mode" resampling: the 10 m land-cover classes are aggregated to
    the 43 m grid by majority vote, which is category-correct (never blends class
    codes the way bilinear would).
    """
    search = catalog.search(
        collections=[dcfg.WORLDCOVER_COLLECTION],
        bbox=list(bbox),
        datetime=f"{dcfg.WORLDCOVER_YEAR}-01-01/{dcfg.WORLDCOVER_YEAR}-12-31",
    )
    items = list(search.items())
    if not items:
        return None
    ds = odc.stac.load(
        items,
        bands=[dcfg.WORLDCOVER_ASSET],
        geobox=gb,
        resampling="mode",
        patch_url=pc.sign,
        nodata=0,
        chunks={},
    ).load()
    if "time" in ds.dims:
        ds = ds.isel(time=0)
    lc = ds[dcfg.WORLDCOVER_ASSET]
    crop = (lc == dcfg.WORLDCOVER_CROP_CLASS).astype("uint8")
    return crop.where(lc != 0, other=255).astype("uint8")


def _save(da, path, epsg, dtype, nodata=None, predictor=1):
    da = da.rio.write_crs(f"EPSG:{epsg}")
    if "time" in da.coords:
        da = da.drop_vars("time")
    if nodata is not None:
        da = da.rio.write_nodata(nodata)
    kw = {"predictor": predictor} if dtype == "float32" else {}
    da.rio.to_raster(path, driver="COG", dtype=dtype, compress="DEFLATE",
                     BIGTIFF="IF_SAFER", **kw)


def scene_covers_chip(item, chip_poly):
    """True if the scene footprint fully contains the chip (no off-nadir wedge)."""
    if item.geometry is None:
        return False
    try:
        footprint = shape(item.geometry).buffer(0)  # fix self-touching rings
    except Exception:  # noqa: BLE001
        return False
    return footprint.contains(chip_poly)


def pick_scene(candidates, gb, args, rng):
    """Random clear-enough scene from candidates (shuffled); (ds, item, vfrac) or Nones.

    A scene is rejected unless it leaves essentially no FILL over the chip (the
    off-nadir / WRS-2-edge guard) AND is clear enough (cloud/shadow) over what
    remains. Fill and cloud are checked separately so a scene-edge wedge can never
    hide behind the cloud budget.
    """
    order = list(candidates)
    rng.shuffle(order)
    for it in order[:args.max_scene_tries]:
        try:
            ds = retry(lambda it=it: load_scene_chip(it, gb))
        except Exception:  # noqa: BLE001
            continue
        qa = np.asarray(ds[dcfg.QA_BAND].values).astype("uint16")
        if float(fill_mask(qa).mean()) > args.max_fill_frac:
            continue  # irregular off-nadir crop -> reject
        f = float(valid_mask(qa).mean())
        if f >= args.min_valid_frac:
            return ds, it, f
    return None, None, None


def process_region(landsat_catalog, mask_catalog, region, args, writer, budget_left):
    """Process one globally dispersed region seed; return kept image+mask pairs.

    Two catalogs: `landsat_catalog` (USGS landsatlook, the L1 imagery) and
    `mask_catalog` (Planetary Computer, the WorldCover crop mask).
    """
    windows = region.windows or dcfg.SAMPLE_WINDOWS
    resolved = find_site_center_and_windows(landsat_catalog, region, windows)
    if resolved is None:
        print(f"[{region.name}] no 2021 scenes found")
        return 0
    center_lon, center_lat, win_items = resolved
    if not any(win_items):
        print(f"[{region.name}] no 2021 scenes found")
        return 0

    img_dir = os.path.join(args.output, "images")
    mask_dir = os.path.join(args.output, "masks")
    pairs = 0            # image+mask pairs written (== manifest rows)
    chips_kept = 0       # distinct chips that yielded >=1 pair
    cap = args.max_chips_per_region

    for r, c, gb, epsg in iter_chips(center_lon, center_lat):
        if budget_left is not None and pairs >= budget_left:
            break
        if cap is not None and chips_kept >= cap:
            break

        site_id = f"{region.name}_r{r:02d}c{c:02d}"
        mask_path = os.path.join(mask_dir, f"{site_id}.tif")
        bbox, (clon, clat) = chip_lonlat_bbox(gb, epsg)
        chip_poly = box(*bbox)

        # --- mask (y): load once per chip onto the SAME geobox as the image ----
        try:
            mask = retry(lambda: load_mask_chip(mask_catalog, bbox, gb))
        except Exception:  # noqa: BLE001
            mask = None
        if mask is None:
            continue
        vals = mask.values
        # "chip swath == available WorldCover mask": require full coverage.
        if args.require_full_mask and bool((vals == 255).any()):
            continue
        valid_px = int((vals != 255).sum())
        crop_frac = (int((vals == 1).sum()) / valid_px) if valid_px else 0.0
        if not (dcfg.MIN_CROP_FRAC <= crop_frac <= dcfg.MAX_CROP_FRAC):
            continue

        # --- image (x): require target number of dates per site ----------------
        selected = []
        used_dates = set()
        for wi, items in enumerate(win_items):
            if budget_left is not None and pairs >= budget_left:
                break
            # Require the scene footprint to FULLY CONTAIN the chip (not merely
            # intersect) so no off-nadir parallelogram edge crops it irregularly.
            candidates = [it for it in items if scene_covers_chip(it, chip_poly)]
            if not candidates:
                continue
            rng = random.Random(stable_seed(args.seed, region.name, r, c, wi))
            chosen_ds, chosen, vfrac = pick_scene(candidates, gb, args, rng)
            if chosen_ds is None:
                continue
            date = chosen.datetime.strftime("%Y%m%d")
            if date in used_dates:
                continue
            used_dates.add(date)

            selected.append((wi, chosen_ds, chosen, vfrac))

        selected = fill_missing_dates(
            landsat_catalog,
            center_lon,
            center_lat,
            gb,
            chip_poly,
            args,
            selected,
            used_dates,
            region.name,
        )

        if len(selected) < args.dates_per_site:
            continue

        mask_saved = False
        for wi, chosen_ds, chosen, vfrac in selected[:args.dates_per_site]:
            if budget_left is not None and pairs >= budget_left:
                break

            date = chosen.datetime.strftime("%Y%m%d")
            img_path = os.path.join(img_dir, f"{site_id}_{date}.tif")
            if os.path.exists(img_path) and not args.overwrite:
                continue  # already have this date (deterministic seed -> same pick)

            if not mask_saved:
                _save(mask, mask_path, epsg, "uint8", nodata=255)
                mask_saved = True
            sun_elev = float(chosen.properties.get(dcfg.SUN_ELEV_PROP, 90.0))
            _save(to_training_uint8(chosen_ds, sun_elev), img_path, epsg, dcfg.OUTPUT_DTYPE, nodata=0)

            cloud = chosen.properties.get("eo:cloud_cover", -1.0)
            writer.writerow([site_id, region.name, region.country, f"{clon:.4f}",
                             f"{clat:.4f}", wi, date, f"{cloud:.1f}", epsg,
                             f"{vfrac:.4f}", f"{crop_frac:.4f}", img_path, mask_path])
            pairs += 1

        if mask_saved:
            chips_kept += 1
            if chips_kept % 25 == 0:
                print(f"[{region.name}] kept {chips_kept} chips / {pairs} pairs...")

    print(f"[{region.name}] done: {chips_kept} site chips, {pairs} image+mask pairs")
    return pairs


def main():
    p = argparse.ArgumentParser(
        description="Build a non-temporal global crop dataset: 8-bit imagery + co-registered "
                    "crop mask (same geobox/GSD), required dates per site.")
    p.add_argument("-o", "--output", default="data/sites")
    p.add_argument("--regions", default=None, help="comma-separated subset, e.g. egypt_nile_delta,us_kansas")
    p.add_argument("--max-chips-per-region", type=int, default=dcfg.MAX_CHIPS_PER_REGION)
    p.add_argument("--total-budget", type=int, default=dcfg.TOTAL_CHIP_BUDGET,
                   help="stop after this many kept image+mask pairs across all regions")
    p.add_argument("--min-valid-frac", type=float, default=dcfg.MIN_VALID_FRAC)
    p.add_argument("--max-fill-frac", type=float, default=dcfg.MAX_FILL_FRAC,
                   help="max out-of-footprint fill fraction; guards against off-nadir "
                        "scene-edge wedges cropping the chip irregularly")
    p.add_argument("--max-scene-tries", type=int, default=dcfg.MAX_SCENE_TRIES,
                   help="random scenes to try per chip/window before giving up")
    p.add_argument("--dates-per-site", type=int, default=dcfg.REQUIRED_DATES_PER_SITE,
                   help="required number of dates per location (site kept only if met)")
    p.add_argument("--seed", type=int, default=dcfg.RANDOM_SEED,
                   help="base seed for the per-chip/window random scene pick (reproducible)")
    p.add_argument("--allow-partial-mask", dest="require_full_mask",
                   action="store_false", default=dcfg.REQUIRE_FULL_MASK,
                   help="keep chips even where WorldCover only partially covers them")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    regions = list(dcfg.REGIONS)
    if args.regions:
        want = {n.strip().lower() for n in args.regions.split(",")}
        regions = [r for r in regions if r.name in want]
    if not regions:
        sys.exit("No regions selected.")
    if args.dates_per_site > len(dcfg.SAMPLE_WINDOWS):
        sys.exit("dates-per-site cannot exceed number of SAMPLE_WINDOWS.")
    if args.regions is None and len(regions) < dcfg.MIN_LOCATIONS_TARGET:
        sys.exit(f"Default REGIONS must provide at least {dcfg.MIN_LOCATIONS_TARGET} locations.")

    os.makedirs(os.path.join(args.output, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.output, "masks"), exist_ok=True)
    manifest = os.path.join(args.output, "manifest.csv")
    is_new = not os.path.exists(manifest)

    # Landsat L1 band COGs live in the requester-pays `usgs-landsat` S3 bucket
    # (us-west-2). GDAL must be told to pay egress; this uses the default AWS
    # credential chain (env vars / ~/.aws), so valid AWS creds are REQUIRED.
    odc.stac.configure_rio(
        cloud_defaults=True,
        aws={"requester_pays": True, "region_name": "us-west-2"},
    )

    # Two catalogs: imagery (USGS landsatlook, unsigned) and mask (PC, signed).
    landsat_catalog = Client.open(dcfg.LANDSAT_STAC_URL)
    mask_catalog = Client.open(dcfg.WORLDCOVER_STAC_URL, modifier=pc.sign_inplace)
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
            total += process_region(landsat_catalog, mask_catalog, region, args, writer, left)

    print(f"\nDone. {total} image+mask pairs -> {manifest}")


if __name__ == "__main__":
    main()
