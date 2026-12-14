"""CLI: download a temporally-aligned Landsat C2 L2 crop-mapping dataset.

Every AOI is a stack of dates on one fixed 100 km grid, pinned to a single WRS-2
path/row so all dates share identical (off-nadir-consistent) geometry. This is
what makes the output usable as a temporal cube in crop_mask.py.

Examples:
    python main.py                                  # all 9 AOIs, per-AOI season
    python main.py --aois gharb --scenes-per-aoi 8  # one AOI, fewer dates
    python main.py --max-cloud 15 -o data/raw
"""
import argparse
import csv
import os
import sys
import time

import rasterio

import config
from stac import open_catalog, search_items, pick_path_row, select_temporal
from downloader import (
    target_geobox,
    load_group,
    covered_fraction,
    to_reflectance_stack,
    save_cog,
)
from crop_labels import fetch_crop_mask, save_crop_mask


def gather_aois(names):
    pool = list(config.AOIS)
    if names:
        wanted = {n.strip().lower() for n in names.split(",")}
        pool = [a for a in pool if a.name in wanted]
    return pool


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


def assert_aligned(paths):
    """Confirm every written tif shares an identical grid; return a summary str."""
    ref = None
    for p in paths:
        with rasterio.open(p) as src:
            grid = (str(src.crs), tuple(src.transform)[:6], src.width, src.height)
        if ref is None:
            ref = grid
        elif grid != ref:
            raise AssertionError(f"grid mismatch: {p}\n  {grid}\n  vs {ref}")
    if ref is None:
        return "no tiles"
    crs, _, w, h = ref
    return f"{len(paths)} dates aligned on {crs} grid {w}x{h}px"


def download_crop_mask(catalog, aoi, out_dir, args):
    """Fetch the static 2021 crop/non-crop label (ESA WorldCover) for one AOI."""
    path = os.path.join(out_dir, f"{aoi.name}_cropmask_{config.WORLDCOVER_YEAR}.tif")
    if os.path.exists(path) and not args.overwrite:
        print(f"[{aoi.name}] crop-mask  skip (exists)")
        return
    try:
        mask, epsg = retry(lambda: fetch_crop_mask(catalog, aoi, args.crop_mask_res))
    except Exception as exc:  # noqa: BLE001
        print(f"[{aoi.name}] crop-mask  FAILED: {exc}")
        return
    if mask is None:
        print(f"[{aoi.name}] crop-mask  none (no WorldCover {config.WORLDCOVER_YEAR} tile over AOI)")
        return
    save_crop_mask(mask, path, epsg)
    vals = mask.values
    valid = int((vals != 255).sum())
    frac = (int((vals == 1).sum()) / valid) if valid else 0.0
    print(f"[{aoi.name}] crop-mask  saved ({config.WORLDCOVER_YEAR} WorldCover, "
          f"crop frac {frac:.2f}, {args.crop_mask_res} m, EPSG:{epsg})")


def process_aoi(catalog, aoi, args, writer):
    out_dir = os.path.join(args.output, aoi.name)
    os.makedirs(out_dir, exist_ok=True)

    # Static 2021 crop-mask label — fetched first so it runs independently of the
    # (possibly empty) imagery search below, and in --crop-mask-only mode.
    if not args.no_crop_mask:
        download_crop_mask(catalog, aoi, out_dir, args)
    if args.crop_mask_only:
        return

    season_start = args.season_start or aoi.season_start or config.DEFAULT_SEASON_START
    season_end = args.season_end or aoi.season_end or config.DEFAULT_SEASON_END

    # 1) Discover which path/rows overlap the AOI this season.
    scout = retry(lambda: search_items(
        catalog, aoi.bbox, season_start, season_end, args.max_cloud))
    if not scout:
        print(f"[{aoi.name}] no scenes found in season")
        return

    pr = pick_path_row(scout, aoi.center_lon, aoi.center_lat)
    if pr is None:
        print(f"[{aoi.name}] no usable WRS path/row")
        return
    path, row = pr

    # 2) Re-search pinned to the chosen footprint, then pick temporal samples.
    items = retry(lambda: search_items(
        catalog, aoi.bbox, season_start, season_end, args.max_cloud,
        wrs_path=path, wrs_row=row))
    groups = select_temporal(items, args.scenes_per_aoi)

    geobox = target_geobox(aoi.center_lon, aoi.center_lat)
    epsg = int(geobox.crs.to_epsg())
    print(f"[{aoi.name}] path {path:03d}/row {row:03d}  {len(items)} scenes -> "
          f"{len(groups)} dates  (EPSG:{epsg}, {geobox.shape.x}x{geobox.shape.y}px, "
          f"season {season_start}..{season_end})")

    written = []
    for day, day_items in groups:
        stamp = day.strftime("%Y%m%d")
        path_tif = os.path.join(out_dir, f"{aoi.name}_{stamp}.tif")
        if os.path.exists(path_tif) and not args.overwrite:
            print(f"  {stamp}  skip (exists)")
            written.append(path_tif)
            continue

        cloud = min(i.properties.get("eo:cloud_cover", -1.0) for i in day_items)
        try:
            ds = retry(lambda items=day_items: load_group(items, geobox).load())
            cov = covered_fraction(ds)
            if cov < args.min_coverage:
                print(f"  {stamp}  skip (coverage {cov:.2f} < {args.min_coverage:.2f})")
                continue
            stack = to_reflectance_stack(ds)
            save_cog(stack, path_tif, epsg)
        except Exception as exc:  # noqa: BLE001
            print(f"  {stamp}  FAILED: {exc}")
            continue

        print(f"  {stamp}  saved (cloud {cloud:.0f}%, coverage {cov:.2f})")
        writer.writerow([aoi.name, aoi.country, stamp, f"{cloud:.1f}", epsg,
                         f"{path:03d}", f"{row:03d}", f"{cov:.4f}", path_tif])
        written.append(path_tif)

    if written:
        print(f"  -> {assert_aligned(written)}")


def main():
    p = argparse.ArgumentParser(
        description="Download a temporally-aligned Landsat C2 L2 crop dataset (9 world AOIs).")
    p.add_argument("-o", "--output", default="data/raw")
    p.add_argument("--season-start", default=None,
                   help="override every AOI's season start (default: per-AOI)")
    p.add_argument("--season-end", default=None,
                   help="override every AOI's season end (default: per-AOI)")
    p.add_argument("--max-cloud", type=float, default=config.DEFAULT_MAX_CLOUD)
    p.add_argument("--scenes-per-aoi", type=int, default=config.DEFAULT_SCENES_PER_AOI)
    p.add_argument("--min-coverage", type=float, default=config.DEFAULT_MIN_COVERAGE,
                   help="skip dates that fill less than this fraction of the box")
    p.add_argument("--aois", default=None,
                   help="comma-separated subset, e.g. gharb,kansas_us")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-crop-mask", action="store_true",
                   help="skip the ESA WorldCover 2021 crop-mask label per AOI")
    p.add_argument("--crop-mask-only", action="store_true",
                   help="fetch only the 2021 crop mask; skip the Landsat imagery")
    p.add_argument("--crop-mask-res", type=int, default=config.TARGET_RES,
                   help="crop-mask pixel size in m (default 30 = match imagery; 10 = native)")
    args = p.parse_args()

    aois = gather_aois(args.aois)
    if not aois:
        sys.exit("No AOIs selected.")

    os.makedirs(args.output, exist_ok=True)
    manifest = os.path.join(args.output, "manifest.csv")
    is_new = not os.path.exists(manifest)

    catalog = open_catalog()
    with open(manifest, "a", newline="") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(["aoi", "country", "date", "cloud_pct", "epsg",
                             "wrs_path", "wrs_row", "covered_frac", "path"])
        for aoi in aois:
            process_aoi(catalog, aoi, args, writer)

    print(f"\nDone. Manifest -> {manifest}")


if __name__ == "__main__":
    main()
