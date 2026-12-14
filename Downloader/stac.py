"""STAC search, WRS path/row pinning, and temporal scene selection.

The off-nadir / non-straight-patch problem is handled by pinning each AOI to a
single Landsat WRS-2 path/row (identical footprint geometry every revisit) and
picking the path/row that surrounds the 100 km box with the most margin.
"""
from collections import defaultdict

import planetary_computer as pc
from pystac_client import Client
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

import config
from downloader import target_geobox


def open_catalog():
    """Open the Planetary Computer STAC catalog (anonymous, auto-signing)."""
    return Client.open(config.STAC_URL, modifier=pc.sign_inplace)


def search_items(catalog, bbox, start, end, max_cloud, wrs_path=None, wrs_row=None):
    """Search Landsat C2 L2 over a bbox/season, keep only OLI sensors (L8/L9).

    When `wrs_path`/`wrs_row` are given, the search is pinned to that single
    footprint so every returned scene shares identical acquisition geometry.
    """
    query = {"eo:cloud_cover": {"lt": max_cloud}}
    if wrs_path is not None:
        query["landsat:wrs_path"] = {"eq": f"{int(wrs_path):03d}"}
    if wrs_row is not None:
        query["landsat:wrs_row"] = {"eq": f"{int(wrs_row):03d}"}

    search = catalog.search(
        collections=[config.COLLECTION],
        bbox=list(bbox),
        datetime=f"{start}/{end}",
        query=query,
    )
    items = [
        it for it in search.items()
        if it.properties.get("platform") in ("landsat-8", "landsat-9")
        and it.datetime is not None
    ]
    return items


def pick_path_row(items, center_lon, center_lat, side_km=config.BBOX_LEN_KM):
    """Choose the WRS-2 path/row that best surrounds the AOI's 100 km box.

    For each candidate path/row we take its lowest-cloud representative scene,
    project the true (rotated) footprint into the AOI's UTM grid, require it to
    fully contain the box, and rank by the margin between the box and the
    nearest footprint edge (largest margin wins -> the orbit-tilted edge stays
    farthest from the cube). Falls back to the largest-margin candidate even if
    none fully contains the box (a coverage check downstream still guards it).

    Returns (path, row) as ints, or None if no candidate has a footprint.
    """
    if not items:
        return None

    gb = target_geobox(center_lon, center_lat, side_km)
    box_utm = shape(gb.extent.geom)  # AOI box polygon in the target UTM CRS
    to_utm = Transformer.from_crs("EPSG:4326", gb.crs.to_epsg(), always_xy=True).transform

    groups = defaultdict(list)
    for it in items:
        p = it.properties.get("landsat:wrs_path")
        r = it.properties.get("landsat:wrs_row")
        if p is None or r is None or it.geometry is None:
            continue
        groups[(int(p), int(r))].append(it)

    if not groups:
        return None

    scored = []
    for (path, row), grp in groups.items():
        rep = min(grp, key=lambda i: i.properties.get("eo:cloud_cover", 100.0))
        footprint = shp_transform(to_utm, shape(rep.geometry))
        contains = footprint.contains(box_utm)
        margin = footprint.boundary.distance(box_utm) if contains else -box_utm.boundary.distance(footprint)
        # prefer: fully-contains, then larger margin, then more scenes, then lower cloud
        scored.append((
            contains,
            margin,
            len(grp),
            -min(i.properties.get("eo:cloud_cover", 100.0) for i in grp),
            (path, row),
        ))

    scored.sort(reverse=True)
    return scored[0][4]


def select_temporal(items, max_scenes):
    """Pick a temporally spread, low-cloud subset, grouped by solar day.

    Strategy:
    1) Build day-level groups (all items from the same UTC date are mosaicked).
    2) Pick one best-cloud day per month first to preserve monthly coverage.
    3) Fill remaining slots round-robin across months using each month's next
       best day until `max_scenes` is reached (or days are exhausted).

    Returns a list of (date, [items]) sorted chronologically.
    """
    if not items:
        return []

    by_month_day = defaultdict(lambda: defaultdict(list))
    for it in items:
        dt = it.datetime
        by_month_day[(dt.year, dt.month)][dt.date()].append(it)

    month_ranked_days = {}
    for month_key, day_map in by_month_day.items():
        ranked_days = sorted(
            day_map.items(),
            key=lambda kv: (
                min(i.properties.get("eo:cloud_cover", 100.0) for i in kv[1]),
                kv[0],
            ),
        )
        month_ranked_days[month_key] = ranked_days

    chosen = []
    used_days = set()

    # First pass: ensure each month contributes at least one day when possible.
    for month_key in sorted(month_ranked_days):
        ranked_days = month_ranked_days[month_key]
        if not ranked_days:
            continue
        day, day_items = ranked_days[0]
        chosen.append((day, day_items))
        used_days.add(day)

    # Second pass: add more days, balanced across months, until target count.
    if max_scenes <= 0:
        target = len(items)
    else:
        target = max_scenes

    month_pointers = {k: 1 for k in month_ranked_days}
    month_order = sorted(month_ranked_days)
    while len(chosen) < target:
        progressed = False
        for month_key in month_order:
            ranked_days = month_ranked_days[month_key]
            ptr = month_pointers[month_key]
            while ptr < len(ranked_days):
                day, day_items = ranked_days[ptr]
                ptr += 1
                if day in used_days:
                    continue
                chosen.append((day, day_items))
                used_days.add(day)
                progressed = True
                break
            month_pointers[month_key] = ptr
            if len(chosen) >= target:
                break
        if not progressed:
            break

    chosen.sort(key=lambda x: x[0])
    return chosen[:target]
