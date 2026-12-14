"""Configuration for the Landsat C2 L2 crop-mapping data downloader.

The dataset is **temporal**: every AOI is a stack of dates on the *exact same*
100 km grid so downstream code (crop_mask.py) can read the same pixel window
across time. Each AOI is pinned to a single Landsat WRS-2 path/row so all dates
share identical acquisition geometry, and the 100 km box sits well inside the
~185 km footprint so the orbit-rotated scene edge never clips it (off-nadir /
non-straight patch problem). All imagery is Landsat Collection 2 Level-2 surface
reflectance at 30 m to stay resolution-consistent with the downstream ~39 m
Gecko target.
"""
from dataclasses import dataclass
import math
from typing import Optional

# --- Source ---------------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"

# Planetary Computer common-name assets (OLI/TIRS, Landsat 8/9).
SR_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
QA_BAND = "qa_pixel"

# Collection 2 Level-2 surface-reflectance scaling.
SR_SCALE = 0.0000275
SR_OFFSET = -0.2

TARGET_RES = 30       # metres (native Landsat grid)
BBOX_LEN_KM = 100.0   # side length of the square AOI cube

# --- Crop-mask label (ESA WorldCover 2021 v200, same Planetary Computer catalog) ---
# A static per-AOI crop/non-crop label. WorldCereal's 2021 product ships only as
# multi-GB per-AEZ zips (no per-tile COG), so we use WorldCover, whose Cropland
# class (40) gives an equivalent binary mask and is directly loadable here.
WORLDCOVER_COLLECTION = "esa-worldcover"
WORLDCOVER_ASSET = "map"
WORLDCOVER_CROP_CLASS = 40   # WorldCover legend: 40 = Cropland
WORLDCOVER_YEAR = 2021       # 2021 -> v200 (2020 -> v100)


def search_bbox(center_lon, center_lat, side_km=BBOX_LEN_KM, pad=1.15):
    """Return an EPSG:4326 envelope around a center for the STAC prefilter.

    Sized `pad` x the target box so the search catches every overlapping WRS-2
    path/row, not just the one that happens to be centered. The download grid
    itself is a projected GeoBox (see downloader.target_geobox), not this bbox.
    """
    half_km = (side_km * pad) / 2.0
    lat_delta = half_km / 111.32
    lon_delta = half_km / (111.32 * math.cos(math.radians(center_lat)))
    return (
        center_lon - lon_delta,
        center_lat - lat_delta,
        center_lon + lon_delta,
        center_lat + lat_delta,
    )


# --- Areas of interest ----------------------------------------------------
@dataclass
class AOI:
    name: str
    center_lon: float
    center_lat: float
    country: str
    # Optional per-AOI growing season; falls back to DEFAULT_SEASON_* when None.
    # Southern-hemisphere winter cereal runs on a shifted calendar.
    season_start: Optional[str] = None
    season_end: Optional[str] = None

    @property
    def bbox(self):
        """EPSG:4326 search envelope (prefilter only)."""
        return search_bbox(self.center_lon, self.center_lat)


# One Moroccan AOI (the inference target) plus ten global winter-cereal
# breadbaskets. Each center is snapped to the centroid of the Landsat WRS-2
# scene that covers the region, so the fixed 100 km box sits fully inside one
# scene footprint (~32 km margin) and never straddles two path/rows. WRS-2
# path/row itself is auto-detected at download time.
AOIS = [
    # Morocco — the inference target region.
    # (Center kept as-is: already fully contained, and its tiles are downloaded.)
    AOI("gharb", -5.45, 34.40, "MA"),
    # Northern-hemisphere winter cereal (default Nov->Jun season applies).
    AOI("kansas_us", -98.528, 38.903, "US"),        # Great Plains hard red winter wheat
    AOI("washington_palouse", -117.791, 46.026, "US",
        season_start="2025-10-01", season_end="2026-07-31"),  # PNW / Walla Walla winter wheat, later harvest
    AOI("egypt_nile", 30.357, 30.303, "EG"),        # irrigated Nile-delta winter wheat
    AOI("ukraine", 33.212, 48.863, "UA"),
    AOI("punjab_in", 75.164, 30.304, "IN",
        season_start="2025-11-01", season_end="2026-05-15"),  # rabi wheat
    AOI("france_beauce", 1.785, 47.446, "FR"),
    AOI("turkey_konya", 32.380, 37.473, "TR"),
    AOI("china_ncp", 114.922, 34.609, "CN",
        season_start="2025-10-15", season_end="2026-06-30"),  # sown early Oct
    # Southern-hemisphere winter cereal (shifted calendar: sow autumn Apr-Jun,
    # harvest late spring/summer Nov-Jan).
    AOI("australia_wa", 118.186, -31.745, "AU",
        season_start="2025-04-15", season_end="2025-12-15"),
    AOI("argentina_pampas", -60.716, -36.047, "AR",
        season_start="2025-05-15", season_end="2026-01-15"),
]


# --- Defaults -------------------------------------------------------------
# Northern-hemisphere winter-cereal cycle: sow Nov-Dec, peak Feb-Mar,
# harvest May-Jun. Overridden per-AOI where the local calendar differs.
DEFAULT_SEASON_START = "2025-11-01"
DEFAULT_SEASON_END = "2026-06-30"
DEFAULT_MAX_CLOUD = 20.0        # percent, STAC prefilter
DEFAULT_SCENES_PER_AOI = 18     # temporal samples spread across the season
# A date is written only if at least this fraction of the 100 km box is filled
# by clear/valid observations (guards against edge/off-nadir shortfall).
DEFAULT_MIN_COVERAGE = 0.98
