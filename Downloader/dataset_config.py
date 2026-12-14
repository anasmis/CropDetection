"""Config for the NON-TEMPORAL, multi-site crop-mapping dataset (onboard-EO focus).

Why this exists (vs the temporal config.py):
  Onboard Earth observation sees a single snapshot, not a time series, so this
  dataset drops temporal stacking entirely. Instead of a few AOIs x many dates, it
  maximises the number of INDEPENDENT single-date sites. Each sample is a pair:

    x = one single-date 2021 Landsat image chip   (~80 km side at native 30 m)
    y = matching-footprint ESA WorldCover crop/non-crop mask (native 10 m)

  Image and label share the 2021 reference year, so they are semantically aligned
  ("same date" = same annual product year). Because temporal alignment is gone,
  each chip is fetched independently: it pulls its own clearest 2021 growing-season
    scene, and the mask is loaded over the same footprint while preserving each
    source's native resolution.

Read alongside ../sensor_config.yaml (deploy sensor = Gecko RGB @ ~39 m; this
dataset trains the ground-side teacher / the RGB student for that target).
"""
from dataclasses import dataclass
import math
import os
from typing import Optional

import yaml

# --- Single source of truth: ../sensor_config.yaml ------------------------
# The deploy sensor (Gecko) dictates the target grid, footprint and bit depth;
# the train sensor (Landsat) dictates the bands we download. Read them here so
# no sensor number is hard-coded in the downloader (see sensor_config.yaml).
_SENSOR_CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "sensor_config.yaml")
with open(_SENSOR_CFG_PATH, "r", encoding="utf-8") as _fh:
    SENSOR = yaml.safe_load(_fh)

_DEPLOY = SENSOR["deploy_sensor"]
_TRAIN = SENSOR["train_sensor"]

# --- Source ---------------------------------------------------------------
# Landsat imagery comes from the USGS landsatlook STAC as Collection 2 LEVEL-1
# (top-of-atmosphere scaled DN, NOT surface reflectance). Planetary Computer's
# landsat-c2-l1 is MSS-only (1972-2013); landsatlook carries L8/L9 L1 for 2021.
# Its band COGs live in the requester-pays `usgs-landsat` AWS bucket, so scene
# loads rewrite the https href to s3:// and GDAL is put in requester-pays mode in
# sample_sites.main() (needs AWS credentials + accepts egress charges).
LANDSAT_STAC_URL = "https://landsatlook.usgs.gov/stac-server"
LANDSAT_COLLECTION = "landsat-c2l1"
# The WorldCover crop mask stays on Microsoft Planetary Computer (landsatlook does
# not host esa-worldcover). Image and mask therefore use two separate catalogs.
WORLDCOVER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# Back-compat: STAC_URL keeps naming the (PC) mask endpoint for external callers.
STAC_URL = WORLDCOVER_STAC_URL

# Landsat band asset keys (common names; identical between C2 L1 and L2 on
# landsatlook). Sourced from sensor_config.yaml -> train_sensor.bands.
SR_BANDS = list(_TRAIN["bands"])                 # [blue, green, red, nir08, swir16, swir22]
# Gecko flies RGB only; this subset is the student / diffusion input.
RGB_BANDS = [b for b in _DEPLOY["bands"] if b in SR_BANDS]  # [red, green, blue]
QA_BAND = "qa_pixel"

# --- L1 radiometry: TOA scaled DN -> TOA reflectance ----------------------
# Collection 2 Level-1 stores quantized DN. OLI reflective bands use FIXED C2
# rescaling (the same for every scene): reflectance' = MULT*DN + ADD, then
# corrected for the sun elevation in the scene metadata:
#     reflectance = (MULT*DN + ADD) / sin(sun_elevation)
# (L2's per-pixel SR_SCALE/SR_OFFSET do NOT apply to L1.) L1 TOA is closer to the
# Gecko's raw-DN radiometry than L2 surface reflectance, which is why we use it.
TOA_REFL_MULT = 2.0e-05
TOA_REFL_ADD = -0.1
SUN_ELEV_PROP = "view:sun_elevation"

# --- Output radiometry: 8-bit to match the deploy sensor ------------------
# Gecko delivers 8-bit (or 10-bit) DN, NOT 16-bit surface reflectance. We store
# the training imagery at the deploy sensor's bit depth so x already lives in the
# student's radiometric domain. SR is mapped reflectance[0, SR_REFLECTANCE_MAX]
# -> DN[0, DN_MAX] (linear, clipped); downstream gain/gamma augmentation bridges
# the rest of the DN gap (see sensor_config.yaml train_sensor notes).
BIT_DEPTH = int(_DEPLOY["bit_depth"])            # 8 -> uint8
DN_MAX = (1 << BIT_DEPTH) - 1                     # 255 for 8-bit
OUTPUT_DTYPE = "uint8" if BIT_DEPTH <= 8 else "uint16"
SR_REFLECTANCE_MAX = 0.30                         # reflectance mapped to full DN range

# --- Crop-mask label: ESA WorldCover 2021 (v200), Planetary Computer ------
WORLDCOVER_COLLECTION = "esa-worldcover"
WORLDCOVER_ASSET = "map"
WORLDCOVER_CROP_CLASS = 40      # WorldCover legend: 40 = Cropland
WORLDCOVER_YEAR = 2021          # 2021 -> v200 ; matches the imagery year below

# --- Imagery selection ----------------------------------------------------
IMAGERY_YEAR = 2021             # pull the single-date scenes from THIS year (== label year)
DEFAULT_MAX_CLOUD = 30.0        # scene-level STAC prefilter (%)
# A chip is kept only if at least this fraction of its pixels are clear-sky land
# (non-fill, non-cloud) in the chosen scene.
MIN_VALID_FRAC = 0.70
MAX_SCENE_TRIES = 16

# --- Off-nadir / scene-edge guard -----------------------------------------
# The WRS-2 footprint is a parallelogram tilted ~8-12 deg off north (orbital,
# not sensor pointing). A chip straddling that edge gets a triangular FILL wedge
# -> an irregular crop. We reject any scene whose footprint does not fully
# contain the chip, and additionally cap residual fill (a tiny resampling sliver
# at the chip border is tolerated, real wedges are not).
MAX_FILL_FRAC = 0.01            # max out-of-footprint fill fraction per chip

# --- Time sampling: 3 dates per location -----------------------------------
# Each location must yield one random clear snapshot per window below.
SAMPLE_WINDOWS = [
    ("2021-01-01", "2021-04-30"),
    ("2021-05-01", "2021-08-31"),
    ("2021-09-01", "2021-12-31"),
]
REQUIRED_DATES_PER_SITE = 3
RANDOM_SEED = 1337              # base seed; per-chip/window seeds derive from it (reproducible)

# Chip geometry (ONE common grid for image AND mask) ------------------
# The deploy sensor defines the output raster shape directly: a 1088 x 2048
# Gecko frame at TARGET_GSD_M. Both x (Landsat) and y (WorldCover) are loaded
# onto that exact geobox, so every image/mask pair is pixel-aligned and already
# matches the onboard product dimensions.
TARGET_GSD_M = float(_DEPLOY["gsd_m"])           # 43 m Gecko grid (the ONE target GSD)
DEPLOY_SHAPE_PX = tuple(int(v) for v in _DEPLOY["resolution_px"])
CHIP_HEIGHT_PX, CHIP_WIDTH_PX = DEPLOY_SHAPE_PX

# Physical footprint of the deployed frame at the target grid.
CHIP_HEIGHT_M = CHIP_HEIGHT_PX * TARGET_GSD_M
CHIP_WIDTH_M = CHIP_WIDTH_PX * TARGET_GSD_M
CHIP_HEIGHT_KM = CHIP_HEIGHT_M / 1000.0
CHIP_WIDTH_KM = CHIP_WIDTH_M / 1000.0
CHIP_FOOTPRINT_KM = max(CHIP_HEIGHT_KM, CHIP_WIDTH_KM)

# Native source GSDs (informational; both are resampled to TARGET_GSD_M on load).
LANDSAT_GSD_M = float(_TRAIN["gsd_m"])           # 30 m -> resampled to 43 m (average)
WORLDCOVER_GSD_M = 10                             # 10 m -> resampled to 43 m (mode)

# Native download grid: Landsat is fetched at its native 30 m FIRST and only then
# resampled to the 43 m Gecko grid (a two-step 30 m -> 43 m, not a one-shot load).
# The 30 m frame is sized (ceil) to fully cover the 1088 x 2048 @ 43 m footprint,
# so after the 30 m -> 43 m resample the output lands exactly on 1088 x 2048:
#     height: 1088 * 43/30 = 1559.47 -> 1560
#     width : 2048 * 43/30 = 2935.47 -> 2936
NATIVE_GSD_M = LANDSAT_GSD_M                      # 30 m native fetch grid
NATIVE_HEIGHT_PX = math.ceil(CHIP_HEIGHT_PX * TARGET_GSD_M / NATIVE_GSD_M)
NATIVE_WIDTH_PX = math.ceil(CHIP_WIDTH_PX * TARGET_GSD_M / NATIVE_GSD_M)
NATIVE_SHAPE_PX = (NATIVE_HEIGHT_PX, NATIVE_WIDTH_PX)   # (1560, 2936)

# Back-compat aliases for code that still expects a single size token.
CHIP_PX = CHIP_HEIGHT_PX
LANDSAT_CHIP_PX = CHIP_HEIGHT_PX
WORLDCOVER_CHIP_PX = CHIP_HEIGHT_PX

# Regions now represent globally dispersed independent sites (no dense local tiling).
MAX_CHIPS_PER_REGION = 1
TOTAL_CHIP_BUDGET = 100         # keep the run bounded while still yielding a large global set
MIN_LOCATIONS_TARGET = 50      # guardrail: default REGIONS must span the globe densely

# Allow partial masks by default to avoid rejecting otherwise usable sites.
REQUIRE_FULL_MASK = False

# Class-balance filters on the mask chip (applied AFTER download of the mask):
#   keep a chip only if MIN_CROP_FRAC <= crop_fraction <= MAX_CROP_FRAC.
# Keep 0.0 floor to include non-crop and sea chips for class-balance.
MIN_CROP_FRAC = 0.0
MAX_CROP_FRAC = 1.0


# --- Sampling regions -----------------------------------------------------
@dataclass
class Region:
    """A globally dispersed agricultural seed location.

    Dates are no longer tied to a per-region green-peak window: each site draws a
    random clear scene from each SAMPLE_WINDOW (whole 2021 year), because location
    and phenological DIVERSITY matter more here than guaranteeing peak greenness.
    Pass windows to override SAMPLE_WINDOWS for a region if ever needed.
    """
    name: str
    center_lon: float
    center_lat: float
    country: str
    windows: Optional[list] = None   # override SAMPLE_WINDOWS: list[(start, end)]


def _build_global_regions():
    """Build globally diverse locations with agriculture-first coverage.

    Strategy:
        - Expand known agricultural hubs with deterministic offsets.
        - Add a world-spanning staggered lattice so samples are not concentrated in
            the same few agricultural corridors.
    - Add explicit sea/coastal negatives for class-balance.
    - Guarantee at least MIN_LOCATIONS_TARGET locations.
    """
    agri_seeds = [
        # Africa
        # ("af_egypt_nile", 30.357, 30.303), ("af_sudan_gezira", 33.300, 14.400),
        # ("af_ethiopia", 38.700, 8.000), ("af_nigeria", 8.520, 12.000),
        # ("af_kenya", 35.700, 0.500), ("af_tanzania", 35.740, -6.170),
        # ("af_safrica", 27.000, -28.500), ("af_zambia", 28.200, -13.500),
        # # Europe
        # ("eu_france", 1.785, 47.446), ("eu_spain", -5.000, 37.500),
        # ("eu_italy", 11.000, 45.000), ("eu_germany", 12.000, 51.300),
        # ("eu_poland", 18.500, 52.000), ("eu_romania", 26.000, 44.300),
        # ("eu_ukraine", 33.212, 48.863), ("eu_hungary", 20.500, 47.000),
        # # Middle East / Central Asia
        # ("me_turkey", 32.380, 37.473), ("me_iran", 48.700, 31.500),
        # ("me_uzbekistan", 71.800, 40.400), ("me_kazakhstan", 66.000, 52.000),
        # # South / East Asia
        # ("as_india_punjab", 75.164, 30.304), ("as_india_ganges", 81.000, 26.500),
        # ("as_india_deccan", 77.000, 17.500), ("as_pakistan", 72.500, 31.000),
        # ("as_china_ncp", 114.922, 34.609), ("as_china_ne", 125.000, 45.700),
        # ("as_china_sichuan", 104.500, 30.700), ("as_thailand", 100.300, 15.000),
        # ("as_vietnam", 105.600, 10.000), ("as_indonesia", 110.500, -7.500),
        # ("as_philippines", 120.800, 15.500), ("as_myanmar", 95.500, 21.500),
        # North America
        # ("na_kansas", -98.528, 38.903), ("na_iowa", -93.500, 42.000),
        # ("na_mississippi", -90.500, 33.500), ("na_california", -120.500, 36.500),
        # ("na_northdakota", -98.000, 47.500), ("na_texas", -101.800, 34.500),
        # ("na_washington", -117.791, 46.026), ("na_saskatchewan", -106.000, 51.500),
        # ("na_mexico_bajio", -101.000, 20.700), ("na_mexico_sinaloa", -107.500, 25.500),
        # # South America
        # ("sa_argentina", -60.716, -36.047), ("sa_brazil_mt", -55.500, -13.000),
        # ("sa_brazil_pr", -52.000, -24.500), ("sa_uruguay", -57.000, -33.500),
        # ("sa_bolivia", -63.000, -17.500), ("sa_colombia", -73.000, 4.000),
        # ("sa_chile", -71.000, -35.000),
        # # Oceania
        ("oc_wa", 118.186, -31.745), ("oc_riverina", 147.500, -34.500),
        # ("oc_nz", 172.000, -43.600),
    ]

    # 3x3 grid of distinct, non-overlapping sites per seed (1.5 deg spacing;
    # an 80 km chip is ~0.72 deg wide, so these never overlap). 52 seeds x 9 = 468
    # agricultural sites, + sea negatives -> ~488 globally dispersed locations.
    offsets = [
        (-1.5, -1.5), (0.0, -1.5), (1.5, -1.5),
        (-1.5,  0.0), (0.0,  0.0), (1.5,  0.0),
        (-1.5,  1.5), (0.0,  1.5), (1.5,  1.5),
    ]

    sea_points = [
        ("sea_001", -150.0, 5.0), ("sea_002", -140.0, -15.0), ("sea_003", -130.0, 25.0),
        ("sea_004", -115.0, -25.0), ("sea_005", -95.0, 15.0), ("sea_006", -75.0, -20.0),
        ("sea_007", -55.0, 30.0), ("sea_008", -35.0, -10.0), ("sea_009", -10.0, -30.0),
        ("sea_010", 15.0, -5.0), ("sea_011", 35.0, -20.0), ("sea_012", 55.0, 10.0),
        ("sea_013", 75.0, -30.0), ("sea_014", 95.0, 0.0), ("sea_015", 115.0, -15.0),
        ("sea_016", 135.0, 15.0), ("sea_017", 155.0, -25.0), ("sea_018", 170.0, 0.0),
        ("sea_019", 145.0, -40.0), ("sea_020", -165.0, -35.0),
    ]

    # A staggered global lattice gives broad world coverage without needing a
    # land mask. The row-wise half-step offset reduces striping and keeps points
    # from landing on exactly the same meridians.
    world_lattice = []
    lattice_lats = [-55.0, -45.0, -35.0, -25.0, -15.0, -5.0, 5.0, 15.0, 25.0, 35.0, 45.0, 55.0]
    lattice_lons = list(range(-180, 180, 20))
    for row_idx, lat in enumerate(lattice_lats):
        lon_shift = 10.0 if row_idx % 2 else 0.0
        for col_idx, lon in enumerate(lattice_lons):
            shifted_lon = ((lon + lon_shift + 180.0) % 360.0) - 180.0
            world_lattice.append(Region(f"grid_{row_idx:02d}_{col_idx:02d}", shifted_lon, lat, "GLB"))

    regions = []
    for base_name, lon, lat in agri_seeds:
        for i, (dlon, dlat) in enumerate(offsets, start=1):
            new_lon = ((lon + dlon + 180.0) % 360.0) - 180.0
            new_lat = max(-70.0, min(70.0, lat + dlat))
            regions.append(Region(f"{base_name}_{i}", new_lon, new_lat, "GLB"))

    regions.extend(world_lattice)

    for name, lon, lat in sea_points:
        regions.append(Region(name, lon, lat, "SEA"))

    return regions


REGIONS = _build_global_regions()


# --- Helpers --------------------------------------------------------------
def search_bbox(center_lon, center_lat, side_km=CHIP_FOOTPRINT_KM, pad=1.6):
    """EPSG:4326 envelope around a region center for the STAC prefilter."""
    half_km = (side_km * pad) / 2.0
    lat_delta = half_km / 111.32
    lon_delta = half_km / (111.32 * math.cos(math.radians(center_lat)))
    return (center_lon - lon_delta, center_lat - lat_delta,
            center_lon + lon_delta, center_lat + lat_delta)


def chips_per_side(*_args, **_kwargs):
    """Backwards-compatible helper: one independent chip per region."""
    return 1
