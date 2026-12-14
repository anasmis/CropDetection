# Crop / field dataset downloaders

Three pipelines share this folder:

- **`ftw_dataset.py` — Fields of The World (FTW), ground-truth fields (recommended).**
  Human-drawn field-boundary labels (not weak WorldCover classes), so image and
  mask are co-registered by construction — no cloud/off-nadir/weak-label gating.
  Sentinel-2 R,G,B,NIR at two dates + FTW's shipped `semantic_2class` field mask,
  converted to the project format: **8-bit** chips + binary `{1 field, 0 bg}` masks,
  both resampled to a shared **30 m** grid. Config: `ftw_config.py`. Jump to
  [Fields of The World](#fields-of-the-world-ftw).
- **`sample_sites.py` — non-temporal, multi-site Landsat + WorldCover (legacy weak labels).**
  Single-date 2021 image + WorldCover-2021 crop-mask *pairs*, one sensor-shaped
  Gecko frame per site, maximising the number of independent sites. Image and mask
  are resampled onto **one shared geobox at the 43 m Gecko grid** and written
  **8-bit**, so each pair is pixel-aligned and already in the deploy sensor's
  grid/radiometry. No time series. Config: `dataset_config.py`, which reads
  `../sensor_config.yaml` as the single source of truth for grid/footprint/bit-depth.
  **This is the dataset for the Gecko/STM32H7 crop model.** Jump to [Non-temporal site dataset](#non-temporal-site-dataset).
- **`main.py` — temporal (legacy).** The stacked per-AOI phenology cube described
  below; kept for the NDVI/GMM weak-labelling experiments.

---

## Temporal downloader (main.py)

Downloads analysis-ready Landsat Collection 2 Level-2 surface-reflectance scenes
for crop-mask weak-labelling (NDVI/GMM) and U-Net training. The dataset is
**temporal**: each AOI is a stack of dates on the *exact same* 100 km grid, so
downstream code can read the same pixel window across time.

Coverage is one Moroccan AOI (the **inference target**) plus eight global
winter-cereal breadbaskets for training volume. Everything is kept on the native
30 m Landsat grid to stay resolution-consistent with the downstream ~39 m Gecko
sensor.

## The off-nadir / temporal-alignment problem (and the fix)

Landsat WRS-2 scenes are acquired along a ~98°-inclined orbit, so a scene
footprint is a parallelogram tilted ~8–12° off north (`view:off_nadir` is 0 —
the tilt is orbital, not sensor pointing). Clipping a north-up axis-aligned box
near a scene edge therefore leaves triangular nodata gaps that differ per date,
and different modes produced different extents per date — both break temporal
stacking.

The downloader fixes this by:

1. **Pinning each AOI to a single WRS-2 path/row** — Landsat revisits the
   identical footprint every 16 days, so every date shares the same geometry.
   `stac.pick_path_row` chooses the path/row that surrounds the 100 km box with
   the most margin.
2. **Centering the 100 km box inside the ~185 km footprint** (~42 km margin per
   side) so the tilted edge never clips it → full coverage every date.
3. **Loading every date onto one fixed, anchored `odc.geo` GeoBox**
   (`downloader.target_geobox`), built only from the AOI center → all dates are
   pixel-identical by construction. A per-date coverage check drops any date
   that fills less than `--min-coverage` of the box.

## Install

```bash
pip install -r requirements.txt
```

Data is free and anonymous; anonymous access to the Planetary Computer is
throttled. For higher rate limits, set a free subscription key:

```bash
export PC_SDK_SUBSCRIPTION_KEY=your_key   # optional
```

## Run

```bash
# All 9 AOIs, ~18 dates each across each AOI's own winter-cereal season
python main.py

# One AOI, fewer dates (used for the alignment verification below)
python main.py --aois gharb --scenes-per-aoi 8 -o data/raw_temporal

# Tighten the cloud filter
python main.py --max-cloud 15 -o data/raw_temporal

# Just the 2021 crop-mask label for one AOI (no imagery)
python main.py --aois gharb --crop-mask-only -o data/raw_temporal

# Imagery without the crop mask
python main.py --no-crop-mask -o data/raw_temporal

# Generate crop masks from the seasonal NDVI phenology stack
python crop_mask.py --manifest data/raw_temporal/manifest.csv -o data/masks
```

Re-running resumes: existing tiles are skipped unless `--overwrite` is set.

## AOIs

Defined in `config.py` as `AOIS`. Each has a fixed center (the download grid is
derived from it) and an optional per-AOI season window; southern-hemisphere
sites (Australia, Argentina) use a shifted calendar.

| name | country | season |
|------|---------|--------|
| gharb (Morocco, inference target) | MA | Nov 2025 → Jun 2026 |
| kansas_us | US | Nov 2025 → Jun 2026 |
| ukraine | UA | Nov 2025 → Jun 2026 |
| punjab_in | IN | Nov 2025 → May 2026 |
| france_beauce | FR | Nov 2025 → Jun 2026 |
| turkey_konya | TR | Nov 2025 → Jun 2026 |
| china_ncp | CN | Oct 2025 → Jun 2026 |
| australia_wa | AU | Apr 2025 → Dec 2025 |
| argentina_pampas | AR | May 2025 → Jan 2026 |

## Output

```
data/raw_temporal/
  manifest.csv     # aoi, country, date, cloud_pct, epsg, wrs_path, wrs_row, covered_frac, path
  gharb/
    gharb_cropmask_2021.tif   # static 2021 crop/non-crop label (see below)
    gharb_20251108.tif
    gharb_20251209.tif
    ...
  kansas_us/
    ...
```

### Crop-mask label (2021)

By default each AOI also gets one **static** `<aoi>_cropmask_2021.tif`: a uint8 COG
on the same UTM box as the imagery (30 m by default), from **ESA WorldCover 2021
(v200)** cropland class 40 — pulled from the *same* Planetary Computer catalog as
the Landsat imagery, so no extra credentials or downloads.

| value | meaning |
|-------|---------|
| 1     | cropland |
| 0     | non-crop |
| 255   | nodata (outside any WorldCover tile) |

This is a label, **not** part of the temporal cube (it is a single 2021 raster, not
co-registered per date). WorldCereal's 2021 product was skipped on purpose: it ships
only as multi-GB per-AEZ zips with no per-tile access, whereas WorldCover's cropland
class gives an equivalent binary mask that loads directly here.

Flags: `--no-crop-mask` (skip it), `--crop-mask-only` (label only, no imagery),
`--crop-mask-res 10` (WorldCover native 10 m instead of the default 30 m).

Every GeoTIFF for an AOI is a float32 COG on the same 100 km / 30 m UTM grid
(≈3333×3333 px) with **7 bands**:

| band | name   | content                          |
|------|--------|----------------------------------|
| 1    | blue   | surface reflectance (0-1)        |
| 2    | green  | surface reflectance              |
| 3    | red    | surface reflectance              |
| 4    | nir08  | surface reflectance              |
| 5    | swir16 | surface reflectance              |
| 6    | swir22 | surface reflectance              |
| 7    | valid  | 1 = clear-sky land, 0 = masked   |

Fill/cloud/dilated-cloud/cirrus/shadow/snow pixels are flagged in `valid`; the
reflectance bands hold NaN where the source was fill. Indices (NDVI, MNDWI, NDBI,
NDMI, SAVI) and temporal features are computed in the next stage, not here.

## Crop mask pipeline

`crop_mask.py` treats each AOI as a temporal sequence of Landsat scenes. Because
every date is now on the identical grid, it reads the same pixel window across
time and derives seasonal NDVI phenology features per pixel:

- seasonal NDVI max, min, mean, and amplitude
- early, mid, and late season NDVI means
- mid-season prominence and peak timing

Pixels that pass a conservative NDVI threshold become GMM candidates. The GMM
then separates crop-like phenology from non-crop background and writes a binary
mask per AOI to `data/masks/<aoi>/<aoi>_crop_mask.tif`, with a
`data/masks/summary.csv` report.

## How much data

Defaults give 9 AOIs × up to ~18 cloud-filtered dates. Each AOI is 100 km per
side (≈3333 px), so a single date tiles into ~150 non-overlapping 256×256
patches and the full set into thousands — enough for a first U-Net once the GMM
weak labels are generated. Scale via `--scenes-per-aoi` or by editing `AOIS`.

## Notes

- Reflectance scaling applied: `DN * 0.0000275 - 0.2`.
- Sensors limited to Landsat 8/9 (OLI) for consistency; TM/ETM+ excluded.
- One lowest-cloud day is taken per calendar month to spread samples across the
  phenological cycle rather than clustering on a few clear weeks.
- Each AOI is pinned to one WRS-2 path/row; the `wrs_path`/`wrs_row`/
  `covered_frac` manifest columns let you audit alignment and coverage.

---

## Non-temporal site dataset

`sample_sites.py` builds the dataset actually used for the onboard crop model:
independent **single-date image + crop-mask pairs**, one chip *per season
window*, with no time series (an onboard imager sees one snapshot, not a stack).

`dataset_config.py` reads `../sensor_config.yaml` as the **single source of
truth**: the deploy sensor (Gecko) fixes the target grid (`TARGET_GSD_M = 43 m`),
frame shape (`DEPLOY_SHAPE_PX = [1088, 2048]`) and bit depth (`8-bit`); the train
sensor (Landsat) fixes the bands. **488** globally dispersed seed sites (52
agricultural hubs × a 3×3 offset grid + 20 open-sea negatives) span every
continent. Each site is fetched independently:

- **mask (y):** the co-registered **ESA WorldCover 2021** cropland chip
  (`1` crop / `0` non-crop / `255` nodata), resampled onto the **same geobox as the
  image** with `mode` (majority) resampling — category-safe, so class codes are
  never blended. Kept only if `MIN_CROP_FRAC ≤ crop_fraction ≤ MAX_CROP_FRAC`.
- **image (x):** for **each `SAMPLE_WINDOW`**, one **randomly** chosen Landsat 8/9
  scene whose WRS-2 footprint **fully contains** the chip and leaves **no fill
  wedge** (`fill_frac ≤ MAX_FILL_FRAC`) — so no off-nadir/scene-edge geometry crops
  it irregularly — and that passes `valid_frac ≥ MIN_VALID_FRAC` (cloud/shadow).
  Random, not clearest, so a chip is seen at different phenophases. Loaded onto the
  43 m geobox with `average` resampling, then stretched to 8-bit DN. The pick is
  seeded (`--seed`), so re-runs are reproducible and resume cleanly.

Image and mask share the **2021** reference year and are **byte-for-byte
co-registered** (identical geobox, GSD and shape); the mask is the annual label
shared by every date of a chip. Chips are *not* aligned to one another.

```bash
python sample_sites.py                                  # every region
python sample_sites.py --regions af_egypt_nile_5        # one site
python sample_sites.py --total-budget 700 -o data/sites
python sample_sites.py --allow-partial-mask             # keep partly-masked chips
python sample_sites.py --max-fill-frac 0.0              # zero-tolerance off-nadir wedge
python sample_sites.py --seed 7                          # different random dates
```

Output:

```
data/sites/
  manifest.csv   # site_id, region, country, lon, lat, window, date, cloud_pct, epsg, valid_frac, crop_frac, image_path, mask_path
  images/af_egypt_nile_5_r00c00_20210324.tif  # uint8 COG, [blue,green,red,nir08,swir16,swir22,valid] @43 m
  masks/af_egypt_nile_5_r00c00.tif            # uint8 COG, {1 crop, 0 non-crop, 255 nodata} @43 m (same grid as image)
```

The imagery is 8-bit: SR reflectance is mapped `[0, SR_REFLECTANCE_MAX] → [0,255]`
(the exact `dn_to_reflectance` factor is stored in the GeoTIFF tags). For a
Gecko-matching RGB-only student, take the `RGB_BANDS` (`red,green,blue`) subset;
the extra Landsat bands stay available for the ground-side teacher.

**Scaling ("as many tiles as possible"):** add hubs or offsets in
`_build_global_regions`. Upper bound before filtering: 488 sites × 3 windows ≈
**1,460 pairs** of 1088×2048 chips; each frame tiles into hundreds of 64-px
U-Net patches. The default budget is now `700` kept image+mask pairs, which is a
practical world-spanning run target without changing the underlying cap.

---

## Fields of The World (FTW)

`ftw_dataset.py` is the **recommended** source: [Fields of The World](https://fieldsofthe.world/)
(Kerner Lab) ships **human-labeled field boundaries** — real ground truth, not
WorldCover's weak cropland class — as Sentinel-2 tiles with co-registered masks.
Because the labels are drawn on the imagery, image↔mask alignment, cloud, and
off-nadir are all non-issues here; the script only reshapes FTW into the project
format.

### Install the downloader

```bash
pip install ftw-tools          # optional: provides the `ftw` CLI
```

Everything else (`convert`) uses the packages already in `requirements.txt`.

### 1. Download (large — run when ready)

```bash
python ftw_dataset.py download --countries all -o data
python ftw_dataset.py download --countries france,kenya,vietnam -o data   # subset
```

The command first tries the FTW CLI when it is available, but it now falls back to
crawling the public Source Cooperative tree and downloading the exposed files
directly if the CLI hits the current `checksum.md5` 403. The result is written to
`data/ftw/<country>/` with the same unpacked layout (24 countries across 4
continents; the full set is tens of GB).

### 2. Convert to the training format

```bash
python ftw_dataset.py convert --ftw-root data/ftw -o data/ftw_sites
python ftw_dataset.py convert --ftw-root data/ftw -o data/ftw_sites --countries france
python ftw_dataset.py convert --ftw-root data/ftw -o data/ftw_sites --split train --limit 5   # smoke test
```

For each tile the converter resamples the S2 image (10 m → **30 m**, area-average)
and FTW's shipped `semantic_2class` mask (10 m → 30 m, **majority vote**) onto the
**same geobox**, stretches S2 to **8-bit** (`[0, S2_DN_CLIP=3000] → [0,255]`, the
factor stored in the GeoTIFF tags), and preserves FTW's official train/val/test
split. Both dates of a tile share one mask.

Output (same layout as `sample_sites.py`, so downstream is unchanged):

```
data/ftw_sites/
  manifest.csv   # site_id, country, split, window, aoi_id, epsg, lon, lat, field_frac, valid_frac, image_path, mask_path
  images/<country>_<aoi>_a.tif   # uint8 COG, [red,green,blue,nir,valid] @30 m
  images/<country>_<aoi>_b.tif   # second date, same grid
  masks/<country>_<aoi>.tif      # uint8 COG, {1 field, 0 background, 255 nodata} @30 m (shared by both dates)
```

The 30 m grid matches the Landsat set above, so the two sources interoperate. For
a Gecko-matching RGB student take the `red,green,blue` subset; `nir` stays for the
ground-side teacher. Resample 30 m → 43 m Gecko in pipeline Stage 2.
