"""Prepare the crop sites dataset for upload to Kaggle.

Two modes:

    # 1. smoke set: a few sites (~1.5 GB) to prove the Kaggle path end-to-end first
    python kaggle_prep.py --user YOUR_KAGGLE_USERNAME --sites 20 --out data/sites_smoke

    # 2. full set: writes metadata in place, nothing is copied (the 19 GB stays put)
    python kaggle_prep.py --user YOUR_KAGGLE_USERNAME --full

Then upload what it prints:

    kaggle datasets create -p <folder> --dir-mode zip

`--dir-mode zip` matters: the CLI's default (`skip`) silently ignores images/ and
masks/ and you would upload manifest.csv alone. Kaggle unpacks the zips on ingest,
so /kaggle/input/<slug>/ ends up with manifest.csv + images/ + masks/ — the layout
the notebook looks for.

Only manifest rows whose image AND mask exist are carried over, so orphan files on
disk are dropped rather than shipped.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).parent / "Downloader" / "data" / "sites"


def basename(p):
    return p.replace("\\", "/").rstrip("/").split("/")[-1]


def load_rows(src):
    """Manifest rows that resolve to files actually present on disk."""
    rows, seen = [], set()
    for r in csv.DictReader(open(src / "manifest.csv")):
        img = src / "images" / basename(r["image_path"])
        msk = src / "masks" / basename(r["mask_path"])
        if img.name in seen or not (img.exists() and msk.exists()):
            continue
        seen.add(img.name)
        rows.append((r, img, msk))
    return rows


def pick_sites(rows, n):
    """n sites spread across the crop-fraction range.

    Sites are named by region (af_egypt_nile_1, ...), so the first n
    alphabetically would all come from one region — for the Nile seeds that is
    pure desert, crop_frac ~= 0.0001, and the smoke run would train on masks
    that are entirely class 0. Sorting by crop fraction and taking evenly
    spaced sites guarantees the subset spans no-crop to heavy-crop.
    """
    frac = {}
    for r, _, _ in rows:
        frac.setdefault(r["site_id"], float(r["crop_frac"]))
    ordered = sorted(frac, key=lambda s: (frac[s], s))
    if n >= len(ordered):
        return set(ordered), frac
    step = len(ordered) / n
    keep = {ordered[min(int(i * step), len(ordered) - 1)] for i in range(n)}
    return keep, frac


def write_metadata(folder, user, slug, title):
    # Kaggle rejects the upload on either of these, and only says so after you
    # have waited for the CLI to start — check before writing.
    if not 6 <= len(title) <= 50:
        sys.exit(f"title must be 6-50 chars, got {len(title)}: {title!r}")
    if not 5 <= len(slug) <= 50:
        sys.exit(f"slug must be 5-50 chars, got {len(slug)}: {slug!r}")
    meta = {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="your Kaggle username (not your email)")
    p.add_argument("--sites", type=int, default=20, help="number of sites in the smoke set")
    p.add_argument("--out", default="data/sites_smoke", help="smoke-set output folder")
    p.add_argument("--full", action="store_true",
                   help="prepare the FULL set in place (no copying)")
    p.add_argument("--slug", default=None, help="dataset slug (default: derived)")
    args = p.parse_args()

    if not (SRC / "manifest.csv").exists():
        sys.exit(f"no manifest at {SRC}")

    rows = load_rows(SRC)
    sites = sorted({r["site_id"] for r, _, _ in rows})
    print(f"source: {SRC}\n  {len(rows)} usable pairs across {len(sites)} sites")

    if args.full:
        slug = args.slug or "curts-crop-sites"
        meta = write_metadata(SRC, args.user, slug, "CURTS crop sites (Landsat L1 + WorldCover)")
        gb = sum(f.stat().st_size for f in SRC.rglob("*.tif")) / 1e9
        print(f"\nwrote {SRC / 'dataset-metadata.json'} -> {meta['id']}")
        print(f"upload ({gb:.1f} GB, {len(rows)} pairs / {len(sites)} sites):")
        print(f'  kaggle datasets create -p "{SRC}" --dir-mode zip')
        return

    # --- smoke set: N sites spread over crop fraction, copied to a small folder --
    keep, frac = pick_sites(rows, args.sites)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    n, masks_done = 0, set()
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(next(csv.reader(open(SRC / "manifest.csv"))))      # header
        for r, img, msk in rows:
            if r["site_id"] not in keep:
                continue
            shutil.copy2(img, out / "images" / img.name)
            if msk.name not in masks_done:
                shutil.copy2(msk, out / "masks" / msk.name)
                masks_done.add(msk.name)
            w.writerow(r.values())
            n += 1

    slug = args.slug or "curts-crop-sites-smoke"
    meta = write_metadata(out, args.user, slug, "CURTS crop sites - smoke subset")
    gb = sum(f.stat().st_size for f in out.rglob("*.tif")) / 1e9
    kf = sorted(frac[s] for s in keep)
    print(f"\nsmoke set: {n} pairs / {len(keep)} sites -> {out}  ({gb:.1f} GB)")
    print(f"  crop fraction spans {kf[0]:.3f} .. {kf[-1]:.3f} "
          f"({sum(f > 0.05 for f in kf)}/{len(kf)} sites have real cropland)")
    print(f"wrote {out / 'dataset-metadata.json'} -> {meta['id']}")
    print("upload:")
    print(f'  kaggle datasets create -p "{out}" --dir-mode zip')


if __name__ == "__main__":
    main()
