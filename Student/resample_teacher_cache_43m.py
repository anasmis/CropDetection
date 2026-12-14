"""Precompute Prithvi teacher probabilities on the student's 43 m grid.

Run this once before ``02_distill_43m_cached_teacher.ipynb``.  The operation is
resumable and intentionally single-process so peak host memory stays bounded.
Only train/validation maps are generated because the locked test evaluation
does not use teacher probabilities.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import Resampling, reproject
from tqdm import tqdm


@dataclass(frozen=True)
class Job:
    split: str
    stem: str
    teacher_source: Path
    original_30m: Path
    student_43m: Path
    destination: Path


def find_project_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "data" / "student_43m" / "manifest.csv").is_file():
            raise FileNotFoundError(f"No student manifest under project root: {root}")
        return root
    candidates = (Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[1])
    for candidate in candidates:
        if (candidate / "data" / "student_43m" / "manifest.csv").is_file():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate data/student_43m/manifest.csv")


def resolve_manifest_path(manifest: Path, value: str, subdir: str, root: Path) -> Path:
    raw = Path(value.replace("\\", "/"))
    candidates = (
        raw,
        root / raw,
        manifest.parent / raw,
        manifest.parent / subdir / raw.name,
        manifest.parent / raw.name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve {value!r} from {manifest}")


def find_teacher_map(source_root: Path, stem: str) -> Path:
    matches = [
        path
        for split in ("train", "val")
        for suffix in (".bmp", ".npy")
        if (path := source_root / split / f"{stem}{suffix}").is_file()
    ]
    if not matches:
        raise FileNotFoundError(f"No cached 30 m teacher probability for {stem}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple cached teacher maps found for {stem}: {matches}")
    return matches[0].resolve()


def build_jobs(
    root: Path,
    source_root: Path,
    original_root: Path,
    student_root: Path,
    output_root: Path,
    splits: set[str],
) -> list[Job]:
    manifest = student_root / "manifest.csv"
    jobs: list[Job] = []
    seen: set[str] = set()
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            split = row.get("split", "").strip().lower()
            if split not in splits:
                continue
            student = resolve_manifest_path(manifest, row["image_path"], "images", root)
            if student.name in seen:
                continue
            seen.add(student.name)
            stem = student.stem
            original = (original_root / f"{stem}.tif").resolve()
            if not original.is_file():
                raise FileNotFoundError(f"Original 30 m raster missing: {original}")
            jobs.append(
                Job(
                    split=split,
                    stem=stem,
                    teacher_source=find_teacher_map(source_root, stem),
                    original_30m=original,
                    student_43m=student,
                    destination=(output_root / split / f"{stem}.bmp").resolve(),
                )
            )
    if not jobs:
        raise RuntimeError(f"No manifest rows found for splits {sorted(splits)}")
    return jobs


def load_probability(path: Path) -> tuple[np.ndarray, float]:
    if path.suffix.lower() == ".bmp":
        with Image.open(path) as image:
            return np.array(image.convert("L"), dtype=np.uint8, copy=True), 255.0
    probability = np.load(path, mmap_mode="r")
    return np.asarray(probability, dtype=np.float32), 1.0


def output_metadata(job: Job) -> dict[str, object]:
    with rasterio.open(job.student_43m) as target, Image.open(job.destination) as cached:
        if cached.size != (target.width, target.height):
            raise ValueError(
                f"Wrong aligned-cache size for {job.stem}: {cached.size} != "
                f"{(target.width, target.height)}"
            )
        return {
            "split": job.split,
            "stem": job.stem,
            "teacher_source": str(job.teacher_source),
            "output": str(job.destination),
            "shape": [target.height, target.width],
            "crs": target.crs.to_string() if target.crs else None,
            "transform": list(target.transform),
        }


def resample_job(job: Job, overwrite: bool) -> tuple[str, dict[str, object]]:
    if job.destination.is_file() and not overwrite:
        return "verified", output_metadata(job)

    probability, probability_scale = load_probability(job.teacher_source)
    with rasterio.open(job.original_30m) as source, rasterio.open(job.student_43m) as target:
        if probability.shape != source.shape:
            raise ValueError(
                f"{job.teacher_source}: probability shape {probability.shape} "
                f"does not match 30 m raster {source.shape}"
            )
        if source.crs is None or target.crs is None:
            raise ValueError(f"Missing CRS for {job.stem}")
        aligned = np.empty(target.shape, dtype=np.float32)
        reproject(
            probability,
            aligned,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target.transform,
            dst_crs=target.crs,
            src_nodata=None,
            dst_nodata=None,
            resampling=Resampling.bilinear,
        )
    aligned /= probability_scale
    encoded = np.rint(np.clip(aligned, 0.0, 1.0) * 255.0).astype(np.uint8)
    job.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = job.destination.with_name(f"{job.destination.name}.tmp")
    Image.fromarray(encoded, mode="L").save(temporary, format="BMP")
    os.replace(temporary, job.destination)
    del probability, aligned, encoded
    return "written", output_metadata(job)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--source-cache", type=Path, default=None)
    parser.add_argument("--original-root", type=Path, default=None)
    parser.add_argument("--student-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Process only N maps for a smoke test")
    parser.add_argument("--gdal-cache-mb", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root(args.project_root)
    source_root = (args.source_cache or root / "Prithvi Kaggle" / "teacher_cache").resolve()
    original_root = (args.original_root or root / "data" / "sites" / "images").resolve()
    student_root = (args.student_root or root / "data" / "student_43m").resolve()
    output_root = (args.output_root or root / "data" / "teacher_cache_43m").resolve()
    jobs = build_jobs(
        root, source_root, original_root, student_root, output_root, set(args.splits)
    )
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        jobs = jobs[: args.limit]

    records: list[dict[str, object]] = []
    counts = {"written": 0, "verified": 0}
    with rasterio.Env(GDAL_CACHEMAX=args.gdal_cache_mb):
        for index, job in enumerate(tqdm(jobs, desc="Teacher cache 30 m -> 43 m", unit="map"), 1):
            if args.verify_only and not job.destination.is_file():
                raise FileNotFoundError(f"Aligned teacher map missing: {job.destination}")
            status, metadata = (
                ("verified", output_metadata(job))
                if args.verify_only
                else resample_job(job, args.overwrite)
            )
            counts[status] += 1
            records.append(metadata)
            if index % 64 == 0:
                gc.collect()

    manifest = {
        "version": 1,
        "resampling": "bilinear",
        "probability_encoding": "uint8 BMP; probability = pixel / 255",
        "source_cache": str(source_root),
        "student_root": str(student_root),
        "splits": sorted(set(args.splits)),
        "counts": counts,
        "entries": records,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "alignment_manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    print(f"Complete: {counts}; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
