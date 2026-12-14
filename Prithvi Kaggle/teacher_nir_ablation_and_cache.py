"""Evaluate the intact Prithvi teacher, cache BMP maps, then ablate NIR.

This is the inference-side companion to ``finetune_prithvi_landsat.ipynb``.
It deliberately duplicates the notebook's model construction and preprocessing
so the cached maps are produced with the same band order, DN conversion,
normalization, decoder, site split, and 224-pixel tiling.

Run from a Kaggle notebook with ``from teacher_nir_ablation_and_cache import
main; main()``. Each cached grayscale ``.bmp`` contains the teacher's soft crop
probability quantized to 0..255 (not argmax), with one file per image frame.

Run order is intentional:
1. intact teacher inference;
2. save and print every intact model metric;
3. save the intact BMP probability cache;
4. mean-filled NIR ablation inference and BMP outputs.
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SEED = 42
ALL_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
USE_BANDS = ["blue", "green", "red", "nir08"]
NIR_INDEX = USE_BANDS.index("nir08")
VALID_INDEX_ON_DISK = 6
NUM_CLASSES = 2
IGNORE_INDEX = 255
TILE = 224
FEATURE_LAYERS = (5, 11, 17, 23)
DN_TO_HLS = 0.30 / 255.0 * 10000.0


def find_file(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
    for name in names:
        hits = sorted(path for path in root.rglob(name) if path.is_file())
        if hits:
            return hits[0]
    return None


def find_manifest(explicit: Path | None) -> Path:
    if explicit:
        p = explicit / "manifest.csv" if explicit.is_dir() else explicit
        if p.exists():
            return p
        raise FileNotFoundError(f"manifest not found: {p}")
    roots = [Path.cwd(), Path("/kaggle/input"), Path("/kaggle/working")]
    for root in roots:
        if root.exists():
            p = find_file(root, ("manifest.csv",))
            if p:
                return p
    raise FileNotFoundError("Could not find manifest.csv; pass --data-root.")


def find_prithvi_dir(explicit: Path | None) -> Path:
    roots = [x for x in (explicit, Path.cwd(), Path("/kaggle/input"), Path("/kaggle/working")) if x]
    for root in roots:
        if not root.exists():
            continue
        candidates = [root]
        if root.is_dir():
            candidates += [x.parent for x in root.rglob("prithvi_mae.py")]
        for p in candidates:
            if (p / "config.json").exists() and (p / "prithvi_mae.py").exists():
                return p

    # The fine-tuned checkpoint may be attached without the base model's
    # implementation/configuration. Fetch the official base files once into
    # Kaggle's writable working directory so the checkpoint can be rebuilt.
    dest = Path("/kaggle/working/prithvi-eo-2.0-300m")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        repo = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
        for filename in ("config.json", "prithvi_mae.py", "Prithvi_EO_V2_300M.pt"):
            target = dest / filename
            if not target.exists():
                print(f"Downloading Prithvi base file: {filename}", flush=True)
                hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest))
        return dest
    except Exception as exc:
        raise FileNotFoundError(
            "Prithvi base files were not found in the attached inputs and could not "
            "be downloaded. Attach the folder containing config.json, prithvi_mae.py, "
            "and Prithvi_EO_V2_300M.pt, or enable Kaggle Internet."
        ) from exc


def find_checkpoint(explicit: Path | None) -> Path:
    names = ("prithvi_cropseg_best.pt", "prithvi_cropseg_best.zip")

    def is_extracted_torch_archive(root: Path) -> bool:
        return (
            root.is_dir()
            and (root / "data.pkl").is_file()
            and (root / "data").is_dir()
            and (
                (root / "version").is_file()
                or (root / ".format_version").is_file()
            )
        )

    def rebuild_extracted_torch_archive(root: Path) -> Path:
        """Repack a Kaggle-expanded torch.save directory into a loadable PT."""
        writable_root = (
            Path("/kaggle/working")
            if Path("/kaggle/working").is_dir()
            else root.parent
        )
        destination_dir = writable_root / "resolved_checkpoints"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / root.name
        if destination.suffix.lower() not in {".pt", ".pth", ".ckpt", ".zip"}:
            destination = destination.with_suffix(".pt")

        source_files = sorted(path for path in root.rglob("*") if path.is_file())
        archive_prefix = Path(destination.name).stem or "archive"

        def archive_matches_source() -> bool:
            if not destination.is_file() or not zipfile.is_zipfile(destination):
                return False
            try:
                with zipfile.ZipFile(destination) as archive:
                    sizes = {
                        info.filename: info.file_size
                        for info in archive.infolist()
                        if not info.is_dir()
                    }
                expected = {
                    f"{archive_prefix}/{path.relative_to(root).as_posix()}":
                    path.stat().st_size
                    for path in source_files
                }
                return sizes == expected
            except (OSError, zipfile.BadZipFile):
                return False

        if archive_matches_source():
            print(f"reusing rebuilt PyTorch checkpoint: {destination}", flush=True)
            return destination

        temporary = destination.with_suffix(destination.suffix + ".tmp")
        if temporary.exists():
            temporary.unlink()
        print(
            f"Kaggle expanded the PyTorch checkpoint directory; rebuilding "
            f"{len(source_files)} archive members into {destination}",
            flush=True,
        )
        try:
            with zipfile.ZipFile(
                temporary,
                mode="w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as archive:
                for index, source in enumerate(source_files, 1):
                    relative = source.relative_to(root).as_posix()
                    archive.write(source, f"{archive_prefix}/{relative}")
                    if index % 250 == 0 or index == len(source_files):
                        print(
                            f"[checkpoint rebuild] {index}/{len(source_files)} files",
                            flush=True,
                        )
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        if not archive_matches_source():
            raise RuntimeError(
                f"Rebuilt checkpoint archive failed validation: {destination}"
            )
        return destination

    def search_directory(root: Path) -> Path | None:
        if is_extracted_torch_archive(root):
            return rebuild_extracted_torch_archive(root)
        preferred = find_file(root, names)
        if preferred is not None:
            return preferred
        extracted_archives = sorted({
            path.parent
            for path in root.rglob("data.pkl")
            if is_extracted_torch_archive(path.parent)
        })
        if len(extracted_archives) == 1:
            return rebuild_extracted_torch_archive(extracted_archives[0])
        files = sorted(path for path in root.rglob("*") if path.is_file())
        checkpoint_files = [
            path for path in files
            if path.suffix.lower() in {".pt", ".pth", ".ckpt", ".zip"}
            and "prithvi_eo_v2_300m" not in path.name.lower()
        ]
        named = [
            path for path in checkpoint_files
            if "cropseg" in path.name.lower() or "best" in path.name.lower()
        ]
        if len(named) == 1:
            return named[0]
        if len(checkpoint_files) == 1:
            return checkpoint_files[0]
        # Kaggle occasionally wraps a single uploaded artifact in a directory
        # whose own name has the file extension.
        if len(files) == 1:
            return files[0]
        return None

    if explicit:
        explicit = explicit.expanduser()
        if explicit.is_file():
            return explicit
        if explicit.is_dir():
            found = search_directory(explicit)
            if found:
                return found
            contents = [
                str(path.relative_to(explicit))
                for path in sorted(explicit.rglob("*"))
                if path.is_file()
            ][:25]
            raise FileNotFoundError(
                f"{explicit} is a directory, but no unambiguous checkpoint file "
                f"was found inside it. Files found: {contents or '[empty directory]'}"
            )
        raise FileNotFoundError(f"checkpoint path not found: {explicit}")
    for root in (Path("/kaggle/working"), Path("/kaggle/input"), Path.cwd()):
        if root.exists():
            p = search_directory(root)
            if p:
                return p
    raise FileNotFoundError("Could not find best checkpoint; pass --checkpoint.")


def resolve_data_paths(manifest: Path, row: dict[str, str]) -> tuple[Path, Path]:
    """Resolve manifest paths against the attached Kaggle dataset root."""
    def resolve(value: str, subdir: str) -> Path:
        raw = Path(value.replace("\\", "/"))
        candidates = [raw, manifest.parent / subdir / raw.name,
                      manifest.parent / raw.name]
        for p in candidates:
            if p.exists():
                return p
        raise FileNotFoundError(f"Could not resolve {subdir} path from manifest: {value}")
    return resolve(row["image_path"], "images"), resolve(row["mask_path"], "masks")


def make_pairs(manifest: Path) -> list[dict]:
    seen: set[str] = set()
    pairs = []
    with manifest.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            image, mask = resolve_data_paths(manifest, row)
            if image.name in seen or not image.exists() or not mask.exists():
                continue
            seen.add(image.name)
            pairs.append({"site": row["site_id"], "img": image, "mask": mask})
    if not pairs:
        raise RuntimeError("No image/mask pairs resolved from manifest.")
    return pairs


def split_pairs(pairs: list[dict], val_frac: float) -> tuple[list[dict], list[dict]]:
    sites = sorted({p["site"] for p in pairs})
    random.Random(SEED).shuffle(sites)
    target = max(1, round(len(pairs) * val_frac))
    val_sites: set[str] = set()
    count = 0
    for site in sites[:-1]:
        if count >= target:
            break
        val_sites.add(site)
        count += sum(p["site"] == site for p in pairs)
    train = [p for p in pairs if p["site"] not in val_sites]
    val = [p for p in pairs if p["site"] in val_sites]
    return train, val


def read_frame(path: Path) -> np.ndarray:
    import rasterio
    # Disk order is [blue, green, red, nir08, swir16, swir22, valid].
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3, 4, VALID_INDEX_ON_DISK + 1])
    return arr.astype(np.uint8, copy=False)


def read_mask(path: Path) -> np.ndarray:
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1).astype(np.uint8, copy=False)


def origins(size: int, tile: int, stride: int) -> list[int]:
    if size < tile:
        raise ValueError(f"frame dimension {size} is smaller than tile {tile}")
    out = list(range(0, size - tile + 1, stride))
    if out[-1] != size - tile:
        out.append(size - tile)
    return out


def build_model(prithvi_dir: Path, checkpoint_path: Path, device: torch.device) -> nn.Module:
    sys.path.insert(0, str(prithvi_dir))
    from prithvi_mae import PrithviViT

    cfg = json.loads((prithvi_dir / "config.json").read_text())["pretrained_cfg"]
    band_idx = list(range(len(USE_BANDS)))
    stats_mean = torch.tensor([cfg["mean"][i] for i in band_idx], dtype=torch.float32)
    stats_std = torch.tensor([cfg["std"][i] for i in band_idx], dtype=torch.float32)
    encoder = PrithviViT(
        img_size=TILE, patch_size=tuple(cfg["patch_size"]), num_frames=1,
        in_chans=len(USE_BANDS), embed_dim=cfg["embed_dim"], depth=cfg["depth"],
        num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"], coords_encoding=[],
    )
    base = find_file(prithvi_dir, ("Prithvi_EO_V2_300M.pt",))
    if base is None:
        raise FileNotFoundError(f"Prithvi_EO_V2_300M.pt not found in {prithvi_dir}")
    base_sd = torch.load(base, map_location="cpu", weights_only=True)
    enc_sd = {k[len("encoder."):]: v for k, v in base_sd.items()
              if k.startswith("encoder.") and "pos_embed" not in k}
    key = "patch_embed.proj.weight"
    enc_sd[key] = enc_sd[key][:, band_idx].clone()
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    if unexpected or any("pos_embed" not in x for x in missing):
        raise RuntimeError(f"Unexpected Prithvi load result: missing={missing}, unexpected={unexpected}")

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleList([nn.Conv2d(cfg["embed_dim"], 256, 1)
                                       for _ in FEATURE_LAYERS])
            up = []
            for _ in range(4):
                up += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(32, 256), nn.GELU()]
            self.up = nn.Sequential(*up)
            self.head = nn.Conv2d(256, NUM_CLASSES, 1)

        def forward(self, feats):
            x = self.proj[0](feats[0])
            for proj, feat in zip(self.proj[1:], feats[1:]):
                x = x + proj(feat)
            return self.head(self.up(x))

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.decoder = Decoder()
            self.register_buffer("band_mean", stats_mean.view(1, 4, 1, 1))
            self.register_buffer("band_std", stats_std.view(1, 4, 1, 1))

        def _features(self, x):
            e = self.encoder
            gh = x.shape[-2] // e.patch_embed.patch_size[1]
            gw = x.shape[-1] // e.patch_embed.patch_size[2]
            x = x.unsqueeze(2)
            pos = e.interpolate_pos_encoding(x.shape[-3:])
            x = e.patch_embed(x) + pos[:, 1:, :]
            cls = (e.cls_token + pos[:, :1, :]).expand(x.shape[0], -1, -1)
            x = torch.cat((cls, x), dim=1)
            feats = []
            for i, block in enumerate(e.blocks):
                x = block(x)
                if i in FEATURE_LAYERS:
                    f = e.norm(x) if i == len(e.blocks) - 1 else x
                    feats.append(f[:, 1:, :].transpose(1, 2).reshape(f.shape[0], -1, gh, gw))
            return feats

        def forward(self, x_u8):
            h, w = x_u8.shape[-2:]
            # Keep autocast inside forward: DataParallel executes replicas in
            # worker threads, where an outer autocast context is not reliable.
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                 enabled=x_u8.is_cuda):
                x = x_u8.float() * DN_TO_HLS
                x = (x - self.band_mean) / self.band_std
                logits = self.decoder(self._features(x))
            logits = logits.float()
            if logits.shape[-2:] != (h, w):
                logits = F.interpolate(logits, (h, w), mode="bilinear", align_corners=False)
            return logits

    model = Teacher().to(device)
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ck.get("model", ck)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_frame(model: nn.Module, frame: np.ndarray, device: torch.device,
                  tile: int, stride: int, batch_size: int) -> np.ndarray:
    bands = frame[:4].copy()
    h, w = bands.shape[1:]
    ys, xs = origins(h, tile, stride), origins(w, tile, stride)
    coords = [(y, x) for y in ys for x in xs]
    sums = torch.zeros((h, w), dtype=torch.float32)
    hits = torch.zeros((h, w), dtype=torch.float32)
    for start in range(0, len(coords), batch_size):
        block = coords[start:start + batch_size]
        xb = torch.stack([torch.from_numpy(np.ascontiguousarray(bands[:, y:y + tile, x:x + tile]))
                          for y, x in block]).to(device, non_blocking=True)
        prob = model(xb).softmax(1)[:, 1].float().cpu()
        for (y, x), p in zip(block, prob):
            sums[y:y + tile, x:x + tile] += p
            hits[y:y + tile, x:x + tile] += 1
    return (sums / hits.clamp_min(1)).numpy().astype(np.float16)


def save_probability_bmp(path: Path, probability: np.ndarray) -> None:
    """Save a soft probability map as lossless 8-bit grayscale BMP."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("BMP output requires Pillow (`pip install pillow`).") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(np.clip(probability, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(encoded, mode="L").save(path, format="BMP")


def load_probability_map(path: Path) -> np.ndarray:
    """Load the new BMP cache or a legacy NPY probability map."""
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("BMP input requires Pillow (`pip install pillow`).") from exc
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def confusion_counts(
    prob: np.ndarray, mask: np.ndarray, valid: np.ndarray
) -> dict[str, int]:
    keep = valid & (mask != IGNORE_INDEX)
    pred = prob >= 0.5
    actual = mask == 1
    return {
        "tn": int((keep & ~actual & ~pred).sum()),
        "fp": int((keep & ~actual & pred).sum()),
        "fn": int((keep & actual & ~pred).sum()),
        "tp": int((keep & actual & pred).sum()),
    }


def metrics_from_confusion(confusion: dict[str, int]) -> dict:
    tn, fp = confusion["tn"], confusion["fp"]
    fn, tp = confusion["fn"], confusion["tp"]
    div = lambda a, b: float(a / max(b, 1))
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    iou_noncrop = div(tn, tn + fp + fn)
    iou_crop = div(tp, tp + fp + fn)
    return {
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "pixels": tn + fp + fn + tp,
        "accuracy": div(tn + tp, tn + fp + fn + tp),
        "balanced_accuracy": (recall + specificity) / 2,
        "iou_noncrop": iou_noncrop,
        "iou_crop": iou_crop,
        "mean_iou": (iou_noncrop + iou_crop) / 2,
        "precision_crop": precision,
        "recall_crop": recall,
        "specificity_noncrop": specificity,
        "f1_crop": div(2 * tp, 2 * tp + fp + fn),
    }


def metrics(prob: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> dict:
    return metrics_from_confusion(confusion_counts(prob, mask, valid))


def summarize_frame_metrics(frame_results: list[dict]) -> dict:
    totals = {key: 0 for key in ("tn", "fp", "fn", "tp")}
    for result in frame_results:
        for key in totals:
            totals[key] += result["metrics"]["confusion"][key]
    return metrics_from_confusion(totals)


def metric_deltas(candidate: dict, reference: dict) -> dict[str, float]:
    return {
        key: float(candidate[key] - reference[key])
        for key in candidate
        if key not in {"confusion", "pixels"}
    }


def main() -> None:
    # Kaggle notebook configuration. Edit these paths here when the attached
    # dataset/model versions change, then run ``main()`` in a notebook cell.
    data_root = Path("/kaggle/input/datasets/anasaitali/curts-crop-sites")
    prithvi_dir = Path("/kaggle/input/models/anasaitali/prithvi-best-12-epoch/pytorch/default/1")
    checkpoint_input = Path("Prithvi Kaggle/prithvi_cropseg_best.pt")
    output_dir = Path("/kaggle/working/teacher_cache")
    tile = 224
    stride = 112
    batch_size = 16
    val_frac = 0.2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overwrite = False

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    manifest = find_manifest(data_root)
    prithvi_dir = find_prithvi_dir(prithvi_dir)
    checkpoint_path = find_checkpoint(checkpoint_input)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Resolved checkpoint is not a file: {checkpoint_path}"
        )
    print(f"resolved checkpoint file: {checkpoint_path}", flush=True)
    pairs = make_pairs(manifest)
    train, val = split_pairs(pairs, val_frac)
    model = build_model(prithvi_dir, checkpoint_path, device)
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    net: nn.Module = nn.DataParallel(model) if gpu_count > 1 else model
    net.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the checkpoint's exact NIR mean when recorded, otherwise fall back to
    # the normalization mean embedded in the reconstructed teacher.
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_mean = ck.get("meta", {}).get("mean")
    mean_hls = (
        float(checkpoint_mean[NIR_INDEX])
        if checkpoint_mean is not None and len(checkpoint_mean) > NIR_INDEX
        else float(model.band_mean.flatten()[NIR_INDEX].cpu())
    )
    mean_dn = int(np.clip(round(mean_hls / DN_TO_HLS), 0, 255))
    print(f"device={device} | GPUs={max(gpu_count, 1)} | parallel={gpu_count > 1} | "
          f"manifest={manifest} | pairs={len(pairs)} train={len(train)} val={len(val)}")
    print(f"teacher={checkpoint_path} | NIR mean fill DN={mean_dn} | output={output_dir}")

    # Stage 1: run the intact teacher first and create the BMP soft-map cache.
    intact_results = {}
    cache_rows = []
    for split_name, split_pairs_list in (("train", train), ("val", val)):
        frame_results = []
        split_dir = output_dir / split_name
        split_dir.mkdir(exist_ok=True)
        for i, pair in enumerate(split_pairs_list, 1):
            out = split_dir / f"{pair['img'].stem}.bmp"
            frame = read_frame(pair["img"])
            mask = read_mask(pair["mask"])
            if out.exists() and not overwrite:
                prob = load_probability_map(out)
                print(f"[intact] exists {split_name} {i}/{len(split_pairs_list)} "
                      f"{out.name}", flush=True)
            else:
                prob = predict_frame(net, frame, device, tile, stride, batch_size)
                save_probability_bmp(out, prob)
                print(f"[intact] {split_name} {i}/{len(split_pairs_list)} "
                      f"{out.name}", flush=True)
            frame_results.append({
                "site": pair["site"],
                "image": str(pair["img"]),
                "probability_map": str(out),
                "metrics": metrics(prob, mask, frame[4] > 0),
            })
            cache_rows.append({"split": split_name, "site": pair["site"],
                               "image": str(pair["img"]), "mask": str(pair["mask"]),
                               "probability_map": str(out), "format": "BMP",
                               "dtype": "uint8", "probability_scale": "pixel / 255",
                               "shape": list(prob.shape)})
        intact_results[split_name] = {
            "aggregate": summarize_frame_metrics(frame_results),
            "per_frame": frame_results,
        }

    intact_payload = {
        "stage": "intact_teacher",
        "checkpoint": str(checkpoint_path),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "bands": USE_BANDS,
        "threshold": 0.5,
        "train_pairs": len(train),
        "val_pairs": len(val),
        "splits": intact_results,
    }
    intact_metrics_path = output_dir / "intact_model_metrics.json"
    intact_metrics_path.write_text(json.dumps(intact_payload, indent=2))
    print("\n=== INTACT TEACHER: ALL AGGREGATE MODEL METRICS ===", flush=True)
    print(json.dumps(
        {split: result["aggregate"] for split, result in intact_results.items()},
        indent=2,
    ), flush=True)
    print(f"Saved intact metrics (including every frame): {intact_metrics_path}",
          flush=True)

    cache_manifest_path = output_dir / "cache_manifest.json"
    cache_manifest_path.write_text(json.dumps({
        "seed": SEED, "source_manifest": str(manifest), "checkpoint": str(checkpoint_path),
        "bands": USE_BANDS, "probability": "crop class softmax probability",
        "cache_format": "8-bit grayscale BMP", "probability_scale": "pixel / 255",
        "tile": tile, "stride": stride, "val_frac": val_frac,
        "mean_fill_dn": mean_dn, "entries": cache_rows,
    }, indent=2))
    print(f"Saved intact BMP cache manifest: {cache_manifest_path}", flush=True)

    # Stage 2: the sole ablation is NIR filled with its training mean. This
    # removes NIR information without introducing an out-of-distribution value.
    mean_results = {}
    ablation_root = output_dir / "ablation" / "mean_filled_nir"
    for split_name, split_pairs_list in (("train", train), ("val", val)):
        frame_results = []
        split_dir = ablation_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for i, pair in enumerate(split_pairs_list, 1):
            out = split_dir / f"{pair['img'].stem}.bmp"
            frame = read_frame(pair["img"])
            mask = read_mask(pair["mask"])
            if out.exists() and not overwrite:
                prob = load_probability_map(out)
                print(f"[mean-ablation] exists {split_name} "
                      f"{i}/{len(split_pairs_list)} {out.name}", flush=True)
            else:
                ablated_frame = frame.copy()
                ablated_frame[NIR_INDEX] = mean_dn
                prob = predict_frame(net, ablated_frame, device, tile, stride,
                                     batch_size)
                save_probability_bmp(out, prob)
                print(f"[mean-ablation] {split_name} {i}/{len(split_pairs_list)} "
                      f"{out.name}", flush=True)
            frame_results.append({
                "site": pair["site"],
                "image": str(pair["img"]),
                "probability_map": str(out),
                "metrics": metrics(prob, mask, frame[4] > 0),
            })
        mean_results[split_name] = {
            "aggregate": summarize_frame_metrics(frame_results),
            "delta_from_intact": metric_deltas(
                summarize_frame_metrics(frame_results),
                intact_results[split_name]["aggregate"],
            ),
            "per_frame": frame_results,
        }

    ablation_payload = {
        "checkpoint": str(checkpoint_path),
        "threshold": 0.5,
        "ablation": "mean_filled_nir",
        "mean_fill_dn": mean_dn,
        "map_format": "8-bit grayscale BMP",
        "intact_metrics_file": str(intact_metrics_path),
        "splits": mean_results,
    }
    ablation_metrics_path = output_dir / "nir_ablation_metrics.json"
    ablation_metrics_path.write_text(json.dumps(ablation_payload, indent=2))
    print("\n=== MEAN-FILLED NIR ABLATION: ALL AGGREGATE METRICS ===", flush=True)
    print(json.dumps({
        split: {
            "aggregate": result["aggregate"],
            "delta_from_intact": result["delta_from_intact"],
        }
        for split, result in mean_results.items()
    }, indent=2), flush=True)
    print(f"Saved ablation metrics (including every frame): "
          f"{ablation_metrics_path}", flush=True)


if __name__ == "__main__":
    main()
