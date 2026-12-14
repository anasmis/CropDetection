import json
from pathlib import Path


SOURCE = Path("finetune_prithvi_landsat.ipynb")
TARGET = Path("finetune_prithvi_landsat_100epochs.ipynb")


def lines(text):
    return text.splitlines(keepends=True)


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines(text),
    }


old = json.loads(SOURCE.read_text(encoding="utf-8"))

title = r'''# Prithvi crop segmentation — clean 100-epoch training notebook

This notebook is a fresh, end-to-end rebuild of the existing Prithvi Landsat fine-tuning
workflow. Run the cells from top to bottom. The training cell starts the run immediately and
prints persistent progress from **step 0**, throughout training and validation.

The established experiment is preserved:

- dataset: `manifest.csv` plus uint8 Landsat COG images and `{0, 1, 255}` masks;
- inputs: blue, green, red, and NIR (`B02`–`B05`) by default;
- split: deterministic **site-level** 80/20 split to prevent temporal leakage;
- sampling: crop-balanced replacement sampling, 8,192 tiles per GPU epoch by default;
- augmentation: random tile-origin jitter, 0/90/180/270° rotation, and horizontal flip;
- objective: cross-entropy plus `0.5 × Dice`, ignoring label 255;
- optimization: AdamW, fp16 on GPU, gradient clipping at 1.0;
- schedule: 5% linear warmup then cosine decay, with learning rate limited to at least
  **50% of each base LR**;
- duration: **100 epochs** by default, with `last` and `best` checkpoints and optional resume.

The first epoch is normally slower because image caches, workers, CUDA kernels, and cuDNN are
warming up. The persistent progress display makes that work visible.
'''

run_guide = r'''## Run controls

Defaults are already set for a 100-epoch run. To override a setting, place an assignment such
as `os.environ["FT_RESUME"] = "1"` at the top of the configuration cell before running it.

For a normal fresh Kaggle 2×T4 run, do not change anything. If a prior `last` checkpoint should
continue, set `FT_RESUME=1`. Checkpoints are written after every completed epoch.
'''

config = "".join(old["cells"][2]["source"])
config = config.replace(
    'RESUME = os.environ.get("FT_RESUME", "0") == "1"',
    'RESUME = os.environ.get("FT_RESUME", "0") == "1"\n'
    'PROGRESS_EVERY = max(1, int(os.environ.get("FT_PROGRESS_EVERY", 25)))',
)
config = config.replace(
    'print(f"device {DEVICE} x{max(N_GPU, 1)} | batch {BATCH} | epochs {EPOCHS} | "',
    'assert EPOCHS > 0 and BATCH > 0 and ACCUM_STEPS > 0 and TILES_PER_EPOCH >= BATCH\n'
    'print("=" * 88, flush=True)\n'
    'print("PRITHVI 100-EPOCH TRAINING CONFIGURATION", flush=True)\n'
    'print(f"device {DEVICE} x{max(N_GPU, 1)} | batch {BATCH} | epochs {EPOCHS} | "',
)
config = config.replace(
    'print("run    :", RUN_DIR, "(report reads) |", OUT_DIR, "(training writes)")',
    'print("run    :", RUN_DIR, "(report reads) |", OUT_DIR, "(training writes)", flush=True)\n'
    'print(f"progress heartbeat: every {PROGRESS_EVERY} training batches", flush=True)\n'
    'print("=" * 88, flush=True)',
)

data_index = "".join(old["cells"][6]["source"])
data_index = data_index.replace("from tqdm.auto import tqdm", "from tqdm import tqdm")
data_index = data_index.replace("leave=False", "leave=True, dynamic_ncols=True, file=sys.stdout")

loader = "".join(old["cells"][7]["source"])
loader = loader.replace(
    'print(f"{len(train_dl)} train steps/epoch | {len(val_dl)} val batches | workers {NUM_WORKERS}")',
    'print(f"{len(train_dl)} train batches/epoch | {len(val_dl)} val batches | workers {NUM_WORKERS}", flush=True)\n'
    'print("augmentation: origin jitter ±112 px + random 90° rotation + p=0.5 horizontal flip", flush=True)\n'
    'print("sampling: replacement weights = 0.2 + labeled crop fraction", flush=True)',
)

data_preflight = r'''# Fail fast before constructing the 300M-parameter model.
print("Checking one augmented training batch ...", flush=True)
probe_img, probe_mask = next(iter(train_dl))
assert probe_img.dtype == torch.uint8 and probe_mask.dtype == torch.int64
assert tuple(probe_img.shape[1:]) == (N_BANDS, TILE, TILE)
assert tuple(probe_mask.shape[1:]) == (TILE, TILE)
labels = sorted(int(v) for v in torch.unique(probe_mask))
assert set(labels).issubset({0, 1, IGNORE_INDEX}), labels
print(f"DATA READY | image {tuple(probe_img.shape)} {probe_img.dtype} | "
      f"mask {tuple(probe_mask.shape)} | labels {labels}", flush=True)
del probe_img, probe_mask
'''

scheduler = "".join(old["cells"][10]["source"])
scheduler = scheduler.replace(
    'print(f"{steps_per_epoch} optim steps/epoch, {total_steps} total, {warmup_steps} warmup | "',
    'assert steps_per_epoch > 0 and total_steps == steps_per_epoch * EPOCHS\n'
    'print(f"{steps_per_epoch} optimizer steps/epoch, {total_steps} total, {warmup_steps} warmup | "',
)

model_preflight = r'''# A visible forward-pass check catches shape/device problems before the long run.
print("Running one model forward-pass check (the first CUDA pass can take a little while) ...", flush=True)
probe_img, probe_mask = next(iter(train_dl))
probe_n = min(probe_img.shape[0], max(N_GPU, 1))
with torch.no_grad():
    probe_logits = net(probe_img[:probe_n].to(DEVICE, non_blocking=True))
assert tuple(probe_logits.shape) == (probe_n, NUM_CLASSES, TILE, TILE)
print(f"MODEL READY | logits {tuple(probe_logits.shape)} on {probe_logits.device}", flush=True)
del probe_img, probe_mask, probe_logits
if DEVICE == "cuda":
    torch.cuda.empty_cache()
'''

training_setup = r'''# Training always writes into OUT_DIR, never over a downloaded report-only run.
LAST = OUT_DIR / "prithvi_cropseg_last.pt"
BEST = OUT_DIR / "prithvi_cropseg_best.pt"
HISTORY = OUT_DIR / "history.csv"


def evaluate(epoch):
    net.eval()
    iou_metric.reset()
    total_loss = seen = 0
    bar = tqdm(
        val_dl,
        total=len(val_dl),
        desc=f"epoch {epoch:03d}/{EPOCHS} val  ",
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
        mininterval=0.5,
    )
    with torch.no_grad():
        for batch_idx, (img, mask) in enumerate(bar, 1):
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            logits = net(img)
            loss = seg_loss(logits, mask)
            total_loss += float(loss) * img.size(0)
            seen += img.size(0)
            iou_metric.update(logits.argmax(1), mask)
            bar.set_postfix(loss=f"{total_loss / max(seen, 1):.3f}")
    return total_loss / max(seen, 1), iou_metric.compute().tolist()


def checkpoint_payload(epoch, best):
    return {
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "sched": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best": best,
        "meta": {
            "bands": USE_BANDS,
            "prithvi_bands": USED_PRITHVI_BANDS,
            "band_idx": BAND_IDX,
            "in_chans": N_BANDS,
            "tile": TILE,
            "dn_to_hls": DN_TO_HLS,
            "refl_max": REFL_MAX,
            "mean": BAND_MEAN.tolist(),
            "std": BAND_STD.tolist(),
            "num_classes": NUM_CLASSES,
            "feature_layers": list(FEATURE_LAYERS),
            "freeze_encoder": FREEZE_ENCODER,
            "epochs": EPOCHS,
            "tiles_per_epoch": TILES_PER_EPOCH,
            "warmup_frac": WARMUP_FRAC,
            "min_lr_scale": MIN_LR_SCALE,
        },
    }


def save_ckpt(path, epoch, best):
    # Replace only after torch.save finishes, so an interrupted write cannot corrupt last.pt.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(epoch, best), tmp)
    tmp.replace(path)


start_epoch, best = 1, -1.0
if RESUME:
    assert LAST.exists(), f"FT_RESUME=1 but checkpoint does not exist: {LAST}"
    print(f"Loading resume checkpoint: {LAST}", flush=True)
    ck = torch.load(LAST, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    assert meta.get("bands", USE_BANDS) == USE_BANDS, (
        f"checkpoint bands {meta.get('bands')} do not match current bands {USE_BANDS}"
    )
    model.load_state_dict(ck["model"])
    optim.load_state_dict(ck["optim"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    start_epoch, best = int(ck["epoch"]) + 1, float(ck["best"])
    print(f"RESUMED | completed epoch {ck['epoch']} | next {start_epoch} | best {best:.4f}", flush=True)

if not (RESUME and HISTORY.exists()):
    with open(HISTORY, "w", newline="") as fh:
        csv.writer(fh).writerow([
            "epoch", "train_loss", "train_iou_crop", "val_loss",
            "val_iou_noncrop", "val_iou_crop", "lr", "seconds",
        ])
        fh.flush()

print(f"CHECKPOINTS READY | last={LAST} | best={BEST} | history={HISTORY}", flush=True)
'''

training_run = r'''def run_training():
    global best

    if start_epoch > EPOCHS:
        print(f"Nothing to train: checkpoint is already at epoch {start_epoch - 1}/{EPOCHS}.", flush=True)
        return

    remaining = EPOCHS - start_epoch + 1
    print("=" * 88, flush=True)
    print(f"TRAINING STARTED | epochs {start_epoch}..{EPOCHS} ({remaining} remaining) | "
          f"{len(train_dl)} train batches + {len(val_dl)} val batches per epoch", flush=True)
    print("If the first batch is slow, CUDA/cuDNN and the data pipeline are warming up.", flush=True)
    print("=" * 88, flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        net.train()
        iou_metric.reset()
        epoch_start = time.time()
        total_loss = seen = 0
        optim.zero_grad(set_to_none=True)

        print(f"\n[EPOCH {epoch:03d}/{EPOCHS}] loading first training batch ...", flush=True)
        bar = tqdm(
            train_dl,
            total=len(train_dl),
            desc=f"epoch {epoch:03d}/{EPOCHS} train",
            leave=True,
            dynamic_ncols=True,
            file=sys.stdout,
            mininterval=0.5,
        )

        for step, (img, mask) in enumerate(bar):
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            # Correct scaling also for a final, shorter accumulation group.
            group_start = (step // ACCUM_STEPS) * ACCUM_STEPS
            group_size = min(ACCUM_STEPS, len(train_dl) - group_start)
            logits = net(img)
            raw_loss = seg_loss(logits, mask)
            scaler.scale(raw_loss / group_size).backward()

            update_now = ((step + 1) % ACCUM_STEPS == 0) or (step + 1 == len(train_dl))
            if update_now:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(TRAIN_PARAMS, GRAD_CLIP)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()

            batch_loss = float(raw_loss.detach())
            total_loss += batch_loss * img.size(0)
            seen += img.size(0)
            with torch.no_grad():
                iou_metric.update(logits.argmax(1), mask)

            running_loss = total_loss / max(seen, 1)
            current_lr = sched.get_last_lr()[0]
            bar.set_postfix(loss=f"{running_loss:.3f}", lr=f"{current_lr:.2e}")

            batch_no = step + 1
            if batch_no == 1 or batch_no % PROGRESS_EVERY == 0 or batch_no == len(train_dl):
                tqdm.write(
                    f"[heartbeat] epoch {epoch:03d}/{EPOCHS} | batch {batch_no}/{len(train_dl)} | "
                    f"loss {running_loss:.4f} | lr {current_lr:.3e}",
                    file=sys.stdout,
                )

        train_iou = iou_metric.compute().tolist()
        print(f"[EPOCH {epoch:03d}/{EPOCHS}] training complete; validation starting ...", flush=True)
        val_loss, val_iou = evaluate(epoch)
        seconds = time.time() - epoch_start
        improved = val_iou[1] > best
        if improved:
            best = float(val_iou[1])

        row = [
            epoch,
            f"{total_loss / max(seen, 1):.4f}",
            f"{train_iou[1]:.4f}",
            f"{val_loss:.4f}",
            f"{val_iou[0]:.4f}",
            f"{val_iou[1]:.4f}",
            f"{sched.get_last_lr()[0]:.6e}",
            f"{seconds:.1f}",
        ]
        with open(HISTORY, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
            fh.flush()

        # Save the current best value in both checkpoint types.
        if improved:
            save_ckpt(BEST, epoch, best)
        save_ckpt(LAST, epoch, best)

        print(
            f"EPOCH {epoch:03d}/{EPOCHS} DONE | {seconds:.0f}s | "
            f"train loss {total_loss / max(seen, 1):.4f}, crop IoU {train_iou[1]:.4f} | "
            f"val loss {val_loss:.4f}, crop IoU {val_iou[1]:.4f}, "
            f"non-crop IoU {val_iou[0]:.4f}, mean IoU {(val_iou[0] + val_iou[1]) / 2:.4f} | "
            f"best {best:.4f}{' (NEW)' if improved else ''}",
            flush=True,
        )
        print(f"saved: {LAST.name}" + (f" and {BEST.name}" if improved else ""), flush=True)

    print("=" * 88, flush=True)
    print(f"TRAINING FINISHED | best validation crop IoU {best:.4f} | {BEST}", flush=True)
    print("=" * 88, flush=True)


run_training()
'''

train_markdown = r'''## Train for 100 epochs

Run the next cell once. It prints before requesting the first batch, keeps every train and
validation progress bar, emits a plain-text heartbeat every 25 train batches, appends
`history.csv`, and saves a restart-safe `last` checkpoint after every epoch.
'''

notes = "".join(old["cells"][18]["source"])
notes = notes.replace("| `FT_RESUME` | 0 |", "| `FT_PROGRESS_EVERY` | 25 | plain-text heartbeat interval in train batches |\n| `FT_RESUME` | 0 |")

new_cells = [
    markdown(title),
    code("".join(old["cells"][1]["source"])),
    markdown(run_guide),
    code(config),
    old["cells"][3],
    old["cells"][4],
    old["cells"][5],
    code(data_index),
    code(loader),
    code(data_preflight),
    old["cells"][8],
    old["cells"][9],
    code(scheduler),
    code(model_preflight),
    markdown(train_markdown),
    code(training_setup),
    code(training_run),
]

# Keep the established run-generated report and inference section intact.
new_cells.extend(old["cells"][13:18])
new_cells.append(markdown(notes))

for cell in new_cells:
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []

new = {
    "cells": new_cells,
    "metadata": old.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5,
}
TARGET.write_text(json.dumps(new, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"wrote {TARGET} with {len(new_cells)} clean cells")
