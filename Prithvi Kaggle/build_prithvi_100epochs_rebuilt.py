"""Build the clean 100-epoch Prithvi fine-tuning notebook from the original."""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "prithvi-finetune.ipynb"
TARGET = HERE / "prithvi-finetune-100epochs-rebuilt.ipynb"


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


original = json.loads(SOURCE.read_text(encoding="utf-8"))

title = '''# Prithvi crop segmentation — rebuilt 100-epoch training

This is a clean, end-to-end rebuild of `prithvi-finetune.ipynb`. Run it from top to bottom.
The long-running stages print before they begin, training displays every batch, and each epoch
ends with persistent metrics plus restart-safe checkpoints.

The established experiment is preserved:

- dataset: `manifest.csv`, uint8 Landsat COGs, and `{0, 1, 255}` masks;
- default inputs: blue, green, red, NIR (`B02`–`B05`);
- deterministic site-level 80/10/10 train/validation/test split;
- crop-balanced replacement sampling with 8,192 tiles per epoch on GPU;
- the same augmentation pipeline: random origin jitter, 90° rotations, horizontal flip;
- Prithvi-EO-2.0-300M encoder and the same multi-level convolutional decoder;
- CE + `0.5 × Dice`, AdamW, fp16, gradient clipping at 1.0;
- 5% linear warmup followed by cosine decay, limited to a 50% LR floor;
- **100 epochs**, `last` and `best` checkpoints, CSV history, and optional resume.

The only removed cell is the unrelated ZIP reconstruction snippet from the original notebook.
'''

controls_md = '''## 1. Environment and run controls

The defaults below start a new 100-epoch run. Set `FT_RESUME=1` before running the
configuration cell only when continuing from `prithvi_cropseg_last.pt`.

For a quick local smoke run, override `FT_EPOCHS`, `FT_TILES`, `FT_BATCH`, and optionally
`FT_FREEZE` before the configuration cell. The committed defaults remain the full run.
'''

config = "".join(original["cells"][2]["source"])

old_locator = '''LOCAL_DATA_CANDIDATES = ["data/sites", "Downloader/data/sites", "../Downloader/data/sites"]

def _find_manifest():
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").glob("**/manifest.csv"))
        if hits:
            return hits[0]
    for c in LOCAL_DATA_CANDIDATES:
        p = Path.cwd() / c / "manifest.csv"
        if p.exists():
            return p
    return None
'''
new_locator = '''LOCAL_DATA_CANDIDATES = ("data/sites", "Downloader/data/sites", "Prithvi Kaggle/data/sites")

def _local_search_roots():
    cwd = Path.cwd().resolve()
    return [cwd, *list(cwd.parents)[:3]]

def _find_manifest():
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").glob("**/manifest.csv"))
        if hits:
            return hits[0]
    for root in _local_search_roots():
        for rel in LOCAL_DATA_CANDIDATES:
            candidate = root / rel / "manifest.csv"
            if candidate.exists():
                return candidate
    return None
'''
assert old_locator in config
config = config.replace(old_locator, new_locator)

old_model_locator = '''def _find_prithvi():
    cands = [Path.cwd() / "prithvi-eo-2.0-300m"]
    if ON_KAGGLE:
        cands += [p.parent for p in Path("/kaggle/input").glob("**/Prithvi_EO_V2_300M.pt")]
'''
new_model_locator = '''def _find_prithvi():
    cands = [root / "prithvi-eo-2.0-300m" for root in _local_search_roots()]
    if ON_KAGGLE:
        cands += [p.parent for p in Path("/kaggle/input").glob("**/Prithvi_EO_V2_300M.pt")]
'''
assert old_model_locator in config
config = config.replace(old_model_locator, new_model_locator)

resume_line = 'RESUME = os.environ.get("FT_RESUME", "0") == "1"'
assert resume_line in config
config = config.replace(
    resume_line,
    resume_line + '\nPROGRESS_EVERY = max(1, int(os.environ.get("FT_PROGRESS_EVERY", 25)))',
)
config = config.replace("VAL_FRAC = 0.2", "HOLDOUT_FRAC = 0.2  # split equally into validation and test")

first_print = 'print(f"device {DEVICE} x{max(N_GPU, 1)} | batch {BATCH} | epochs {EPOCHS} | "'
assert first_print in config
config = config.replace(
    first_print,
    'assert EPOCHS > 0 and BATCH > 0 and ACCUM_STEPS > 0 and TILES_PER_EPOCH >= BATCH\n'
    'print("=" * 92, flush=True)\n'
    'print("PRITHVI TRAINING CONFIGURATION", flush=True)\n'
    + first_print,
)
config = config.replace(
    'print("prithvi:", PRITHVI_DIR)',
    'print("prithvi:", PRITHVI_DIR, flush=True)\n'
    'print(f"progress heartbeat: every {PROGRESS_EVERY} train batches", flush=True)\n'
    'print("=" * 92, flush=True)',
)

radiometry_md = original["cells"][3]
radiometry_code = original["cells"][4]
data_md_text = "".join(original["cells"][5]["source"])
data_md_text = data_md_text.replace(
    "**Split by site**, not by manifest row: each site has up to 3 dates sharing one mask; a\n"
    "  row split would put the same fields in train *and* val.",
    "**Split by site**, not by manifest row: 80% train, 10% validation, and 10% test.\n"
    "  Validation selects the best epoch; test stays untouched until final evaluation.",
)
data_md = markdown(data_md_text)

data_index = "".join(original["cells"][6]["source"])
old_split = '''# --- split by SITE (all dates of a site share one mask -> must stay together) --
sites = sorted({p["site"] for p in pairs})
random.Random(SEED).shuffle(sites)
val_sites, count = set(), 0
target = max(1, round(len(pairs) * VAL_FRAC))
for s in sites[:-1]:                        # always leave >=1 site for train
    if count >= target:
        break
    val_sites.add(s)
    count += sum(p["site"] == s for p in pairs)
train_pairs = [p for p in pairs if p["site"] not in val_sites]
val_pairs = [p for p in pairs if p["site"] in val_sites]
print(f"train {len(train_pairs)} pairs / {len(train_pairs and {p['site'] for p in train_pairs})} sites | "
      f"val {len(val_pairs)} pairs / {len(val_sites)} sites")
'''
new_split = '''# --- 80/10/10 split by SITE (all dates for a site stay together) ---------------
sites = sorted({p["site"] for p in pairs})
random.Random(SEED).shuffle(sites)
heldout_sites, heldout_count = [], 0
holdout_target = max(2, round(len(pairs) * HOLDOUT_FRAC))
for site in sites[:-1]:                     # always leave at least one training site
    if heldout_count >= holdout_target:
        break
    heldout_sites.append(site)
    heldout_count += sum(p["site"] == site for p in pairs)
assert len(heldout_sites) >= 2, "need at least two held-out sites for validation and test"

# The site order is already deterministically shuffled. Greedily put roughly half of
# the held-out image pairs in validation; the rest form the untouched test split.
val_sites, val_pair_count = set(), 0
half_heldout = heldout_count / 2
for site in heldout_sites[:-1]:             # always leave at least one test site
    if val_pair_count >= half_heldout:
        break
    val_sites.add(site)
    val_pair_count += sum(p["site"] == site for p in pairs)
test_sites = set(heldout_sites) - val_sites
heldout_set = set(heldout_sites)

train_pairs = [p for p in pairs if p["site"] not in heldout_set]
val_pairs = [p for p in pairs if p["site"] in val_sites]
test_pairs = [p for p in pairs if p["site"] in test_sites]
assert train_pairs and val_pairs and test_pairs
print(f"train {len(train_pairs)} pairs / {len({p['site'] for p in train_pairs})} sites | "
      f"val {len(val_pairs)} pairs / {len(val_sites)} sites | "
      f"test {len(test_pairs)} pairs / {len(test_sites)} sites")
'''
assert old_split in data_index
data_index = data_index.replace(old_split, new_split)

old_tile_build = '''train_tiles = build_tile_index(train_pairs, MIN_LABELED_TRAIN)
val_tiles = build_tile_index(val_pairs, MIN_LABELED_VAL)
assert train_tiles and val_tiles, "no usable tiles — check valid/mask coverage"
tcf = float(np.mean([t[4] for t in train_tiles]))
print(f"{len(train_tiles)} train tiles / {len(val_tiles)} val tiles | "
      f"mean crop fraction (train) {tcf:.3f}")
'''
new_tile_build = '''train_tiles = build_tile_index(train_pairs, MIN_LABELED_TRAIN)
val_tiles = build_tile_index(val_pairs, MIN_LABELED_VAL)
test_tiles = build_tile_index(test_pairs, MIN_LABELED_VAL)
assert train_tiles and val_tiles and test_tiles, "no usable tiles — check valid/mask coverage"
tcf = float(np.mean([t[4] for t in train_tiles]))
print(f"{len(train_tiles)} train tiles / {len(val_tiles)} val tiles / "
      f"{len(test_tiles)} test tiles | mean crop fraction (train) {tcf:.3f}")
'''
old_tile_build = old_tile_build.rstrip()
new_tile_build = new_tile_build.rstrip()
assert old_tile_build in data_index
data_index = data_index.replace(old_tile_build, new_tile_build)
data_index = data_index.replace("from tqdm.auto import tqdm", "from tqdm.auto import tqdm")
data_index = data_index.replace('desc="masks", leave=False', 'desc="cache masks", leave=True')
data_index = data_index.replace('desc="images", leave=False', 'desc="cache images", leave=True')
data_index = data_index.replace('desc="tile stats", leave=False', 'desc="index tile stats", leave=True')
data_index = data_index.replace(
    'print(f"caching {len(READ_IDX)}/{src.count} bands -> {est_gb:.1f} GB | preload={PRELOAD}")',
    'print(f"caching {len(READ_IDX)}/{src.count} bands -> {est_gb:.1f} GB | preload={PRELOAD}", flush=True)\n'
    'print("Building caches and tile indexes now; progress appears below.", flush=True)',
)

loader = "".join(original["cells"][7]["source"])
loader = loader.replace(
    '''val_dl = DataLoader(TileDataset(val_pairs, val_tiles, augment=False),
                    batch_size=VAL_BATCH, shuffle=False, **dl_kw)
''',
    '''val_dl = DataLoader(TileDataset(val_pairs, val_tiles, augment=False),
                    batch_size=VAL_BATCH, shuffle=False, **dl_kw)
test_dl = DataLoader(TileDataset(test_pairs, test_tiles, augment=False),
                     batch_size=VAL_BATCH, shuffle=False, **dl_kw)
''',
)
loader = loader.replace(
    'print(f"{len(train_dl)} train steps/epoch | {len(val_dl)} val batches | workers {NUM_WORKERS}")',
    'print(f"{len(train_dl)} train batches/epoch | {len(val_dl)} val batches/epoch | "\n'
    '      f"{len(test_dl)} test batches once after training | workers {NUM_WORKERS}", flush=True)\n'
    'print("augmentation: origin jitter ±112 px, random 0/90/180/270° rotation, p=0.5 horizontal flip", flush=True)\n'
    'print("sampling: replacement weight = 0.2 + labeled crop fraction", flush=True)',
)

data_preflight = '''# Fail fast on data problems before constructing the 300M-parameter model.
print("DATA PREFLIGHT | requesting one augmented training batch ...", flush=True)
probe_img, probe_mask = next(iter(train_dl))
assert probe_img.dtype == torch.uint8, probe_img.dtype
assert probe_mask.dtype == torch.int64, probe_mask.dtype
assert tuple(probe_img.shape[1:]) == (N_BANDS, TILE, TILE), probe_img.shape
assert tuple(probe_mask.shape[1:]) == (TILE, TILE), probe_mask.shape
probe_labels = sorted(int(v) for v in torch.unique(probe_mask))
assert set(probe_labels).issubset({0, 1, IGNORE_INDEX}), probe_labels
print(f"DATA READY | images {tuple(probe_img.shape)} {probe_img.dtype} | "
      f"masks {tuple(probe_mask.shape)} | labels {probe_labels}", flush=True)
del probe_img, probe_mask
'''

model_md = original["cells"][8]
model_code = original["cells"][9]

optim_code = "".join(original["cells"][10]["source"])
optim_code = optim_code.replace(
    'print(f"{steps_per_epoch} optim steps/epoch, {total_steps} total, {warmup_steps} warmup | "',
    'assert total_steps == steps_per_epoch * EPOCHS\n'
    'print(f"{steps_per_epoch} optimizer steps/epoch, {total_steps} total, {warmup_steps} warmup | "',
)

model_preflight = '''# Make the first CUDA/model work visible before entering the 100-epoch loop.
print("MODEL PREFLIGHT | requesting a batch and running one forward pass ...", flush=True)
probe_img, probe_mask = next(iter(train_dl))
probe_n = min(probe_img.shape[0], max(N_GPU, 1))
with torch.no_grad():
    probe_logits = net(probe_img[:probe_n].to(DEVICE, non_blocking=True))
assert tuple(probe_logits.shape) == (probe_n, NUM_CLASSES, TILE, TILE), probe_logits.shape
probe_loss = float(seg_loss(probe_logits, probe_mask[:probe_n].to(DEVICE)))
print(f"MODEL READY | logits {tuple(probe_logits.shape)} on {probe_logits.device} | "
      f"preflight loss {probe_loss:.4f}", flush=True)
del probe_img, probe_mask, probe_logits
if DEVICE == "cuda":
    torch.cuda.empty_cache()
'''

train_md = '''## 5. Train for 100 epochs

Run the next two cells. The setup cell prepares checkpoint/resume state. The run cell prints
`TRAINING STARTED` before touching the loader, keeps train and validation progress visible,
emits a plain-text heartbeat every 25 batches, and announces slow checkpoint writes.

Only the validation split runs each epoch. The test split is reserved for the final metrics
cell after the best validation checkpoint has been selected.

`prithvi_cropseg_last.pt` is replaced safely after every epoch. Set `FT_RESUME=1` and rerun
from the top to continue after an interrupted Kaggle session.
'''

training_setup = '''LAST = OUT_DIR / "prithvi_cropseg_last.pt"
BEST = OUT_DIR / "prithvi_cropseg_best.pt"
HISTORY = OUT_DIR / "history.csv"


def evaluate(epoch):
    net.eval()
    iou_metric.reset()
    total_loss = seen = 0
    print(f"[EPOCH {epoch:03d}/{EPOCHS}] validation loader starting ...", flush=True)
    bar = tqdm(val_dl, total=len(val_dl), desc=f"epoch {epoch:03d}/{EPOCHS} val  ",
               leave=True, dynamic_ncols=True, mininterval=0.5)
    with torch.no_grad():
        for img, mask in bar:
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            logits = net(img)
            loss = seg_loss(logits, mask)
            total_loss += float(loss) * img.size(0)
            seen += img.size(0)
            iou_metric.update(logits.argmax(1), mask)
            bar.set_postfix(loss=f"{total_loss / max(seen, 1):.4f}")
    return total_loss / max(seen, 1), iou_metric.compute().tolist()


def checkpoint_payload(epoch, best_value):
    return {
        "model": model.state_dict(), "optim": optim.state_dict(),
        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
        "epoch": epoch, "best": best_value,
        "meta": {
            "bands": USE_BANDS, "prithvi_bands": USED_PRITHVI_BANDS,
            "band_idx": BAND_IDX, "in_chans": N_BANDS, "tile": TILE,
            "dn_to_hls": DN_TO_HLS, "refl_max": REFL_MAX,
            "mean": BAND_MEAN.tolist(), "std": BAND_STD.tolist(),
            "num_classes": NUM_CLASSES, "feature_layers": list(FEATURE_LAYERS),
            "freeze_encoder": FREEZE_ENCODER, "epochs": EPOCHS,
            "tiles_per_epoch": TILES_PER_EPOCH, "warmup_frac": WARMUP_FRAC,
            "min_lr_scale": MIN_LR_SCALE,
        },
    }


def save_ckpt(path, epoch, best_value):
    # Atomic replacement prevents a partial save from destroying the prior checkpoint.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(epoch, best_value), tmp)
    tmp.replace(path)


start_epoch, best = 1, -1.0
if RESUME:
    assert LAST.exists(), f"FT_RESUME=1 but no checkpoint exists: {LAST}"
    print(f"RESUME | loading {LAST} ...", flush=True)
    ck = torch.load(LAST, map_location="cpu", weights_only=False)
    ck_meta = ck.get("meta", {})
    assert ck_meta.get("bands", USE_BANDS) == USE_BANDS, (
        f"checkpoint bands {ck_meta.get('bands')} != configured bands {USE_BANDS}"
    )
    model.load_state_dict(ck["model"])
    optim.load_state_dict(ck["optim"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    start_epoch, best = int(ck["epoch"]) + 1, float(ck["best"])
    print(f"RESUMED | completed {ck['epoch']} | next {start_epoch} | best {best:.4f}", flush=True)

if not (RESUME and HISTORY.exists()):
    with open(HISTORY, "w", newline="") as fh:
        csv.writer(fh).writerow([
            "epoch", "train_loss", "train_iou_crop", "val_loss",
            "val_iou_noncrop", "val_iou_crop", "lr", "seconds",
        ])

print(f"CHECKPOINTS READY | last={LAST} | best={BEST} | history={HISTORY}", flush=True)
'''

training_run = '''def run_training():
    global best

    if start_epoch > EPOCHS:
        print(f"Nothing to train: checkpoint already completed epoch {start_epoch - 1}/{EPOCHS}.", flush=True)
        return

    print("=" * 92, flush=True)
    print(f"TRAINING STARTED | epochs {start_epoch}..{EPOCHS} | "
          f"{len(train_dl)} train + {len(val_dl)} validation batches per epoch", flush=True)
    print("The first CUDA batch can be slower while kernels and cuDNN warm up.", flush=True)
    print("=" * 92, flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        net.train()
        iou_metric.reset()
        epoch_start = time.time()
        total_loss = seen = 0
        optim.zero_grad(set_to_none=True)

        print(f"\\n[EPOCH {epoch:03d}/{EPOCHS}] requesting first training batch ...", flush=True)
        bar = tqdm(train_dl, total=len(train_dl), desc=f"epoch {epoch:03d}/{EPOCHS} train",
                   leave=True, dynamic_ncols=True, mininterval=0.5)

        for step, (img, mask) in enumerate(bar):
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            # Scale correctly even when the final accumulation group is shorter.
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

            total_loss += float(raw_loss.detach()) * img.size(0)
            seen += img.size(0)
            with torch.no_grad():
                iou_metric.update(logits.argmax(1), mask)

            batch_no = step + 1
            running_loss = total_loss / max(seen, 1)
            current_lr = sched.get_last_lr()[0]
            bar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{current_lr:.2e}")
            if batch_no == 1 or batch_no % PROGRESS_EVERY == 0 or batch_no == len(train_dl):
                tqdm.write(f"[heartbeat] epoch {epoch:03d}/{EPOCHS} | "
                           f"batch {batch_no}/{len(train_dl)} | "
                           f"loss {running_loss:.4f} | lr {current_lr:.3e}")

        train_iou = iou_metric.compute().tolist()
        val_loss, val_iou = evaluate(epoch)
        seconds = time.time() - epoch_start
        improved = float(val_iou[1]) > best
        if improved:
            best = float(val_iou[1])

        with open(HISTORY, "a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch, f"{total_loss / max(seen, 1):.4f}", f"{train_iou[1]:.4f}",
                f"{val_loss:.4f}", f"{val_iou[0]:.4f}", f"{val_iou[1]:.4f}",
                f"{sched.get_last_lr()[0]:.6e}", f"{seconds:.1f}",
            ])
            fh.flush()

        print(f"[EPOCH {epoch:03d}/{EPOCHS}] saving checkpoint(s); this file is large ...", flush=True)
        if improved:
            save_ckpt(BEST, epoch, best)
        save_ckpt(LAST, epoch, best)

        print(
            f"EPOCH {epoch:03d}/{EPOCHS} DONE | {seconds:.0f}s | "
            f"train loss {total_loss / max(seen, 1):.4f}, crop IoU {train_iou[1]:.4f} | "
            f"val loss {val_loss:.4f}, crop IoU {val_iou[1]:.4f}, "
            f"non-crop IoU {val_iou[0]:.4f}, mean IoU {(val_iou[0] + val_iou[1]) / 2:.4f} | "
            f"best {best:.4f}{' (NEW)' if improved else ''}", flush=True,
        )
        print(f"saved {LAST.name}" + (f" and {BEST.name}" if improved else ""), flush=True)

    print("=" * 92, flush=True)
    print(f"TRAINING FINISHED | best validation crop IoU {best:.4f} | {BEST}", flush=True)
    print("=" * 92, flush=True)


run_training()
'''

report_md_text = "".join(original["cells"][13]["source"])
report_md_text = report_md_text.replace(
    "best-checkpoint validation: IoU, accuracy, precision / recall / F1",
    "one-time best-checkpoint **test** metrics: IoU, accuracy, precision / recall / F1",
)
report_md_text = report_md_text.replace(
    "pixel confusion matrix on the validation split",
    "pixel confusion matrix on the untouched test split",
)
report_md_text = report_md_text.replace(
    "full-frame RGB / label / prediction triptychs, up to 3 val sites",
    "full-frame RGB / label / prediction triptychs, up to 3 test sites",
)
report_md = markdown(report_md_text)

report_setup = original["cells"][14]

report_data_text = "".join(original["cells"][15]["source"])
report_data_text = report_data_text.replace(
    '"sites_val": len(val_sites),\n'
    '    "pairs_train": len(train_pairs), "pairs_val": len(val_pairs),\n'
    '    "tiles_train": len(train_tiles), "tiles_val": len(val_tiles),',
    '"sites_val": len(val_sites), "sites_test": len(test_sites),\n'
    '    "pairs_train": len(train_pairs), "pairs_val": len(val_pairs), "pairs_test": len(test_pairs),\n'
    '    "tiles_train": len(train_tiles), "tiles_val": len(val_tiles), "tiles_test": len(test_tiles),',
)
report_data_text = report_data_text.replace(
    '"mean_tile_crop_frac_val": round(float(np.mean([t[4] for t in val_tiles])), 4),',
    '"mean_tile_crop_frac_val": round(float(np.mean([t[4] for t in val_tiles])), 4),\n'
    '    "mean_tile_crop_frac_test": round(float(np.mean([t[4] for t in test_tiles])), 4),',
)
report_data_text = report_data_text.replace(
    'ax.hist([t[4] for t in val_tiles], bins=bins, density=True, histtype="step",\n'
    '        lw=2, color=AQUA, label="val")',
    'ax.hist([t[4] for t in val_tiles], bins=bins, density=True, histtype="step",\n'
    '        lw=2, color=AQUA, label="validation")\n'
    'ax.hist([t[4] for t in test_tiles], bins=bins, density=True, histtype="step",\n'
    '        lw=2, color="#d88736", label="test")',
)
report_data = code(report_data_text)

report_metrics_text = "".join(original["cells"][17]["source"])
report_metrics_text = report_metrics_text.replace(
    "# --- final validation metrics with the BEST checkpoint -----------------------",
    "# --- one-time TEST metrics with the best VALIDATION checkpoint ----------------",
)
report_metrics_text = report_metrics_text.replace("for img, m in val_dl:", "for img, m in test_dl:")
report_metrics_text = report_metrics_text.replace('"val_pixels":', '"test_pixels":')
report_metrics_text = report_metrics_text.replace(
    'ax.set_title(f"Validation confusion (epoch {ck[\'epoch\']})")',
    'ax.set_title(f"Test confusion — best validation epoch {ck[\'epoch\']}")',
)
report_metrics = code(report_metrics_text)

report_predictions_text = "".join(original["cells"][18]["source"])
report_predictions_text = report_predictions_text.replace(
    "# --- full-frame predictions on distinct val sites (overlap-tiled, best ckpt) --",
    "# --- full-frame predictions on distinct TEST sites (best validation ckpt) -----",
)
report_predictions_text = report_predictions_text.replace("for pair in val_pairs:", "for pair in test_pairs:")
report_predictions = code(report_predictions_text)

notes = "".join(original["cells"][19]["source"])
notes = notes.replace(
    '| `FT_RESUME` | 0 | 1 = continue from `prithvi_cropseg_last.pt` |',
    '| `FT_PROGRESS_EVERY` | 25 | persistent heartbeat interval in train batches |\n'
    '| `FT_RESUME` | 0 | 1 = continue from `prithvi_cropseg_last.pt` |',
)
notes = notes.replace(
    "**Expected pace (Kaggle 2×T4, defaults).** ~256 optimizer steps/epoch at global batch 32,\n"
    "fp16 → roughly 2–5 min/epoch + ~1 min validation.",
    "**Expected pace (Kaggle 2×T4, defaults).** ~256 optimizer steps/epoch at global batch 32,\n"
    "fp16 → roughly 2–5 min/epoch plus the reduced 10% validation split. The 10% test split\n"
    "runs only once after training.",
)

cells = [
    markdown(title),
    markdown(controls_md),
    code("".join(original["cells"][1]["source"])),
    code(config),
    radiometry_md,
    radiometry_code,
    data_md,
    code(data_index),
    code(loader),
    code(data_preflight),
    model_md,
    model_code,
    code(optim_code),
    code(model_preflight),
    markdown(train_md),
    code(training_setup),
    code(training_run),
    report_md,
    report_setup,
    report_data,
    report_metrics,
    report_predictions,
    markdown(notes),
]

for index, cell in enumerate(cells):
    cell["id"] = f"prithvi-100e-{index:02d}"
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []

rebuilt = {
    "cells": cells,
    "metadata": original.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5,
}
TARGET.write_text(json.dumps(rebuilt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {TARGET} with {len(cells)} cells")
