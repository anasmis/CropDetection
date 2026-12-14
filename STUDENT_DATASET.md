# Student experiments: three-notebook workflow

The `Student` folder is intentionally centralized into three self-contained
notebooks. All experiments use the same three architectures, split protocol,
metrics, checkpoint format, and visual diagnostics:

1. `01_train_43m_rgb.ipynb` - supervised clean 43 m RGB baseline.
2. `02_distill_43m_cached_teacher.ipynb` - supervised + cached-teacher
   distillation on the same 43 m RGB grid.
3. `03_train_43m_degraded.ipynb` - supervised training after configurable
   sensor degradation of the 43 m RGB input.

The compared students are UNet, MobileNetV3-UNet, and a self-contained
SegFormer-B0-style model.

## Shared 43 m dataset

The prepared dataset lives under `data/student_43m`:

```text
images/                 # 3-band red, green, blue GeoTIFFs
masks/                  # categorical 0/1/255 masks
manifest.csv            # paths, site split, GSD, and band metadata
splits/train.csv
splits/val.csv
splits/test.csv
dataset_summary.json
```

Images and masks must have identical CRS, transform, width, and height.
The current preparation uses a 43 m grid, RGB area resampling, categorical
nearest-neighbour mask resampling, and a site-level train/validation/test split.
For prepared 3-band files, the notebooks read bands 1/2/3 as red/green/blue.
They also accept a normal 7-band Landsat chip on the 43 m grid and select only
bands 3/2/1 as red/green/blue; NIR, SWIR, and validity bands are never passed
to a student model.

## Cached-teacher alignment and loss

The existing Prithvi probability maps under
`Prithvi Kaggle/teacher_cache/{train,val}` are on the original 30 m Landsat
grid. Prepare them locally before starting Experiment 02:

```powershell
python Student/resample_teacher_cache_43m.py
```

The resumable script bilinearly reprojects the training and validation maps
onto the exact transform, CRS, width, and height of their matching 43 m RGB
images, writing:

```text
data/teacher_cache_43m/train
data/teacher_cache_43m/val
```

The locked test evaluation uses ground truth only, so its teacher maps are not
aligned or loaded. Experiment 02 performs no reprojection; it verifies the
generated `alignment_manifest.json` and matching BMP dimensions before it
constructs the training loaders.

The student objective contains both requested targets:

```text
loss =
    supervised_weight * (cross_entropy + 0.5 * dice against original mask)
  + kd_weight * temperature_scaled_KL(student, cached teacher probability)
```

Pixels marked `255` in the original mask are ignored by both terms. Validation
reports ground-truth segmentation metrics and student/teacher agreement.

## Kaggle T4 x2 runtime profile

Experiments 01 and 02 are configured for a two-hour wall-clock allowance per
notebook: 12 epochs, global batch size 32 (16 samples per T4), and 4,096
training tiles per epoch. Per-epoch validation uses 2,048 coordinates sampled
evenly across the complete validation grid; final locked-test evaluation still
uses the complete test split. The loaders use two non-persistent workers with
one prefetched batch, disabled pinned-memory pooling, and a bounded GDAL cache.

## Outputs and evaluation

Each model writes its best and last checkpoint, epoch history, and metrics under
`outputs/<experiment>/<model>`. Reported results include:

- crop IoU, non-crop IoU, and mean IoU;
- crop precision, recall, and F1;
- accuracy and confusion counts;
- parameter count, float model size, and batch-1 latency;
- locked test metrics after validation selection, when enabled;
- teacher-agreement metrics for the distillation experiment.

Every notebook ends with learning curves and, for every model, a visual
comparison of the 43 m RGB image, original ground truth, prediction overlay,
and TP/FP/FN error map. The distillation notebook additionally shows the
aligned cached probability and its thresholded overlay.

When two or more CUDA devices are visible, every student is automatically
wrapped with PyTorch `DataParallel`; each training batch is divided across all
visible GPUs. With one GPU or CPU, the same cells fall back automatically.
Nested `tqdm` progress bars cover model selection, epochs, training batches,
validation, locked-test evaluation, latency measurement, visualization, and
30 m to 43 m teacher-cache alignment.

The notebooks save a richer visual report under each experiment output:

- four-panel optimization and validation history;
- segmentation-metric and model-efficiency dashboard;
- row-normalized confusion matrices with percentages and pixel counts;
- detailed per-model RGB, mask, overlay, probability, confidence, and error
  panels;
- a same-tile comparison across all three students;
- teacher probability, teacher overlay, and student-teacher difference views
  for distillation.

The degradation parameters in notebook 03 are explicit placeholders. Replace
the RGB mixing matrix, PSF/blur, noise, and quantization values when measured
Gecko sensor values are available.
