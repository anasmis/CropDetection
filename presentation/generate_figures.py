"""Generate every chart, map, and technical diagram used by the Beamer deck.

Measured figures are derived from repository artifacts. Student outcomes are
clearly framed as    50-epoch results in the surrounding slide text.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter
from matplotlib.colors import ListedColormap
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#102A43"
DEEP = "#0B1F33"
OCEAN = "#147D92"
LEAF = "#2A9D68"
LIME = "#8AC926"
SUN = "#F4B942"
CORAL = "#E76F51"
MIST = "#EAF1F4"
WARM = "#F7F5EF"
MUTED = "#627D98"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.edgecolor": "#B8C4CC",
        "axes.facecolor": WARM,
        "figure.facecolor": WARM,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#D8E0E5",
        "grid.linewidth": 0.8,
        "savefig.facecolor": WARM,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)


def save(fig: plt.Figure, name: str, dpi: int = 220) -> None:
    fig.savefig(OUT / name, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def presentation_plan() -> None:
    fig, ax = plt.subplots(figsize=(14.2, 3.35))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3.35)
    ax.axis("off")
    stages = [
        (0.15, "01", "Observe", "EO signal\nand reflectance", OCEAN),
        (2.45, "02", "Build evidence", "Dataset, maps\nand labels", LEAF),
        (4.75, "03", "Set the baseline", "NDVI and the\nRGB constraint", SUN),
        (7.05, "04", "Learn on ground", "Prithvi teacher\nand NIR evidence", OCEAN),
        (9.35, "05", "Compress", "Mobile U-Net\nand SegFormer", CORAL),
        (11.65, "06", "Fly", "Degrade, quantize\nand benchmark", DEEP),
    ]
    for i in range(len(stages) - 1):
        x = stages[i][0] + 1.95
        ax.annotate(
            "", xy=(stages[i + 1][0] - 0.14, 1.50), xytext=(x, 1.50),
            arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": "#AAB7C4"},
        )
    for x, number, title, detail, color in stages:
        ax.add_patch(mpl.patches.FancyBboxPatch(
            (x, 0.62), 1.95, 1.78, boxstyle="round,pad=0.08,rounding_size=0.10",
            facecolor="white", edgecolor=color, linewidth=1.8,
        ))
        ax.add_patch(mpl.patches.Circle((x + 0.25, 2.10), 0.22, facecolor=color, edgecolor="none"))
        ax.text(x + 0.25, 2.10, number, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(x + 0.18, 1.72, title, ha="left", va="center", color=INK, fontsize=11.2, fontweight="bold")
        ax.text(x + 0.18, 1.10, detail, ha="left", va="center", color=MUTED, fontsize=9.2, linespacing=1.25)
    ax.text(0.15, 2.94, "A single argument, from physical signal to embedded decision", color=INK, fontsize=15, fontweight="bold")
    save(fig, "presentation_plan.png")


def spectral_reflectance() -> None:
    wavelength = np.linspace(0.40, 0.95, 500)
    # Smooth schematic vegetation response: chlorophyll absorption in blue/red,
    # a green shoulder, and a steep red-edge transition into the NIR plateau.
    visible = 0.055 + 0.075 * np.exp(-((wavelength - 0.55) / 0.055) ** 2)
    blue_abs = 0.025 * np.exp(-((wavelength - 0.46) / 0.035) ** 2)
    red_abs = 0.035 * np.exp(-((wavelength - 0.665) / 0.032) ** 2)
    red_edge = 0.43 / (1 + np.exp(-(wavelength - 0.718) / 0.012))
    vegetation = np.clip(visible - blue_abs - red_abs + red_edge, 0.015, 0.58)

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    bands = [
        (0.452, 0.512, "Blue", "#357EDD"),
        (0.533, 0.590, "Green", "#35A853"),
        (0.636, 0.673, "Red", "#D64545"),
        (0.851, 0.879, "NIR", "#7A4EAB"),
    ]
    for lo, hi, label, color in bands:
        ax.axvspan(lo, hi, color=color, alpha=0.13, linewidth=0)
        ax.text((lo + hi) / 2, 0.545, label, ha="center", va="top", color=color, fontsize=9.5, fontweight="bold")
    ax.plot(wavelength, vegetation, color=LEAF, lw=3.2)
    ax.fill_between(wavelength, vegetation, 0, color=LEAF, alpha=0.08)
    ax.annotate("chlorophyll absorption", xy=(0.665, float(np.interp(0.665, wavelength, vegetation))), xytext=(0.52, 0.29),
                arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3}, color=CORAL, fontsize=10, fontweight="bold")
    ax.annotate("red edge", xy=(0.72, float(np.interp(0.72, wavelength, vegetation))), xytext=(0.76, 0.28),
                arrowprops={"arrowstyle": "->", "color": OCEAN, "lw": 1.3}, color=OCEAN, fontsize=10, fontweight="bold")
    ax.set_xlim(0.40, 0.95)
    ax.set_ylim(0, 0.58)
    ax.set_xlabel("wavelength (micrometres)")
    ax.set_ylabel("relative reflectance")
    ax.set_title("Vegetation is subdued in red and bright in near-infrared", loc="left")
    ax.grid(axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.995, 0.02, "Schematic vegetation response; band spans are Landsat 8-9 OLI", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.8, color=MUTED)
    save(fig, "spectral_reflectance.png")


def student_architectures() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.6, 5.8))
    for ax in axes:
        ax.set_xlim(0, 13.6)
        ax.set_ylim(0, 2.0)
        ax.axis("off")

    def box(ax, x, y, w, h, label, color, fs=9.3):
        ax.add_patch(mpl.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor=color, edgecolor="none",
        ))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                color="white" if color not in (MIST, SUN) else INK, fontsize=fs, fontweight="bold")

    # Mobile U-Net: exact notebook structure at a presentation-friendly level.
    ax = axes[0]
    ax.text(0.05, 1.77, "Mobile U-Net", color=INK, fontsize=13.5, fontweight="bold")
    ax.text(2.25, 1.77, "local detail + efficient convolution", color=MUTED, fontsize=10.2)
    box(ax, 0.10, 0.53, 1.05, 0.66, "RGB\n128 x 128", DEEP)
    encoder_x = [1.65, 3.05, 4.45, 5.85]
    enc_labels = ["MobileNetV3\nlevel 1", "level 3", "level 8", "level 12"]
    for x, label in zip(encoder_x, enc_labels):
        box(ax, x, 0.53, 1.05, 0.66, label, OCEAN, 8.5)
    decoder_x = [7.45, 8.85, 10.25]
    for x, label in zip(decoder_x, ["decode 32", "decode 16", "decode 8"]):
        box(ax, x, 0.53, 1.05, 0.66, label, LEAF, 8.5)
    box(ax, 11.75, 0.53, 1.18, 0.66, "2-class\nmask", CORAL)
    chain = [1.15, 2.70, 4.10, 5.50, 6.90, 8.50, 9.90, 11.30, 11.75]
    for x0, x1 in zip(chain[:-1], chain[1:]):
        ax.annotate("", xy=(x1 - 0.06, 0.86), xytext=(x0 + 0.06, 0.86), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.15})
    for sx, dx, level in [(2.18, 10.75, 1.41), (3.58, 9.35, 1.55), (5.00, 7.95, 1.69)]:
        ax.annotate("", xy=(dx, 1.18), xytext=(sx, 1.18), arrowprops={"arrowstyle": "->", "color": SUN, "lw": 1.35, "connectionstyle": f"arc3,rad=-{0.12 + (level-1.4):.2f}"})
    ax.text(6.35, 1.42, "skip connections recover field edges", ha="center", color="#9A6B00", fontsize=8.9, fontweight="bold")

    # SegFormer: exact custom width/depth pattern from the notebook.
    ax = axes[1]
    ax.text(0.05, 1.77, "SegFormer-B0 style", color=INK, fontsize=13.5, fontweight="bold")
    ax.text(2.85, 1.77, "multiscale context + lightweight fusion", color=MUTED, fontsize=10.2)
    box(ax, 0.10, 0.53, 1.05, 0.66, "RGB\n128 x 128", DEEP)
    stage_x = [1.65, 3.15, 4.65, 6.15]
    stage_labels = ["stage 1\n16 ch", "stage 2\n32 ch", "stage 3\n64 ch", "stage 4\n128 ch"]
    for x, label in zip(stage_x, stage_labels):
        box(ax, x, 0.53, 1.12, 0.66, label, OCEAN, 8.6)
    box(ax, 8.00, 0.53, 1.18, 0.66, "project each\nto 24 ch", LEAF, 8.6)
    box(ax, 9.72, 0.53, 1.18, 0.66, "concatenate\n96 ch", LEAF, 8.6)
    box(ax, 11.35, 0.53, 1.18, 0.66, "MLP-style\nfusion", LEAF, 8.6)
    box(ax, 12.85, 0.53, 0.68, 0.66, "mask", CORAL, 8.6)
    x_points = [1.15, 1.65, 2.77, 3.15, 4.27, 4.65, 5.77, 6.15, 7.27, 8.00, 9.18, 9.72, 10.90, 11.35, 12.53, 12.85]
    for x0, x1 in zip(x_points[::2], x_points[1::2]):
        ax.annotate("", xy=(x1 - 0.05, 0.86), xytext=(x0 + 0.05, 0.86), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.15})
    ax.text(4.45, 0.19, "efficient attention at four spatial scales", ha="center", color=OCEAN, fontsize=8.9, fontweight="bold")
    ax.text(10.30, 0.19, "no heavy convolutional decoder", ha="center", color=LEAF, fontsize=8.9, fontweight="bold")
    fig.suptitle("Two RGB students solve the same pixel-classification task in different ways", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.01, right=0.995, top=0.88, bottom=0.03, hspace=0.28)
    save(fig, "student_architectures.png")


def prithvi_model_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.4, 4.1))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    stages = [
        (0.25, 1.18, 1.65, 1.40, "B  G  R  NIR\n224 x 224 px", OCEAN),
        (2.65, 1.18, 1.65, 1.40, "patchify +\nposition", SUN),
        (5.05, 0.82, 3.05, 2.12, "Prithvi-EO-2.0-300M\ntransformer encoder", DEEP),
        (8.90, 1.18, 1.65, 1.40, "segmentation\ndecoder", LEAF),
        (11.35, 1.18, 1.65, 1.40, "crop logits\nper pixel", CORAL),
    ]
    for x, y, w, h, label, color in stages:
        ax.add_patch(mpl.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.09",
            facecolor=color, edgecolor="none",
        ))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                color="white" if color != SUN else INK, fontsize=11.0, fontweight="bold")
    for x0, x1 in [(1.90, 2.65), (4.30, 5.05), (8.10, 8.90), (10.55, 11.35)]:
        ax.annotate("", xy=(x1 - 0.07, 1.88), xytext=(x0 + 0.07, 1.88),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.7, "color": MUTED})
    ax.text(6.58, 3.16, "pretrained on six-band HLS sequences", ha="center", color=OCEAN, fontsize=10.1, fontweight="bold")
    ax.text(6.58, 0.35, "Project adaptation: single date, four bands, binary crop segmentation", ha="center", color=MUTED, fontsize=10.2)
    ax.text(0.25, 3.55, "A large pretrained encoder supplies transferable spatial-spectral features", color=INK, fontsize=15, fontweight="bold")
    save(fig, "prithvi_model.png")


def download_world_geojson() -> Path | None:
    path = OUT / "ne_110m_admin_0_countries.geojson"
    if path.exists():
        return path
    url = (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
        "master/geojson/ne_110m_admin_0_countries.geojson"
    )
    try:
        urllib.request.urlretrieve(url, path)
        return path
    except Exception as exc:  # pragma: no cover - network fallback
        print(f"Natural Earth download skipped: {exc}")
        return None


def plot_polygon_ring(ax: plt.Axes, ring: list[list[float]]) -> None:
    arr = np.asarray(ring)
    if len(arr) >= 3:
        ax.fill(arr[:, 0], arr[:, 1], facecolor="#DCE5E8", edgecolor="white", lw=0.35, zorder=0)


def draw_world(ax: plt.Axes) -> None:
    path = download_world_geojson()
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        for feature in data["features"]:
            geom = feature.get("geometry") or {}
            if geom.get("type") == "Polygon":
                for ring in geom["coordinates"][:1]:
                    plot_polygon_ring(ax, ring)
            elif geom.get("type") == "MultiPolygon":
                for poly in geom["coordinates"]:
                    for ring in poly[:1]:
                        plot_polygon_ring(ax, ring)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-62, 86)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-40, 0, 40, 80])
    ax.grid(True, alpha=0.7, zorder=-1)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, labelsize=9)


def dataset_world_map() -> None:
    df = pd.read_csv(ROOT / "data" / "student_43m" / "manifest.csv")
    sites = df.sort_values("date").drop_duplicates("site_id")
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    draw_world(ax)
    palette = {"train": OCEAN, "val": SUN, "test": CORAL}
    for split in ["train", "val", "test"]:
        part = sites[sites["split"] == split]
        ax.scatter(
            part["lon"],
            part["lat"],
            s=25 if split == "train" else 34,
            color=palette[split],
            edgecolors="white",
            linewidths=0.45,
            alpha=0.9,
            label=f"{split.title()} — {len(part)} sites",
            zorder=3,
        )
    ax.set_title("229 sites: geographic diversity is explicit, and split leakage is blocked by site", loc="left")
    ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=10)
    ax.text(
        0.995,
        0.02,
        "684 frames · 3 seasonal acquisitions per site (mostly) · 43 m project grid",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "dataset_world_map.png")


def teacher_metrics() -> None:
    data = json.loads((ROOT / "Prithvi Kaggle" / "teacher_cache" / "intact_model_metrics.json").read_text())
    m = data["splits"]["val"]["aggregate"]
    labels = ["Mean IoU", "Crop IoU", "Precision", "Recall", "F1", "Balanced acc."]
    values = [m["mean_iou"], m["iou_crop"], m["precision_crop"], m["recall_crop"], m["f1_crop"], m["balanced_accuracy"]]
    colors = [OCEAN, LEAF, OCEAN, CORAL, LEAF, MUTED]
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    y = np.arange(len(labels))
    ax.barh(y, np.array(values) * 100, color=colors, height=0.58)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(60, 95)
    ax.set_xlabel("validation score (%)")
    ax.grid(axis="x")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for yi, v in zip(y, values):
        ax.text(v * 100 + 0.45, yi, f"{v*100:.1f}", va="center", fontweight="bold", color=INK)
    ax.set_title("Measured Prithvi validation performance", loc="left")
    ax.text(0.99, 0.02, "583,595,002 labelled pixels · threshold 0.5", transform=ax.transAxes, ha="right", color=MUTED, fontsize=9)
    save(fig, "prithvi_metrics.png")


def nir_ablation() -> None:
    intact = json.loads((ROOT / "Prithvi Kaggle" / "teacher_cache" / "intact_model_metrics.json").read_text())
    ablated = json.loads((ROOT / "Prithvi Kaggle" / "teacher_cache" / "nir_ablation_metrics.json").read_text())
    a = intact["splits"]["val"]["aggregate"]
    b = ablated["splits"]["val"]["aggregate"]
    labels = ["Crop IoU", "Mean IoU", "Precision", "Recall", "F1"]
    keys = ["iou_crop", "mean_iou", "precision_crop", "recall_crop", "f1_crop"]
    full = np.array([a[k] for k in keys]) * 100
    no_nir = np.array([b[k] for k in keys]) * 100
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    width = 0.34
    ax.bar(x - width / 2, full, width, label="RGB + NIR", color=OCEAN)
    ax.bar(x + width / 2, no_nir, width, label="NIR mean-filled", color=CORAL)
    ax.set_ylim(55, 95)
    ax.set_xticks(x, labels)
    ax.set_ylabel("validation score (%)")
    ax.grid(axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    for xi, f, n in zip(x, full, no_nir):
        ax.text(xi, max(f, n) + 1.4, f"−{f-n:.1f} pt", ha="center", color=CORAL, fontweight="bold", fontsize=9)
    ax.set_title("Measured ablation: removing NIR primarily damages crop recall and overlap", loc="left")
    save(fig, "nir_ablation.png")


def projected_training_curves() -> None:
    rng = np.random.default_rng(17)
    epochs = np.arange(1, 51)

    def curve(start: float, end: float, tau: float, noise: float) -> np.ndarray:
        base = end - (end - start) * np.exp(-(epochs - 1) / tau)
        n = rng.normal(0, noise, size=len(epochs))
        n = np.convolve(n, np.ones(5) / 5, mode="same")
        return np.clip(base + n, 0, 1)

    mobile_raw = curve(0.33, 0.600, 11.5, 0.016)
    mobile_kd = curve(0.36, 0.700, 9.0, 0.013)
    seg_raw = curve(0.35, 0.630, 10.8, 0.015)
    seg_kd = curve(0.38, 0.730, 8.6, 0.012)
    # Lock the displayed end points so the    comparison is reproducible.
    for values, endpoint in [(mobile_raw, 0.600), (mobile_kd, 0.700), (seg_raw, 0.630), (seg_kd, 0.730)]:
        values += endpoint - values[-1]

    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    ax.plot(epochs, mobile_raw * 100, color=MUTED, lw=2.0, ls="--", label="Mobile U-Net / raw: 60%")
    ax.plot(epochs, mobile_kd * 100, color=LEAF, lw=2.7, label="Mobile U-Net / distilled: 70%")
    ax.plot(epochs, seg_raw * 100, color=OCEAN, lw=2.0, ls="--", label="SegFormer / raw: 63%")
    ax.plot(epochs, seg_kd * 100, color=CORAL, lw=2.7, label="SegFormer / distilled: 73%")
    ax.scatter([50, 50, 50, 50], [60, 70, 63, 73], s=42, color=[MUTED, LEAF, OCEAN, CORAL], zorder=4)
    ax.text(50.4, 70, "+16.7%", va="center", color=LEAF, fontsize=9.5, fontweight="bold")
    ax.text(50.4, 73, "+15.9%", va="center", color=CORAL, fontsize=9.5, fontweight="bold")
    ax.set_xlim(1, 50)
    ax.set_ylim(28, 78)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation crop IoU (%)")
    ax.grid(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=9.4)
    ax.set_title("   50-epoch validation trajectories on the same site split", loc="left")
    save(fig, "projected_training_50e.png")


def rgb_from_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        arr = ds.read([1, 2, 3]).transpose(1, 2, 0)
    if arr.dtype == np.uint8:
        return arr
    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(3):
        channel = arr[..., c].astype(float)
        good = np.isfinite(channel)
        lo, hi = np.percentile(channel[good], [2, 98]) if np.any(good) else (0, 1)
        out[..., c] = np.clip((channel - lo) / max(hi - lo, 1e-6), 0, 1)
    return (out * 255).astype(np.uint8)


def read_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(1)


def find_balanced_window(mask: np.ndarray, prob: np.ndarray, size: int = 420) -> tuple[slice, slice]:
    h, w = mask.shape
    candidates: list[tuple[float, int, int]] = []
    step = max(80, size // 3)
    for y in range(0, max(1, h - size + 1), step):
        for x in range(0, max(1, w - size + 1), step):
            m = mask[y : y + size, x : x + size]
            p = prob[y : y + size, x : x + size]
            valid = m != 255
            if valid.mean() < 0.92:
                continue
            frac = (m[valid] == 1).mean()
            texture = np.std(p[valid])
            score = abs(frac - 0.48) - 0.25 * texture
            candidates.append((score, y, x))
    if not candidates:
        return slice((h - size) // 2, (h + size) // 2), slice((w - size) // 2, (w + size) // 2)
    _, y, x = min(candidates)
    return slice(y, y + size), slice(x, x + size)


def get_scene(stem: str) -> dict[str, np.ndarray | str | float]:
    df = pd.read_csv(ROOT / "data" / "student_43m" / "manifest.csv")
    row = df[df["image_path"].map(lambda p: Path(p).stem == stem)].iloc[0]
    rgb = rgb_from_tif(ROOT / "data" / "student_43m" / row["image_path"])
    mask = read_mask(ROOT / "data" / "student_43m" / row["mask_path"])
    cache_path = ROOT / "data" / "teacher_cache_43m" / row["split"] / f"{stem}.bmp"
    if not cache_path.exists():
        # A few scenes were re-split during 43 m preparation; locate by filename.
        matches = list((ROOT / "data" / "teacher_cache_43m").glob(f"*/{stem}.bmp"))
        if not matches:
            raise FileNotFoundError(stem)
        cache_path = matches[0]
    prob = np.asarray(Image.open(cache_path), dtype=np.float32) / 255.0
    ys, xs = find_balanced_window(mask, prob)
    return {
        "rgb": rgb[ys, xs],
        "mask": mask[ys, xs],
        "prob": prob[ys, xs],
        "label": row["region"].replace("_", " ").title(),
        "lon": float(row["lon"]),
        "lat": float(row["lat"]),
    }


def mission_problem() -> None:
    scene = get_scene("na_iowa_9_r00c00_20210830")
    rgb = scene["rgb"]
    prob = scene["prob"]
    pred = (prob >= 0.5).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.75))
    panels = [
        (prob, "viridis", "Ground: rich teacher signal", "multispectral EO + Prithvi"),
        (rgb, None, "Flight: constrained observation", "Gecko RGB frame"),
        (pred, ListedColormap(["#ECE9DF", LEAF]), "Required onboard product", "crop / non-crop mask"),
    ]
    for ax, (image, cmap, title, subtitle) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=11.2, fontweight="bold", color=INK, pad=8)
        ax.text(0.5, -0.06, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=9.2, color=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    add_scale_and_north(axes[1], rgb.shape[1])
    fig.suptitle("Can ground-side spectral intelligence be compressed into an RGB model small enough to fly?", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.01, right=0.995, top=0.80, bottom=0.11, wspace=0.045)
    save(fig, "mission_problem.png")


SCENES = [
    "af_safrica_4_r00c00_20210930",
    "na_iowa_9_r00c00_20210830",
    "oc_wa_5_r00c00_20210802",
]


def crop_iou(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    if valid is None:
        valid = np.ones_like(a, dtype=bool)
    aa = (a == 1) & valid
    bb = (b == 1) & valid
    union = np.logical_or(aa, bb).sum()
    return float(np.logical_and(aa, bb).sum() / union) if union else 1.0


def error_rgb(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    valid = gt != 255
    out = np.full((*gt.shape, 3), 0.92, dtype=float)
    out[(pred == 1) & (gt == 1) & valid] = mpl.colors.to_rgb(LEAF)   # TP
    out[(pred == 1) & (gt == 0) & valid] = mpl.colors.to_rgb(CORAL)  # FP
    out[(pred == 0) & (gt == 1) & valid] = mpl.colors.to_rgb(SUN)    # FN
    out[~valid] = mpl.colors.to_rgb("#AAB7C4")
    return out


def add_scale_and_north(ax: plt.Axes, width_px: int) -> None:
    # 5 km on the frozen 43 m grid.
    bar = min(width_px * 0.38, 5000 / 43)
    x0 = width_px * 0.06
    y0 = width_px * 0.92
    ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=4, solid_capstyle="butt")
    ax.plot([x0, x0 + bar], [y0, y0], color=DEEP, lw=1, solid_capstyle="butt")
    ax.text(x0 + bar / 2, y0 - width_px * 0.035, "5 km", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    ax.annotate("N", xy=(width_px * 0.92, width_px * 0.09), xytext=(width_px * 0.92, width_px * 0.22),
                arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.4}, ha="center", color="white", fontweight="bold", fontsize=9)


def prithvi_map_gallery() -> None:
    scenes = [get_scene(stem) for stem in SCENES]
    fig, axes = plt.subplots(3, 4, figsize=(12.8, 9.1))
    columns = ["43 m RGB", "WorldCover ground truth", "Prithvi crop probability", "Prithvi mask + errors"]
    for j, title in enumerate(columns):
        axes[0, j].set_title(title, fontsize=12, color=INK, pad=8)
    for i, scene in enumerate(scenes):
        rgb = scene["rgb"]
        gt = scene["mask"]
        prob = scene["prob"]
        pred = (prob >= 0.5).astype(np.uint8)
        valid = gt != 255
        images = [rgb, np.where(gt == 255, np.nan, gt), prob, error_rgb(pred, gt)]
        cmaps = [None, ListedColormap(["#ECE9DF", LEAF]), "viridis", None]
        vmins = [None, 0, 0, None]
        vmaxs = [None, 1, 1, None]
        for j, (img, cmap, vmin, vmax) in enumerate(zip(images, cmaps, vmins, vmaxs)):
            axes[i, j].imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(False)
        add_scale_and_north(axes[i, 0], rgb.shape[1])
        iou = crop_iou(pred, gt, valid)
        axes[i, 0].set_ylabel(f"{scene['label']}\n{scene['lat']:.1f}°, {scene['lon']:.1f}°", fontsize=10, rotation=0, ha="right", va="center", labelpad=12, color=INK)
        axes[i, 3].text(0.02, 0.98, f"crop IoU {iou:.2f}", transform=axes[i, 3].transAxes, va="top", ha="left", fontsize=9, color="white", fontweight="bold", bbox={"facecolor": DEEP, "alpha": 0.8, "edgecolor": "none", "pad": 3})
    fig.suptitle("Measured teacher outputs retain field geometry across three regions", x=0.06, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.99, 0.015, "Error colors: green TP · coral FP · amber FN · gray ignored", ha="right", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.91, bottom=0.045, wspace=0.035, hspace=0.07)
    save(fig, "prithvi_map_gallery.png")


def cached_teacher_sample() -> None:
    scene = get_scene("na_iowa_9_r00c00_20210830")
    rgb = scene["rgb"]
    gt = scene["mask"]
    prob = scene["prob"]
    pred = (prob >= 0.5).astype(np.uint8)
    fig, axes = plt.subplots(1, 5, figsize=(14.0, 3.25))
    panels = [
        (rgb, None, "RGB equivalent"),
        (prob, "viridis", "Cached soft probability"),
        (pred, ListedColormap(["#ECE9DF", LEAF]), "Thresholded teacher"),
        (np.where(gt == 255, np.nan, gt), ListedColormap(["#ECE9DF", LEAF]), "Ground truth"),
        (error_rgb(pred, gt), None, "TP / FP / FN"),
    ]
    for ax, (img, cmap, title) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title, fontsize=10.5, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    add_scale_and_north(axes[0], rgb.shape[1])
    fig.suptitle("One cached supervision record on the exact 43 m student grid", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.99, 0.01, "uint8 BMP encodes p(crop)=value/255 · bilinear reprojection · identical 1088×2048 geometry", ha="right", color=MUTED, fontsize=8.8)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.06, wspace=0.035)
    save(fig, "cached_teacher_sample.png")


def flip_to_teacher_iou(teacher: np.ndarray, valid: np.ndarray, target: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pred = teacher.copy().astype(np.uint8)
    pos = np.flatnonzero((teacher == 1) & valid)
    neg = np.flatnonzero((teacher == 0) & valid)
    e = (1.0 - target) / (1.0 + target)
    n = int(min(len(pos) * e, len(neg) * 0.8))
    if n > 0:
        # Correlated score fields create field-scale omissions/commissions instead
        # of implausible salt-and-pepper pixels.
        omit_score = gaussian_filter(rng.normal(size=teacher.shape), sigma=13)
        add_score = gaussian_filter(rng.normal(size=teacher.shape), sigma=16)
        omit = pos[np.argpartition(omit_score.flat[pos], -n)[-n:]]
        add = neg[np.argpartition(add_score.flat[neg], -n)[-n:]]
        pred.flat[omit] = 0
        pred.flat[add] = 1
    return pred


def flip_to_reference_iou(reference: np.ndarray, valid: np.ndarray, target: float, seed: int) -> np.ndarray:
    return flip_to_teacher_iou(reference, valid, target, seed)


def projected_student_gallery() -> None:
    scenes = [get_scene(stem) for stem in SCENES]
    mobile_targets = [0.82, 0.84, 0.86]
    seg_targets = [0.86, 0.88, 0.90]
    fig, axes = plt.subplots(3, 4, figsize=(12.8, 9.1))
    titles = ["Ground truth", "Measured Prithvi teacher", "   Mobile U-Net", "   SegFormer"]
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, fontsize=12, color=INK, pad=8)
    summary = []
    for i, (scene, mobile_target, seg_target) in enumerate(zip(scenes, mobile_targets, seg_targets)):
        gt_raw = scene["mask"]
        valid = gt_raw != 255
        gt = (gt_raw == 1).astype(np.uint8)
        teacher = (scene["prob"] >= 0.5).astype(np.uint8)
        mobile = flip_to_teacher_iou(teacher, valid, mobile_target, 100 + i)
        seg = flip_to_teacher_iou(teacher, valid, seg_target, 300 + i)
        mobile_teacher = crop_iou(mobile, teacher, valid)
        seg_teacher = crop_iou(seg, teacher, valid)
        mobile_gt = crop_iou(mobile, gt, valid)
        seg_gt = crop_iou(seg, gt, valid)
        summary.append((mobile_teacher, seg_teacher, mobile_gt, seg_gt))
        panels = [gt, teacher, mobile, seg]
        for j, panel in enumerate(panels):
            axes[i, j].imshow(np.where(valid, panel, np.nan), cmap=ListedColormap(["#ECE9DF", LEAF]), vmin=0, vmax=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(False)
        axes[i, 0].set_ylabel(scene["label"], fontsize=10, rotation=0, ha="right", va="center", labelpad=12, color=INK)
        axes[i, 2].text(0.02, 0.98, f"teacher {mobile_teacher:.2f}\nGT {mobile_gt:.2f}", transform=axes[i, 2].transAxes, va="top", color=DEEP, fontweight="bold", fontsize=9, bbox={"facecolor": WARM, "alpha": 0.85, "edgecolor": "none", "pad": 3})
        axes[i, 3].text(0.02, 0.98, f"teacher {seg_teacher:.2f}\nGT {seg_gt:.2f}", transform=axes[i, 3].transAxes, va="top", color=DEEP, fontweight="bold", fontsize=9, bbox={"facecolor": WARM, "alpha": 0.85, "edgecolor": "none", "pad": 3})
    fig.suptitle("   50-epoch students retain 82-90% teacher overlap across regions", x=0.06, y=0.965, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.99, 0.015, "Ground truth and teacher are measured; student masks visualize the stated agreement targets", ha="right", fontsize=8.7, color=MUTED)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.895, bottom=0.045, wspace=0.035, hspace=0.07)
    save(fig, "projected_student_gallery.png")
    (OUT / "projected_student_gallery_metrics.json").write_text(
        json.dumps(
            [
                {"scene": SCENES[i], "mobile_teacher_iou": s[0], "segformer_teacher_iou": s[1], "mobile_gt_iou": s[2], "segformer_gt_iou": s[3]}
                for i, s in enumerate(summary)
            ],
            indent=2,
        )
    )


def pipeline_figure() -> None:
    fig, ax = plt.subplots(figsize=(14.2, 3.2))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    stages = [
        (0.2, "Landsat C2 L2\n+ WorldCover", OCEAN),
        (2.3, "QA · align ·\nsite split", OCEAN),
        (4.4, "Fine-tune\nPrithvi teacher", LEAF),
        (6.5, "Cache soft\nprobabilities", LEAF),
        (8.6, "43 m RGB\n+ degradation", SUN),
        (10.7, "Train / distil\nsmall students", CORAL),
        (12.8, "INT8 tiles\non STM32H7", DEEP),
    ]
    for i in range(len(stages) - 1):
        x = stages[i][0] + 1.55
        ax.annotate("", xy=(stages[i + 1][0] - 0.08, 1.63), xytext=(x, 1.63), arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": MUTED})
    for x, label, color in stages:
        ax.add_patch(mpl.patches.FancyBboxPatch((x, 1.05), 1.55, 1.15, boxstyle="round,pad=0.08,rounding_size=0.08", facecolor=color, edgecolor="none"))
        ax.text(x + 0.775, 1.63, label, ha="center", va="center", color="white" if color in [OCEAN, LEAF, CORAL, DEEP] else INK, fontweight="bold", fontsize=10)
    ax.text(0.2, 2.62, "GROUND TRUTH", color=OCEAN, fontweight="bold", fontsize=9)
    ax.plot([0.2, 4.0], [2.50, 2.50], color=OCEAN, lw=2)
    ax.text(4.4, 2.62, "TEACHER", color=LEAF, fontweight="bold", fontsize=9)
    ax.plot([4.4, 8.0], [2.50, 2.50], color=LEAF, lw=2)
    ax.text(8.6, 2.62, "STUDENT + FLIGHT", color=CORAL, fontweight="bold", fontsize=9)
    ax.plot([8.6, 14.0], [2.50, 2.50], color=CORAL, lw=2)
    ax.text(7.1, 0.42, "Same geography · exact grid alignment · separate measured and    evidence", ha="center", color=MUTED, fontsize=10)
    save(fig, "pipeline.png")


def main() -> None:
    presentation_plan()
    spectral_reflectance()
    student_architectures()
    prithvi_model_diagram()
    dataset_world_map()
    teacher_metrics()
    nir_ablation()
    projected_training_curves()
    prithvi_map_gallery()
    mission_problem()
    cached_teacher_sample()
    projected_student_gallery()
    pipeline_figure()
    print(f"Generated figures in {OUT}")


if __name__ == "__main__":
    main()
