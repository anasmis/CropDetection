"""Generate crop masks from seasonal Landsat NDVI using thresholding + GMM.

The pipeline treats each pixel as a temporal sample across the full season.
It first applies a conservative NDVI-based threshold to select crop-like
candidate pixels, then fits a Gaussian mixture model over temporal phenology
features to separate crop from non-crop patterns.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import sieve


RED_BAND = 3
NIR_BAND = 4
VALID_BAND = 7


@dataclass(frozen=True)
class SceneRecord:
    aoi: str
    date: str
    path: Path
    cloud_pct: float
    epsg: int


def _logsumexp(values, axis=-1, keepdims=False):
    maximum = np.max(values, axis=axis, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    total = np.sum(np.exp(values - maximum), axis=axis, keepdims=True)
    result = maximum + np.log(np.maximum(total, 1e-300))
    if not keepdims:
        result = np.squeeze(result, axis=axis)
    return result


class SimpleStandardScaler:
    def fit(self, samples):
        self.mean_ = np.mean(samples, axis=0)
        self.scale_ = np.std(samples, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def fit_transform(self, samples):
        return self.fit(samples).transform(samples)

    def transform(self, samples):
        return (samples - self.mean_) / self.scale_

    def inverse_transform(self, samples):
        return samples * self.scale_ + self.mean_


class DiagonalGaussianMixture:
    def __init__(self, n_components=2, random_state=42, reg_covar=1e-6, max_iter=200, tol=1e-4):
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.reg_covar = float(reg_covar)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _init_params(self, samples):
        rng = np.random.default_rng(self.random_state)
        sample_count, feature_count = samples.shape
        indices = rng.choice(sample_count, size=self.n_components, replace=sample_count < self.n_components)
        self.means_ = samples[indices].copy()
        self.covariances_ = np.full((self.n_components, feature_count), 1.0, dtype=np.float32)
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components, dtype=np.float32)

    def _estimate_log_prob(self, samples):
        sample_count, feature_count = samples.shape
        log_prob = np.empty((sample_count, self.n_components), dtype=np.float32)
        log_2pi = np.log(2.0 * np.pi)

        for component in range(self.n_components):
            variance = np.maximum(self.covariances_[component], self.reg_covar)
            diff = samples - self.means_[component]
            log_det = np.sum(np.log(variance))
            mahal = np.sum((diff * diff) / variance, axis=1)
            log_prob[:, component] = -0.5 * (feature_count * log_2pi + log_det + mahal)
        return log_prob

    def fit(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        self._init_params(samples)
        lower_bound = -np.inf

        for _ in range(self.max_iter):
            log_prob = self._estimate_log_prob(samples)
            log_prob += np.log(np.maximum(self.weights_, 1e-12))
            log_norm = _logsumexp(log_prob, axis=1, keepdims=True)
            resp = np.exp(log_prob - log_norm)

            nk = resp.sum(axis=0) + 1e-12
            self.weights_ = (nk / samples.shape[0]).astype(np.float32)
            self.means_ = (resp.T @ samples) / nk[:, None]
            second_moment = (resp.T @ (samples * samples)) / nk[:, None]
            self.covariances_ = np.maximum(second_moment - self.means_ * self.means_, self.reg_covar)

            current_bound = float(np.mean(log_norm))
            if np.abs(current_bound - lower_bound) < self.tol:
                break
            lower_bound = current_bound

        return self

    def predict_proba(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        log_prob = self._estimate_log_prob(samples)
        log_prob += np.log(np.maximum(self.weights_, 1e-12))
        log_norm = _logsumexp(log_prob, axis=1, keepdims=True)
        return np.exp(log_prob - log_norm)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build seasonal crop masks from Landsat NDVI phenology.",
    )
    parser.add_argument("--manifest", default="data/raw/manifest.csv", help="input manifest produced by the downloader")
    parser.add_argument("-o", "--output", default="data/masks", help="directory where AOI masks will be written")
    parser.add_argument("--aois", default=None, help="comma-separated AOIs to process, e.g. gharb,tadla")
    parser.add_argument("--ndvi-threshold", type=float, default=0.35, help="minimum seasonal NDVI max for candidate crop pixels")
    parser.add_argument("--amplitude-threshold", type=float, default=0.15, help="minimum seasonal NDVI amplitude for candidate crop pixels")
    parser.add_argument("--prominence-threshold", type=float, default=0.10, help="minimum mid-season NDVI prominence for candidate crop pixels")
    parser.add_argument("--min-valid-fraction", type=float, default=0.40, help="minimum fraction of dates that must be valid")
    parser.add_argument("--min-obs", type=int, default=5, help="minimum number of valid observations per pixel")
    parser.add_argument("--gmm-components", type=int, default=2, help="number of mixture components to fit")
    parser.add_argument("--probability-threshold", type=float, default=0.60, help="minimum crop-component posterior probability")
    parser.add_argument("--sample-cap", type=int, default=50000, help="maximum number of candidate pixels used to fit the GMM")
    parser.add_argument("--min-area-px", type=int, default=25, help="remove connected components smaller than this size")
    parser.add_argument("--seed", type=int, default=42, help="random seed used for sampling the GMM training set")
    return parser.parse_args()


def load_manifest(manifest_path, selected_aois=None):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    wanted = None
    if selected_aois:
        wanted = {name.strip().lower() for name in selected_aois.split(",") if name.strip()}

    repo_root = manifest_path.resolve().parents[2]
    grouped = {}
    seen = set()
    with manifest_path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            aoi = row["aoi"].strip().lower()
            if wanted is not None and aoi not in wanted:
                continue

            path = (repo_root / Path(row["path"])).resolve()
            if not path.exists():
                continue

            key = (aoi, row["date"], str(path).lower())
            if key in seen:
                continue
            seen.add(key)

            grouped.setdefault(aoi, []).append(
                SceneRecord(
                    aoi=aoi,
                    date=row["date"],
                    path=path,
                    cloud_pct=float(row["cloud_pct"]),
                    epsg=int(row["epsg"]),
                )
            )

    for aoi in grouped:
        grouped[aoi].sort(key=lambda rec: rec.date)
    return grouped


def masked_mean(arr, axis=0):
    valid = np.isfinite(arr)
    count = valid.sum(axis=axis)
    total = np.nansum(arr, axis=axis)
    out = total / np.maximum(count, 1)
    out = out.astype(np.float32, copy=False)
    out[count == 0] = np.nan
    return out


def masked_std(arr, axis=0):
    valid = np.isfinite(arr)
    count = valid.sum(axis=axis)
    total = np.nansum(arr, axis=axis)
    mean = total / np.maximum(count, 1)
    total_sq = np.nansum(arr * arr, axis=axis)
    var = (total_sq / np.maximum(count, 1)) - mean * mean
    var = np.maximum(var, 0.0)
    out = np.sqrt(var).astype(np.float32, copy=False)
    out[count == 0] = np.nan
    return out


def compute_ndvi_cube(sources, window):
    ndvi_layers = []
    valid_layers = []
    for src in sources:
        red = np.array(src.read(RED_BAND, window=window, boundless=True, fill_value=0), dtype=np.float32, copy=True)
        nir = np.array(src.read(NIR_BAND, window=window, boundless=True, fill_value=0), dtype=np.float32, copy=True)
        valid = np.array(src.read(VALID_BAND, window=window, boundless=True, fill_value=0), dtype=np.uint8, copy=True) > 0

        denom = nir + red
        ndvi = np.full(red.shape, np.nan, dtype=np.float32)
        good = valid & np.isfinite(red) & np.isfinite(nir) & (denom != 0)
        ndvi[good] = (nir[good] - red[good]) / denom[good]

        ndvi_layers.append(ndvi)
        valid_layers.append(good)

    return np.stack(ndvi_layers, axis=0), np.stack(valid_layers, axis=0)


def compute_features(ndvi_cube, valid_cube):
    obs_count = np.isfinite(ndvi_cube).sum(axis=0).astype(np.float32)
    valid_fraction = valid_cube.mean(axis=0).astype(np.float32)

    if np.any(np.isfinite(ndvi_cube)):
        ndvi_max = np.max(np.where(np.isfinite(ndvi_cube), ndvi_cube, -np.inf), axis=0)
        ndvi_min = np.min(np.where(np.isfinite(ndvi_cube), ndvi_cube, np.inf), axis=0)
        ndvi_max = ndvi_max.astype(np.float32, copy=False)
        ndvi_min = ndvi_min.astype(np.float32, copy=False)
        ndvi_max[obs_count == 0] = np.nan
        ndvi_min[obs_count == 0] = np.nan
    else:
        shape = ndvi_cube.shape[1:]
        ndvi_max = np.full(shape, np.nan, dtype=np.float32)
        ndvi_min = np.full(shape, np.nan, dtype=np.float32)

    ndvi_mean = masked_mean(ndvi_cube, axis=0)
    ndvi_std = masked_std(ndvi_cube, axis=0)
    ndvi_amp = ndvi_max - ndvi_min

    segments = np.array_split(np.arange(ndvi_cube.shape[0]), 3)
    early = masked_mean(ndvi_cube[segments[0]], axis=0) if len(segments[0]) else np.full(ndvi_cube.shape[1:], np.nan, dtype=np.float32)
    mid = masked_mean(ndvi_cube[segments[1]], axis=0) if len(segments[1]) else np.full(ndvi_cube.shape[1:], np.nan, dtype=np.float32)
    late = masked_mean(ndvi_cube[segments[2]], axis=0) if len(segments[2]) else np.full(ndvi_cube.shape[1:], np.nan, dtype=np.float32)

    peak_prominence = ndvi_max - 0.5 * (early + late)

    peak_index = np.argmax(np.where(np.isfinite(ndvi_cube), ndvi_cube, -np.inf), axis=0).astype(np.float32)
    peak_index[obs_count == 0] = np.nan
    if ndvi_cube.shape[0] > 1:
        peak_phase = peak_index / float(ndvi_cube.shape[0] - 1)
    else:
        peak_phase = np.zeros_like(peak_index, dtype=np.float32)

    features = np.stack(
        [
            obs_count,
            valid_fraction,
            ndvi_max,
            ndvi_min,
            ndvi_mean,
            ndvi_std,
            ndvi_amp,
            early,
            mid,
            late,
            peak_prominence,
            peak_phase,
        ],
        axis=-1,
    )
    return features


def candidate_mask(features, ndvi_threshold, amplitude_threshold, prominence_threshold, min_valid_fraction, min_obs):
    obs_count = features[..., 0]
    valid_fraction = features[..., 1]
    ndvi_max = features[..., 2]
    ndvi_amp = features[..., 6]
    peak_prominence = features[..., 10]

    return (
        np.isfinite(ndvi_max)
        & np.isfinite(ndvi_amp)
        & np.isfinite(peak_prominence)
        & (obs_count >= float(min_obs))
        & (valid_fraction >= float(min_valid_fraction))
        & (ndvi_max >= ndvi_threshold)
        & (ndvi_amp >= amplitude_threshold)
        & (peak_prominence >= prominence_threshold)
    )


def crop_component_index(scaler, gmm):
    means = scaler.inverse_transform(gmm.means_)
    ndvi_max = means[:, 2]
    ndvi_amp = means[:, 6]
    peak_prominence = means[:, 10]
    peak_phase = means[:, 11]

    score = 2.0 * ndvi_max + 1.5 * ndvi_amp + 1.5 * peak_prominence - 0.75 * np.abs(peak_phase - 0.5)
    return int(np.argmax(score))


def fit_gmm(samples, n_components, seed):
    scaler = SimpleStandardScaler()
    scaled = scaler.fit_transform(samples)

    n_components = max(1, min(int(n_components), samples.shape[0]))
    if n_components == 1:
        gmm = DiagonalGaussianMixture(n_components=1, random_state=seed)
        gmm.fit(scaled)
        return scaler, gmm, 0

    gmm = DiagonalGaussianMixture(n_components=n_components, random_state=seed, reg_covar=1e-6, max_iter=200)
    gmm.fit(scaled)
    return scaler, gmm, crop_component_index(scaler, gmm)


def collect_training_samples(sources, block_windows, args, rng):
    samples = []
    feature_count = None

    for _, window in block_windows:
        ndvi_cube, valid_cube = compute_ndvi_cube(sources, window)
        features = compute_features(ndvi_cube, valid_cube)
        candidate = candidate_mask(
            features,
            args.ndvi_threshold,
            args.amplitude_threshold,
            args.prominence_threshold,
            args.min_valid_fraction,
            args.min_obs,
        )

        flat_features = features.reshape(-1, features.shape[-1])
        finite_rows = np.all(np.isfinite(flat_features), axis=1)
        candidate_idx = np.flatnonzero(candidate.reshape(-1) & finite_rows)
        if candidate_idx.size == 0:
            continue

        feature_count = flat_features.shape[1]
        if candidate_idx.size > min(args.sample_cap, 4000):
            candidate_idx = rng.choice(candidate_idx, size=min(args.sample_cap, 4000), replace=False)

        samples.append(flat_features[candidate_idx])
        if sum(chunk.shape[0] for chunk in samples) >= args.sample_cap:
            break

    if not samples:
        if feature_count is None:
            feature_count = 12
        return np.empty((0, feature_count), dtype=np.float32)

    samples = np.concatenate(samples, axis=0)
    if samples.shape[0] > args.sample_cap:
        keep = rng.choice(samples.shape[0], size=args.sample_cap, replace=False)
        samples = samples[keep]
    return samples.astype(np.float32, copy=False)


def process_aoi(aoi, scenes, args, summary_writer):
    out_dir = Path(args.output) / aoi
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{aoi}_crop_mask.tif"

    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(scene.path)) for scene in scenes]
        reference = sources[0]
        height = reference.height
        width = reference.width
        profile = reference.profile.copy()
        block_windows = list(reference.block_windows(1))

        rng = np.random.default_rng(args.seed)
        samples = collect_training_samples(sources, block_windows, args, rng)

        if samples.shape[0] < 25:
            print(f"[{aoi}] insufficient crop-like samples for GMM; falling back to threshold mask")
            scaler = None
            gmm = None
            crop_idx = None
        else:
            scaler, gmm, crop_idx = fit_gmm(samples, args.gmm_components, args.seed)

        mask = np.zeros((height, width), dtype=np.uint8)

        for _, window in block_windows:
            ndvi_cube, valid_cube = compute_ndvi_cube(sources, window)
            features = compute_features(ndvi_cube, valid_cube)
            candidate = candidate_mask(
                features,
                args.ndvi_threshold,
                args.amplitude_threshold,
                args.prominence_threshold,
                args.min_valid_fraction,
                args.min_obs,
            )

            flat_features = features.reshape(-1, features.shape[-1])
            flat_candidate = candidate.reshape(-1)
            window_mask = np.zeros(flat_candidate.shape[0], dtype=np.uint8)

            if scaler is not None and gmm is not None and crop_idx is not None:
                finite_rows = flat_candidate & np.all(np.isfinite(flat_features), axis=1)
                if np.any(finite_rows):
                    scaled = scaler.transform(flat_features[finite_rows])
                    probs = gmm.predict_proba(scaled)[:, crop_idx].astype(np.float32)
                    selected = np.flatnonzero(finite_rows)[probs >= args.probability_threshold]
                    window_mask[selected] = 1
            else:
                window_mask[flat_candidate & np.all(np.isfinite(flat_features), axis=1)] = 1

            if args.min_area_px > 1:
                window_mask_2d = window_mask.reshape(window.height, window.width)
                window_mask_2d = sieve(window_mask_2d, size=args.min_area_px, connectivity=8)
                window_mask = window_mask_2d.reshape(-1).astype(np.uint8, copy=False)

            row_off = int(window.row_off)
            col_off = int(window.col_off)
            mask[row_off : row_off + window.height, col_off : col_off + window.width] = window_mask.reshape(window.height, window.width)

    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=0,
        compress="DEFLATE",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
    )

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask, 1)

    crop_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    crop_fraction = crop_pixels / total_pixels if total_pixels else 0.0

    summary_writer.writerow([
        aoi,
        len(scenes),
        samples.shape[0],
        crop_pixels,
        f"{crop_fraction:.6f}",
        f"{args.ndvi_threshold:.3f}",
        f"{args.amplitude_threshold:.3f}",
        f"{args.prominence_threshold:.3f}",
        f"{args.probability_threshold:.3f}",
        out_path.as_posix(),
    ])

    print(f"[{aoi}] wrote {out_path} ({crop_pixels} crop pixels, {crop_fraction:.2%})")


def main():
    args = parse_args()
    scenes_by_aoi = load_manifest(args.manifest, args.aois)
    if not scenes_by_aoi:
        raise SystemExit("No AOIs found in manifest.")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"

    with summary_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "aoi",
            "scene_count",
            "training_samples",
            "crop_pixels",
            "crop_fraction",
            "ndvi_threshold",
            "amplitude_threshold",
            "prominence_threshold",
            "probability_threshold",
            "path",
        ])

        for aoi, scenes in scenes_by_aoi.items():
            process_aoi(aoi, scenes, args, writer)

    print(f"\nDone. Summary -> {summary_path}")


if __name__ == "__main__":
    main()