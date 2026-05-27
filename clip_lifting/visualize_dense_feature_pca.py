import argparse
import glob
import os

import cv2
import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm


def collect_feature_files(feature_dir):
    files = sorted(glob.glob(os.path.join(feature_dir, "*_dense.npy")))
    if not files:
        raise FileNotFoundError(f"No *_dense.npy files found in: {feature_dir}")
    return files


def sample_pixels(feature_files, max_samples, seed):
    rng = np.random.default_rng(seed)
    samples = []
    per_file = max(1, max_samples // len(feature_files))

    for path in tqdm(feature_files, desc="Sampling pixels"):
        feat = np.load(path, mmap_mode="r")
        if feat.ndim != 3:
            raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

        c, h, w = feat.shape
        n_pixels = h * w
        n = min(per_file, n_pixels)
        ids = rng.choice(n_pixels, size=n, replace=False)
        ys = ids // w
        xs = ids % w
        sampled = np.asarray(feat[:, ys, xs]).T.astype(np.float32)
        samples.append(sampled)

    return np.concatenate(samples, axis=0)


def fit_pca(feature_files, args):
    if args.global_pca:
        train_data = sample_pixels(feature_files, args.max_samples, args.seed)
        print(f"Fitting global PCA on sampled pixels: {train_data.shape}")
        pca = PCA(n_components=3, svd_solver="randomized", random_state=args.seed)
        pca.fit(train_data)
        print(f"Global PCA explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")
        return pca
    return None


def normalize_to_uint8(rgb, low_percentile=1.0, high_percentile=99.0):
    out = np.empty_like(rgb, dtype=np.float32)
    for ch in range(3):
        lo, hi = np.percentile(rgb[..., ch], [low_percentile, high_percentile])
        out[..., ch] = (rgb[..., ch] - lo) / (hi - lo + 1e-6)
    out = np.clip(out, 0.0, 1.0)
    return (out * 255).astype(np.uint8)


def transform_one(path, output_dir, pca, args):
    feat = np.load(path, mmap_mode="r")
    if feat.ndim != 3:
        raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

    c, h, w = feat.shape
    flat = np.asarray(feat).reshape(c, -1).T.astype(np.float32)

    if pca is None:
        local_pca = PCA(n_components=3, svd_solver="randomized", random_state=args.seed)
        rgb_flat = local_pca.fit_transform(flat)
    else:
        rgb_flat = pca.transform(flat)

    rgb = rgb_flat.reshape(h, w, 3)
    vis = normalize_to_uint8(rgb, args.low_percentile, args.high_percentile)

    stem = os.path.basename(path).replace("_dense.npy", "")
    out_path = os.path.join(output_dir, f"{stem}_pca.png")
    cv2.imwrite(out_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return out_path


def main():
    parser = argparse.ArgumentParser("Visualize dense features with PCA to RGB")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--feature_dir",
        type=str,
        default="llava/dense_features",
        help="Feature directory relative to dataset_path, or an absolute path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="llava/dense_feature_pca_vis",
        help="Output directory relative to dataset_path, or an absolute path.",
    )
    parser.add_argument(
        "--global_pca",
        action="store_true",
        help="Fit one PCA basis from sampled pixels and use it for all frames. "
             "Without this flag, each frame gets its own PCA basis.",
    )
    parser.add_argument("--max_samples", type=int, default=200000)
    parser.add_argument("--batch_size", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--low_percentile", type=float, default=1.0)
    parser.add_argument("--high_percentile", type=float, default=99.0)
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Optional limit for quick inspection.",
    )
    args = parser.parse_args()

    feature_dir = args.feature_dir
    if not os.path.isabs(feature_dir):
        feature_dir = os.path.join(args.dataset_path, feature_dir)

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(args.dataset_path, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    feature_files = collect_feature_files(feature_dir)
    if args.max_frames is not None:
        feature_files = feature_files[:args.max_frames]

    print(f"Found {len(feature_files)} dense feature files")
    print(f"Saving PCA visualizations to: {output_dir}")

    pca = fit_pca(feature_files, args)
    for path in tqdm(feature_files, desc="Rendering PCA RGB"):
        transform_one(path, output_dir, pca, args)

    print("Done.")


if __name__ == "__main__":
    main()
