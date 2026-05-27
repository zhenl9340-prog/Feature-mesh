import argparse
import glob
import json
import os
import time

import joblib
import numpy as np
from sklearn.decomposition import IncrementalPCA, PCA
from tqdm import tqdm


def collect_feature_files(feature_dir):
    files = sorted(glob.glob(os.path.join(feature_dir, "*_dense.npy")))
    if not files:
        raise FileNotFoundError(f"No *_dense.npy files found in: {feature_dir}")
    return files


def sample_feature_pixels(feature_files, max_samples, seed):
    rng = np.random.default_rng(seed)
    per_file = max(1, max_samples // len(feature_files))
    samples = []

    for path in tqdm(feature_files, desc="Sampling PCA pixels"):
        feat = np.load(path, mmap_mode="r")
        if feat.ndim != 3:
            raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

        c, h, w = feat.shape
        n_pixels = h * w
        n = min(per_file, n_pixels)
        ids = rng.choice(n_pixels, size=n, replace=False)
        ys = ids // w
        xs = ids % w

        # (C,N) -> (N,C)
        sampled = np.asarray(feat[:, ys, xs]).T.astype(np.float32)
        samples.append(sampled)

    return np.concatenate(samples, axis=0)


def fit_sampled_pca(feature_files, n_components, max_samples, seed):
    train_data = sample_feature_pixels(feature_files, max_samples=max_samples, seed=seed)
    print(f"Fitting PCA on sampled pixels: {train_data.shape}")
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    pca.fit(train_data)
    return pca


def fit_incremental_pca(feature_files, n_components, batch_size):
    pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)

    for path in tqdm(feature_files, desc="Fitting IncrementalPCA"):
        feat = np.load(path, mmap_mode="r")
        if feat.ndim != 3:
            raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

        c, h, w = feat.shape
        flat = np.asarray(feat).reshape(c, -1).T.astype(np.float32)
        for start in range(0, flat.shape[0], batch_size):
            batch = flat[start:start + batch_size]
            if batch.shape[0] >= n_components:
                pca.partial_fit(batch)

    return pca


def transform_dense_feature(path, pca, output_dir, n_components, batch_size, save_dtype):
    feat = np.load(path, mmap_mode="r")
    if feat.ndim != 3:
        raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

    c, h, w = feat.shape
    flat = np.asarray(feat).reshape(c, -1).T.astype(np.float32)
    compressed = np.empty((flat.shape[0], n_components), dtype=np.float32)

    for start in range(0, flat.shape[0], batch_size):
        end = min(start + batch_size, flat.shape[0])
        compressed[start:end] = pca.transform(flat[start:end])

    dense_compressed = compressed.reshape(h, w, n_components).transpose(2, 0, 1)
    if save_dtype == "float16":
        dense_compressed = dense_compressed.astype(np.float16)
    elif save_dtype == "float32":
        dense_compressed = dense_compressed.astype(np.float32)
    else:
        raise ValueError(f"Unsupported save dtype: {save_dtype}")

    basename = os.path.basename(path)
    out_path = os.path.join(output_dir, basename)
    np.save(out_path, dense_compressed)
    return out_path, dense_compressed.shape


def resolve_path(dataset_path, path):
    if os.path.isabs(path):
        return path
    return os.path.join(dataset_path, path)


def main():
    parser = argparse.ArgumentParser("PCA-compress per-pixel dense feature maps")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--feature_dir",
        type=str,
        default="llava/dense_features",
        help="Input dense feature directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory relative to dataset_path, or absolute path. "
             "Default: llava/pca_dense_features_dim{n_components}",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="PCA model path relative to dataset_path, or absolute path. "
             "Default: llava/pca_model_dense_dim{n_components}.pkl",
    )
    parser.add_argument("--n_components", type=int, default=48)
    parser.add_argument(
        "--fit_mode",
        choices=["sampled", "incremental"],
        default="sampled",
        help="sampled fits PCA on sampled pixels; incremental scans all pixels.",
    )
    parser.add_argument("--max_samples", type=int, default=200000)
    parser.add_argument("--batch_size", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    t_start = time.time()

    feature_dir = resolve_path(args.dataset_path, args.feature_dir)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = f"llava/pca_dense_features_dim{args.n_components}"
    output_dir = resolve_path(args.dataset_path, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    model_path = args.model_path
    if model_path is None:
        model_path = f"llava/pca_model_dense_dim{args.n_components}.pkl"
    model_path = resolve_path(args.dataset_path, model_path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    feature_files = collect_feature_files(feature_dir)
    print(f"Found {len(feature_files)} dense feature files")
    print(f"Input: {feature_dir}")
    print(f"Output: {output_dir}")
    print(f"PCA model: {model_path}")

    if args.fit_mode == "sampled":
        pca = fit_sampled_pca(
            feature_files,
            n_components=args.n_components,
            max_samples=args.max_samples,
            seed=args.seed,
        )
    else:
        pca = fit_incremental_pca(
            feature_files,
            n_components=args.n_components,
            batch_size=args.batch_size,
        )

    print(
        f"PCA explained variance ratio sum "
        f"({args.n_components} dims): {float(np.sum(pca.explained_variance_ratio_)):.4f}"
    )
    joblib.dump(pca, model_path)

    output_shapes = {}
    for path in tqdm(feature_files, desc="Compressing dense features"):
        out_path = os.path.join(output_dir, os.path.basename(path))
        if args.skip_existing and os.path.exists(out_path):
            continue
        saved_path, shape = transform_dense_feature(
            path,
            pca=pca,
            output_dir=output_dir,
            n_components=args.n_components,
            batch_size=args.batch_size,
            save_dtype=args.save_dtype,
        )
        output_shapes[os.path.basename(saved_path)] = tuple(int(v) for v in shape)

    elapsed = time.time() - t_start
    metadata = {
        "feature_dir": feature_dir,
        "output_dir": output_dir,
        "model_path": model_path,
        "n_components": args.n_components,
        "fit_mode": args.fit_mode,
        "max_samples": args.max_samples,
        "batch_size": args.batch_size,
        "save_dtype": args.save_dtype,
        "elapsed_seconds": elapsed,
        "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "output_shape": "C,H,W",
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. PCA compression used {elapsed:.2f}s")


if __name__ == "__main__":
    main()
