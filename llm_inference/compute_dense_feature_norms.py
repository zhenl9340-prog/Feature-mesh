import argparse
import glob
import json
import os
import time

import numpy as np
from tqdm import tqdm


def resolve_path(dataset_path, path):
    if os.path.isabs(path):
        return path
    return os.path.join(dataset_path, path)


def main():
    parser = argparse.ArgumentParser("Compute per-patch L2 norm maps for dense feature maps.")
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument(
        "--feature_dir",
        required=True,
        help="Input dense feature directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output norm-map directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    feature_dir = resolve_path(args.dataset_path, args.feature_dir)
    output_dir = resolve_path(args.dataset_path, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    feature_files = sorted(glob.glob(os.path.join(feature_dir, "*_dense.npy")))
    if not feature_files:
        raise FileNotFoundError(f"No *_dense.npy files found in: {feature_dir}")

    t_start = time.time()
    output_shapes = {}
    for path in tqdm(feature_files, desc="Computing dense feature norms"):
        out_path = os.path.join(output_dir, os.path.basename(path))
        if args.skip_existing and os.path.exists(out_path):
            continue

        feat = np.load(path, mmap_mode="r")
        if feat.ndim != 3:
            raise ValueError(f"Expected feature shape (C,H,W), got {feat.shape}: {path}")

        norms = np.linalg.norm(np.asarray(feat).astype(np.float32), axis=0, keepdims=True)
        norms = np.maximum(norms, args.eps)
        if args.save_dtype == "float16":
            norms = norms.astype(np.float16)
        else:
            norms = norms.astype(np.float32)

        np.save(out_path, norms)
        output_shapes[os.path.basename(out_path)] = tuple(int(v) for v in norms.shape)

    metadata = {
        "feature_dir": feature_dir,
        "output_dir": output_dir,
        "save_dtype": args.save_dtype,
        "eps": args.eps,
        "elapsed_seconds": time.time() - t_start,
        "output_shape": "1,H,W",
        "output_shapes": output_shapes,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. Wrote {len(feature_files)} norm maps to: {output_dir}")


if __name__ == "__main__":
    main()
