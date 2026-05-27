import argparse
import glob
import os

import cv2
from tqdm import tqdm


def find_rgb(rgb_dir, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        path = os.path.join(rgb_dir, stem + ext)
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser("Overlay PCA feature visualizations on RGB images")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--vis_dir",
        type=str,
        default="llava/dense_feature_pca_vis",
        help="PCA visualization directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument(
        "--rgb_dir",
        type=str,
        default="vggt_results/rgb",
        help="RGB directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="llava/dense_feature_pca_overlay",
        help="Output directory relative to dataset_path, or absolute path.",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Feature visualization opacity.")
    args = parser.parse_args()

    vis_dir = args.vis_dir
    if not os.path.isabs(vis_dir):
        vis_dir = os.path.join(args.dataset_path, vis_dir)

    rgb_dir = args.rgb_dir
    if not os.path.isabs(rgb_dir):
        rgb_dir = os.path.join(args.dataset_path, rgb_dir)

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(args.dataset_path, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    vis_files = sorted(glob.glob(os.path.join(vis_dir, "*_pca.png")))
    if not vis_files:
        raise FileNotFoundError(f"No *_pca.png files found in: {vis_dir}")

    print(f"Found {len(vis_files)} PCA visualization files")
    print(f"Saving overlays to: {output_dir}")

    missing = []
    for vis_path in tqdm(vis_files, desc="Overlaying"):
        name = os.path.basename(vis_path)
        stem = name.replace("_pca.png", "")
        rgb_path = find_rgb(rgb_dir, stem)
        if rgb_path is None:
            missing.append(stem)
            continue

        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        vis = cv2.imread(vis_path, cv2.IMREAD_COLOR)
        if rgb is None:
            missing.append(stem)
            continue
        if vis is None:
            raise ValueError(f"Failed to read PCA visualization: {vis_path}")

        if vis.shape[:2] != rgb.shape[:2]:
            vis = cv2.resize(vis, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        overlay = cv2.addWeighted(rgb, 1.0 - args.alpha, vis, args.alpha, 0.0)
        out_path = os.path.join(output_dir, f"{stem}_overlay.png")
        cv2.imwrite(out_path, overlay)

    if missing:
        print(f"Warning: missing RGB for {len(missing)} frames: {missing[:10]}")
    print("Done.")


if __name__ == "__main__":
    main()
