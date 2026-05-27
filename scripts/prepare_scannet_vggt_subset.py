import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def read_pose(path: Path) -> np.ndarray | None:
    try:
        pose = np.loadtxt(path).astype(np.float64)
    except Exception:
        return None
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return None
    return pose


def image_quality(path: Path) -> tuple[float, float]:
    try:
        import cv2
    except ImportError:
        return 1.0, 1.0

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0.0, 0.0

    blur = float(cv2.Laplacian(image, cv2.CV_64F).var())
    exposure = float(np.mean((image > 8) & (image < 247)))
    return blur, exposure


def depth_valid_ratio(path: Path) -> float:
    if not path.exists():
        return 1.0

    try:
        import cv2
    except ImportError:
        return 1.0

    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return 0.0
    return float(np.mean(depth > 0))


def discover_frames(scene_dir: Path, args) -> list[dict]:
    color_dir = scene_dir / "color"
    pose_dir = scene_dir / "pose"
    depth_dir = scene_dir / "depth"

    frames = []
    for image_path in sorted(color_dir.iterdir(), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        frame_id = image_path.stem
        pose_path = pose_dir / f"{frame_id}.txt"
        pose = read_pose(pose_path)
        if pose is None:
            continue

        if args.min_blur > 0.0 or args.min_exposure > 0.0:
            blur, exposure = image_quality(image_path)
        else:
            blur, exposure = 1.0, 1.0
        if blur < args.min_blur or exposure < args.min_exposure:
            continue

        depth_path = depth_dir / f"{frame_id}.png"
        valid_depth = depth_valid_ratio(depth_path) if args.min_depth_valid > 0.0 else 1.0
        if valid_depth < args.min_depth_valid:
            continue

        frames.append(
            {
                "frame_id": frame_id,
                "image_path": image_path,
                "pose_path": pose_path,
                "depth_path": depth_path if depth_path.exists() else None,
                "pose": pose,
                "blur": blur,
                "exposure": exposure,
                "depth_valid": valid_depth,
            }
        )

    if not frames:
        raise RuntimeError(f"No usable frames found under {scene_dir}")
    return frames


def build_sampling_features(frames: list[dict], view_weight: float) -> np.ndarray:
    centers = np.stack([f["pose"][:3, 3] for f in frames], axis=0)
    forward = np.stack([f["pose"][:3, 2] for f in frames], axis=0)
    forward = forward / (np.linalg.norm(forward, axis=1, keepdims=True) + 1e-9)

    centers = (centers - centers.mean(axis=0, keepdims=True)) / (centers.std(axis=0, keepdims=True) + 1e-6)
    return np.concatenate([centers, forward * view_weight], axis=1)


def farthest_point_sample(features: np.ndarray, num_frames: int) -> list[int]:
    num_frames = min(num_frames, features.shape[0])
    center = features[:, :3].mean(axis=0)
    first = int(np.argmin(np.linalg.norm(features[:, :3] - center, axis=1)))
    selected = [first]
    min_dist = np.linalg.norm(features - features[first], axis=1)

    for _ in range(num_frames - 1):
        idx = int(np.argmax(min_dist))
        selected.append(idx)
        min_dist = np.minimum(min_dist, np.linalg.norm(features - features[idx], axis=1))

    return selected


def materialize_images(selected: list[dict], output_dir: Path, mode: str, overwrite: bool) -> None:
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    for frame in selected:
        src = frame["image_path"]
        dst = image_dir / src.name
        if dst.exists() or dst.is_symlink():
            if not overwrite:
                continue
            dst.unlink()

        if mode == "copy":
            shutil.copy2(src, dst)
        elif mode == "symlink":
            os.symlink(src, dst)
        else:
            raise ValueError(f"Unsupported materialize mode: {mode}")


def write_outputs(frames: list[dict], selected_indices: list[int], output_dir: Path, args) -> None:
    selected = [frames[i] for i in selected_indices]
    selected_sorted = sorted(selected, key=lambda f: int(f["frame_id"]) if f["frame_id"].isdigit() else f["frame_id"])

    output_dir.mkdir(parents=True, exist_ok=True)
    materialize_images(selected_sorted, output_dir, args.materialize, args.overwrite)

    train_names = [f"{frame['frame_id']}{frame['image_path'].suffix.lower()}" for frame in selected_sorted]
    (output_dir / "train_list.txt").write_text("\n".join(train_names) + "\n")
    (output_dir / "selected_frames.txt").write_text("\n".join(frame["frame_id"] for frame in selected_sorted) + "\n")

    metadata = {
        "source_scene_dir": str(args.scene_dir),
        "num_requested": args.num_frames,
        "num_candidates": len(frames),
        "num_selected": len(selected_sorted),
        "selection": "pose_farthest_point_sampling",
        "view_weight": args.view_weight,
        "materialize": args.materialize,
        "filters": {
            "min_blur": args.min_blur,
            "min_exposure": args.min_exposure,
            "min_depth_valid": args.min_depth_valid,
        },
        "frames": [
            {
                "frame_id": frame["frame_id"],
                "image": str(frame["image_path"]),
                "pose": str(frame["pose_path"]),
                "depth": str(frame["depth_path"]) if frame["depth_path"] else None,
                "blur": frame["blur"],
                "exposure": frame["exposure"],
                "depth_valid": frame["depth_valid"],
                "camera_center": frame["pose"][:3, 3].tolist(),
                "camera_forward": frame["pose"][:3, 2].tolist(),
            }
            for frame in selected_sorted
        ],
    }
    with open(output_dir / "selection_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Selected {len(selected_sorted)} frames from {len(frames)} candidates")
    print("Frame ids:", " ".join(frame["frame_id"] for frame in selected_sorted))
    print(f"Output dataset: {output_dir}")
    print(f"Next: python run_inference.py --dataset_path {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Prepare a small VGGT-ready ScanNet subset using pose-aware coverage sampling."
    )
    parser.add_argument(
        "--scene_dir",
        type=Path,
        default=Path("/home/rszhu/Lingzhen/SplatTalk/datasets/scannet/scanqa/scene0000_00"),
        help="ScanNet scene directory containing color/, pose/, and optionally depth/.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/scannet_vggt/scene0000_00_20"),
        help="VGGT-ready output dataset directory.",
    )
    parser.add_argument("--num_frames", type=int, default=20)
    parser.add_argument("--view_weight", type=float, default=0.75)
    parser.add_argument("--min_blur", type=float, default=0.0)
    parser.add_argument("--min_exposure", type=float, default=0.0)
    parser.add_argument("--min_depth_valid", type=float, default=0.0)
    parser.add_argument("--materialize", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = discover_frames(args.scene_dir.expanduser(), args)
    features = build_sampling_features(frames, args.view_weight)
    selected_indices = farthest_point_sample(features, args.num_frames)
    write_outputs(frames, selected_indices, args.output_dir.expanduser(), args)


if __name__ == "__main__":
    main()
