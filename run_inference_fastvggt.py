import argparse
import glob
import json
import os
import re
import sys
import time
from typing import List

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from tqdm import tqdm


DEFAULT_FASTVGGT_ROOT = "/home/rszhu/Lingzhen/FastVGGT"
DEFAULT_FASTVGGT_CKPT = os.path.join(
    DEFAULT_FASTVGGT_ROOT, "ckpt", "model_tracker_fixed_e20.pt"
)
DEFAULT_OUTPUT_ROOT = (
    "/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction/data/scannet_fastvggt"
)


def add_fastvggt_to_path(fastvggt_root: str):
    fastvggt_root = os.path.abspath(fastvggt_root)
    if not os.path.isdir(fastvggt_root):
        raise FileNotFoundError(f"FastVGGT root not found: {fastvggt_root}")
    if fastvggt_root in sys.path:
        sys.path.remove(fastvggt_root)
    sys.path.insert(0, fastvggt_root)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def generate_grid_points(width: int, height: int, step: int = 32):
    xs = np.arange(step // 2, width, step)
    ys = np.arange(step // 2, height, step)
    xv, yv = np.meshgrid(xs, ys)
    pts = np.stack([xv.reshape(-1), yv.reshape(-1)], axis=-1).astype(np.float32)
    return torch.from_numpy(pts)


def save_results_for_fusion(
    out_dir, img_names, images_np, depths_np, intrinsics_np, extrinsics_np
):
    rgb_dir = os.path.join(out_dir, "rgb")
    depth_dir = os.path.join(out_dir, "depth")
    pose_dir = os.path.join(out_dir, "pose")
    intr_dir = os.path.join(out_dir, "intrinsic")

    ensure_dir(rgb_dir)
    ensure_dir(depth_dir)
    ensure_dir(pose_dir)
    ensure_dir(intr_dir)

    num_frames = images_np.shape[0]

    print(f"Saving {num_frames} frames to {out_dir}...")
    print("Note: Poses are saved as World-to-Camera (Extrinsics).")

    for i in tqdm(range(num_frames)):
        base_name = os.path.splitext(os.path.basename(img_names[i]))[0]

        img_tensor = images_np[i]
        img_vis = np.transpose(img_tensor, (1, 2, 0))
        img_vis = (img_vis * 255).clip(0, 255).astype(np.uint8)
        img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(rgb_dir, f"{base_name}.png"), img_vis)

        d_meter = depths_np[i].squeeze()
        d_mm = (d_meter * 1000.0).clip(0, np.iinfo(np.uint16).max).astype(np.uint16)
        cv2.imwrite(os.path.join(depth_dir, f"{base_name}.png"), d_mm)

        ext = extrinsics_np[i]
        w2c = np.eye(4)
        w2c[:3, :] = ext
        np.savetxt(os.path.join(pose_dir, f"{base_name}.txt"), w2c)

        intr = intrinsics_np[i]
        np.savetxt(os.path.join(intr_dir, f"{base_name}.txt"), intr)

    print("Done saving results.")


def save_point_cloud_to_ply(point_map, out_dir, filename, colors=None):
    if isinstance(point_map, torch.Tensor):
        point_map = point_map.detach().cpu().numpy()

    if colors is not None:
        if isinstance(colors, torch.Tensor):
            colors = colors.detach().cpu().numpy()
        if colors.max() <= 1.0:
            colors = (colors * 255).astype(np.uint8)
        else:
            colors = colors.astype(np.uint8)

    points_flat = point_map.reshape(-1, 3)
    valid_mask = ~np.isnan(points_flat).any(axis=1) & ~np.isinf(points_flat).any(axis=1)
    points_flat = points_flat[valid_mask]

    if colors is not None:
        colors_flat = colors.reshape(-1, 3)[valid_mask]
        vertex = np.empty(
            len(points_flat),
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ],
        )
        vertex["red"] = colors_flat[:, 0]
        vertex["green"] = colors_flat[:, 1]
        vertex["blue"] = colors_flat[:, 2]
    else:
        vertex = np.empty(
            len(points_flat), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")]
        )

    vertex["x"] = points_flat[:, 0]
    vertex["y"] = points_flat[:, 1]
    vertex["z"] = points_flat[:, 2]

    filepath = os.path.join(out_dir, filename)
    el = PlyElement.describe(vertex, "vertex")
    PlyData([el], text=False).write(filepath)
    print(f"Saved point cloud to {filepath} with {len(points_flat)} points.")


def natural_sort_key(path: str):
    name = os.path.basename(path)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def resolve_image_folder(dataset_path: str, image_dir_name: str) -> str:
    if image_dir_name != "auto":
        image_folder = os.path.join(dataset_path, image_dir_name)
        if not os.path.exists(image_folder):
            raise ValueError(f"Image folder not found: {image_folder}")
        return image_folder

    for candidate in ("images", "color"):
        image_folder = os.path.join(dataset_path, candidate)
        if os.path.isdir(image_folder):
            return image_folder

    raise ValueError(
        f"No image folder found under {dataset_path}. Expected `images/` or `color/`."
    )


def list_all_images(image_folder: str) -> List[str]:
    image_exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    image_paths = []
    for ext in image_exts:
        image_paths.extend(glob.glob(os.path.join(image_folder, ext)))
    return sorted(image_paths, key=natural_sort_key)


def collect_image_paths(
    dataset_path: str,
    image_dir_name: str = "auto",
    image_source: str = "all",
) -> List[str]:
    image_folder = resolve_image_folder(dataset_path, image_dir_name)
    print(f"Using image folder: {image_folder}")

    if image_source == "all":
        all_img_paths = list_all_images(image_folder)
        print(f"Using all images in image folder: {len(all_img_paths)}")
        return all_img_paths

    if image_source == "exclude_test":
        all_img_paths = list_all_images(image_folder)
        test_list_path = os.path.join(dataset_path, "test_list.txt")
        if os.path.exists(test_list_path):
            with open(test_list_path, "r") as f:
                test_stems = {
                    os.path.splitext(line.strip())[0]
                    for line in f
                    if line.strip()
                }
            before = len(all_img_paths)
            all_img_paths = [
                p for p in all_img_paths
                if os.path.splitext(os.path.basename(p))[0] not in test_stems
            ]
            print(
                f"Excluded {before - len(all_img_paths)} test images "
                f"({len(test_stems)} in test_list.txt), "
                f"using {len(all_img_paths)} images"
            )
        else:
            print(f"Warning: test_list.txt not found at {test_list_path}, using all images")
        return all_img_paths

    if image_source == "prioritize_test":
        all_img_paths = list_all_images(image_folder)
        test_list_path = os.path.join(dataset_path, "test_list.txt")
        test_stems = set()
        if os.path.exists(test_list_path):
            with open(test_list_path, "r") as f:
                test_stems = {
                    os.path.splitext(line.strip())[0]
                    for line in f
                    if line.strip()
                }
        test_paths = [
            p for p in all_img_paths
            if os.path.splitext(os.path.basename(p))[0] in test_stems
        ]
        non_test_paths = [
            p for p in all_img_paths
            if os.path.splitext(os.path.basename(p))[0] not in test_stems
        ]
        print(
            f"prioritize_test: {len(test_paths)} test + "
            f"{len(non_test_paths)} non-test = {len(all_img_paths)} total"
        )
        return test_paths + non_test_paths

    if not os.path.exists(image_folder):
        raise ValueError(f"Images folder not found: {image_folder}")

    train_list_path = os.path.join(dataset_path, "train_list.txt")
    test_list_path = os.path.join(dataset_path, "test_list.txt")

    all_img_paths = []

    if os.path.exists(train_list_path):
        with open(train_list_path, "r") as f:
            train_lines = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Found {len(train_lines)} images in train_list.txt")
        all_img_paths.extend([os.path.join(image_folder, name) for name in train_lines])
    else:
        print(f"Warning: train_list.txt not found at {train_list_path}")

    if os.path.exists(test_list_path):
        with open(test_list_path, "r") as f:
            test_lines = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Found {len(test_lines)} images in test_list.txt")
        all_img_paths.extend([os.path.join(image_folder, name) for name in test_lines])
    else:
        print(f"Warning: test_list.txt not found at {test_list_path}")

    if not all_img_paths:
        all_img_paths = list_all_images(image_folder)
        print(f"No train/test list entries found; discovered {len(all_img_paths)} images.")

    missing = [p for p in all_img_paths if not os.path.exists(p)]
    if missing:
        preview = "\n".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} listed images do not exist:\n{preview}")

    return all_img_paths


def resolve_output_dir(dataset_path: str, output_root: str) -> str:
    if output_root:
        scene_name = os.path.basename(dataset_path.rstrip("/"))
        return os.path.join(output_root, scene_name, "vggt_results")
    return os.path.join(dataset_path, "vggt_results")


def load_model(
    device,
    ckpt_path,
    merging,
    merge_ratio,
    vis_attn_map=False,
    enable_point=False,
    enable_track=False,
):
    from vggt.models.vggt import VGGT

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"FastVGGT checkpoint not found: {ckpt_path}")

    print("Loading FastVGGT model...")
    print(f"  checkpoint: {ckpt_path}")
    print(f"  merging: {merging}")
    print(f"  merge_ratio: {merge_ratio}")
    print(f"  enable_point: {enable_point}")
    print(f"  enable_track: {enable_track}")
    t_load_start = time.time()

    model = VGGT(
        enable_point=enable_point,
        enable_track=enable_track,
        merging=merging,
        merge_ratio=merge_ratio,
        vis_attn_map=vis_attn_map,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    incompat = model.load_state_dict(ckpt, strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        print(
            "Warning: checkpoint loaded with non-strict keys "
            f"(missing={len(incompat.missing_keys)}, "
            f"unexpected={len(incompat.unexpected_keys)})."
        )
        if incompat.missing_keys:
            print(f"  missing examples: {incompat.missing_keys[:5]}")
        if incompat.unexpected_keys:
            print(f"  unexpected examples: {incompat.unexpected_keys[:5]}")

    model = model.to(device).eval()

    t_load_end = time.time()
    print(f"Model loaded in {t_load_end - t_load_start:.2f}s")
    return model


def process_single_dataset(
    model,
    dataset_path,
    device,
    dtype,
    track=False,
    grid_step=32,
    preprocess_mode="crop",
    max_frames=None,
    image_dir_name="auto",
    image_source="all",
    output_root=DEFAULT_OUTPUT_ROOT,
    save_ply=False,
):
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    out_dir = resolve_output_dir(dataset_path, output_root)
    ensure_dir(out_dir)
    print(f"Saving outputs to: {out_dir}")

    all_img_paths = collect_image_paths(
        dataset_path,
        image_dir_name=image_dir_name,
        image_source=image_source,
    )
    if max_frames is not None and max_frames > 0 and len(all_img_paths) > max_frames:
        original_count = len(all_img_paths)
        if image_source == "prioritize_test":
            test_list_path = os.path.join(dataset_path, "test_list.txt")
            test_stems = set()
            if os.path.exists(test_list_path):
                with open(test_list_path, "r") as f:
                    test_stems = {
                        os.path.splitext(line.strip())[0]
                        for line in f if line.strip()
                    }
            test_paths = [
                p for p in all_img_paths
                if os.path.splitext(os.path.basename(p))[0] in test_stems
            ]
            non_test_paths = [
                p for p in all_img_paths
                if os.path.splitext(os.path.basename(p))[0] not in test_stems
            ]
            n_sample = max(max_frames - len(test_paths), 1)
            if len(non_test_paths) > n_sample:
                idx = np.linspace(0, len(non_test_paths) - 1, n_sample, dtype=int)
                non_test_paths = [non_test_paths[i] for i in idx]
            all_img_paths = sorted(test_paths + non_test_paths, key=natural_sort_key)
            print(
                f"prioritize_test: kept {len(test_paths)} test + "
                f"sampled {len(non_test_paths)} non-test = "
                f"{len(all_img_paths)} from {original_count}"
            )
        else:
            indices = np.linspace(0, original_count - 1, max_frames, dtype=int)
            all_img_paths = [all_img_paths[i] for i in indices]
            print(f"Uniformly sampled {len(all_img_paths)} images from {original_count} by --max_frames")

    if not all_img_paths:
        print("No images found. Skipping.")
        return {"inference_time": 0, "total_time": 0, "num_frames": 0}

    print(f"Total images to process: {len(all_img_paths)}")

    t_scene_start = time.time()

    images = load_and_preprocess_images(all_img_paths, mode=preprocess_mode).to(device)
    num_frames, _, height, width = images.shape

    patch_width = width // 14
    patch_height = height // 14
    model.update_patch_dimensions(patch_width, patch_height)
    print(f"Patch dimensions: {patch_width}x{patch_height} (image {width}x{height})")

    query_points = None
    if track:
        qp = generate_grid_points(width, height, step=grid_step).to(device)
        query_points = qp

    print("Starting FastVGGT inference...")

    if device == "cuda":
        torch.cuda.synchronize()
    t_inf_start = time.time()

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=dtype):
            pred = model(images, query_points=query_points, image_paths=all_img_paths)

    if device == "cuda":
        torch.cuda.synchronize()
    t_inf_end = time.time()

    inference_time = t_inf_end - t_inf_start
    print(f"Inference completed in: {inference_time:.4f} seconds")

    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        pred["pose_enc"], images.shape[-2:]
    )
    extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
    intrinsic = intrinsic.squeeze(0).float().cpu().numpy()

    depth = pred["depth"].squeeze(0).float().cpu().numpy()

    imgs_np = images.cpu().numpy()

    if save_ply:
        point_map = pred["world_points"].squeeze(0).float().cpu().numpy()
        point_map_by_unprojection = unproject_depth_map_to_point_map(
            depth, extrinsic, intrinsic
        )
        colors_for_ply = images.permute(0, 2, 3, 1)

        save_point_cloud_to_ply(
            point_map_by_unprojection,
            out_dir,
            "scene_unprojected.ply",
            colors=colors_for_ply,
        )
        save_point_cloud_to_ply(
            point_map,
            out_dir,
            "scene_predicted.ply",
            colors=colors_for_ply,
        )

    save_results_for_fusion(
        out_dir=out_dir,
        img_names=all_img_paths,
        images_np=imgs_np,
        depths_np=depth,
        intrinsics_np=intrinsic,
        extrinsics_np=extrinsic,
    )

    t_scene_end = time.time()
    scene_total_time = t_scene_end - t_scene_start

    print("=" * 30)
    print(f"Time Report for {os.path.basename(dataset_path)}:")
    print(f"   - Frames: {num_frames}")
    print(f"   - Inference Time: {inference_time:.4f} s")
    print(f"   - Scene Total Time: {scene_total_time:.4f} s")
    print("=" * 30)

    del images, pred
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "inference_time": inference_time,
        "total_time": scene_total_time,
        "num_frames": num_frames,
    }


def parse_merging(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "baseline", "off"}:
        return None
    return int(value)


def main():
    t_total_start = time.time()

    parser = argparse.ArgumentParser(
        description=(
            "Run FastVGGT on one or more datasets while preserving the original "
            "run_inference.py input/output format."
        )
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        nargs="+",
        required=True,
        help="One or more paths to dataset folders",
    )
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--grid_step", type=int, default=32)
    parser.add_argument(
        "--fastvggt_root",
        type=str,
        default=DEFAULT_FASTVGGT_ROOT,
        help="Path to the FastVGGT repository",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=DEFAULT_FASTVGGT_CKPT,
        help="FastVGGT/VGGT checkpoint path",
    )
    parser.add_argument(
        "--merging",
        type=parse_merging,
        default=0,
        help="Aggregator block index where global token merging starts. Use 'none' to disable.",
    )
    parser.add_argument(
        "--merge_ratio",
        type=float,
        default=0.9,
        help="Token merge ratio used by FastVGGT attention",
    )
    parser.add_argument(
        "--preprocess_mode",
        choices=["crop", "pad"],
        default="crop",
        help="Image preprocessing mode passed to FastVGGT load_and_preprocess_images",
    )
    parser.add_argument(
        "--image_dir_name",
        type=str,
        default="auto",
        help="Image subdirectory name. Use 'auto' to prefer images/ and then color/.",
    )
    parser.add_argument(
        "--image_source",
        choices=["all", "lists", "exclude_test", "prioritize_test"],
        default="all",
        help="Use all images in the image directory, or read train_list/test_list.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for outputs. Each dataset is saved as "
            "<output_root>/<scene_name>/vggt_results. Use an empty string to save "
            "next to the input dataset."
        ),
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Optional cap on the number of frames per dataset",
    )
    parser.add_argument(
        "--vis_attn_map",
        action="store_true",
        help="Save FastVGGT attention visualizations",
    )
    parser.add_argument(
        "--save_ply",
        action="store_true",
        help="Save scene_unprojected.ply and scene_predicted.ply. Disabled by default.",
    )
    args = parser.parse_args()

    add_fastvggt_to_path(args.fastvggt_root)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError(
            "FastVGGT inference requires CUDA for this script. "
            "Current torch.cuda.is_available() is False."
        )
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )

    model = load_model(
        device=device,
        ckpt_path=args.ckpt_path,
        merging=args.merging,
        merge_ratio=args.merge_ratio,
        vis_attn_map=args.vis_attn_map,
        enable_point=args.save_ply,
        enable_track=args.track,
    )

    all_results = {}
    for dpath in args.dataset_path:
        dname = os.path.basename(dpath.rstrip("/"))
        print(f"\n{'=' * 60}")
        print(f"Processing: {dname}")
        print(f"{'=' * 60}")
        result = process_single_dataset(
            model,
            dpath,
            device,
            dtype,
            track=args.track,
            grid_step=args.grid_step,
            preprocess_mode=args.preprocess_mode,
            max_frames=args.max_frames,
            image_dir_name=args.image_dir_name,
            image_source=args.image_source,
            output_root=args.output_root,
            save_ply=args.save_ply,
        )
        all_results[dname] = result

        time_file = os.path.join(resolve_output_dir(dpath, args.output_root), "inference_time.json")
        with open(time_file, "w") as f:
            json.dump(result, f, indent=2)

    t_total_end = time.time()
    print(f"\n{'=' * 60}")
    print("Summary (FastVGGT model loaded once)")
    print(f"{'=' * 60}")
    for name, res in all_results.items():
        print(
            f"  {name:20s}  frames={res['num_frames']:4d}  "
            f"inference={res['inference_time']:.2f}s  total={res['total_time']:.2f}s"
        )
    print(f"  {'Grand Total':20s}  {t_total_end - t_total_start:.2f}s")


if __name__ == "__main__":
    main()
