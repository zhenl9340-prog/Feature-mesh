import os
import glob
import argparse
import numpy as np
import torch
import cv2
import time
import json
from typing import List
from tqdm import tqdm
from plyfile import PlyData, PlyElement
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.geometry import project_world_points_to_cam
from visual_util import segment_sky, download_file_from_url


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def write_ply(points_xyz: np.ndarray, colors_rgb_uint8: np.ndarray, filename: str):
    with open(filename, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points_xyz.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points_xyz, colors_rgb_uint8):
            f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def generate_grid_points(width: int, height: int, step: int = 32):
    xs = np.arange(step // 2, width, step)
    ys = np.arange(step // 2, height, step)
    xv, yv = np.meshgrid(xs, ys)
    pts = np.stack([xv.reshape(-1), yv.reshape(-1)], axis=-1).astype(np.float32)
    return torch.from_numpy(pts)


def save_results_for_fusion(out_dir, img_names, images_np, depths_np, intrinsics_np, extrinsics_np):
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
    print(f"Note: Poses are saved as World-to-Camera (Extrinsics).")

    for i in tqdm(range(num_frames)):
        base_name = os.path.splitext(os.path.basename(img_names[i]))[0]

        img_tensor = images_np[i]
        img_vis = np.transpose(img_tensor, (1, 2, 0))
        img_vis = (img_vis * 255).clip(0, 255).astype(np.uint8)
        img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(rgb_dir, f"{base_name}.png"), img_vis)

        d_meter = depths_np[i].squeeze()
        d_mm = (d_meter * 1000.0).astype(np.uint16)
        cv2.imwrite(os.path.join(depth_dir, f"{base_name}.png"), d_mm)

        ext = extrinsics_np[i]
        w2c = np.eye(4)
        w2c[:3, :] = ext
        np.savetxt(os.path.join(pose_dir, f"{base_name}.txt"), w2c)

        intr = intrinsics_np[i]
        np.savetxt(os.path.join(intr_dir, f"{base_name}.txt"), intr)

    print("Done saving results.")


def save_point__cloud_to_ply(point_map, out_dir, filename, colors=None):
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
        vertex = np.empty(len(points_flat), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        vertex['red'] = colors_flat[:, 0]
        vertex['green'] = colors_flat[:, 1]
        vertex['blue'] = colors_flat[:, 2]
    else:
        vertex = np.empty(len(points_flat), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])

    vertex['x'] = points_flat[:, 0]
    vertex['y'] = points_flat[:, 1]
    vertex['z'] = points_flat[:, 2]

    filepath = os.path.join(out_dir, filename)
    el = PlyElement.describe(vertex, 'vertex')
    PlyData([el], text=False).write(filepath)
    print(f"Saved point cloud to {filepath} with {len(points_flat)} points.")


def visualize_cv2(img, points_2d, save_path):
    if img is None:
        return
    h, w, _ = img.shape
    for x, y in points_2d:
        ix, iy = int(x), int(y)
        if 0 <= ix < w and 0 <= iy < h:
            cv2.circle(img, (ix, iy), 3, (0, 0, 255), -1)
    cv2.imwrite(save_path, img)
    print(f"Saved to {save_path}")


def load_model(device, dtype):
    """加载 VGGT 模型（只调用一次）"""
    print("Loading VGGT model...")
    t_load_start = time.time()

    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model = model.to(device).eval()

    t_load_end = time.time()
    print(f"✅ Model loaded in {t_load_end - t_load_start:.2f}s")
    return model


def process_single_dataset(model, dataset_path, device, dtype, track=False, grid_step=32):
    """
    对单个数据集执行推理和保存。
    返回一个 dict，包含推理时间等信息。
    """
    out_dir = os.path.join(dataset_path, "vggt_results")
    ensure_dir(out_dir)

    image_folder = os.path.join(dataset_path, "images")
    if not os.path.exists(image_folder):
        raise ValueError(f"Images folder not found: {image_folder}")

    train_list_path = os.path.join(dataset_path, "train_list.txt")
    test_list_path = os.path.join(dataset_path, "test_list.txt")

    all_img_paths = []

    if os.path.exists(train_list_path):
        with open(train_list_path, 'r') as f:
            train_lines = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Found {len(train_lines)} images in train_list.txt")
        all_img_paths.extend([os.path.join(image_folder, name) for name in train_lines])
    else:
        print(f"⚠️  train_list.txt not found at {train_list_path}")

    if os.path.exists(test_list_path):
        with open(test_list_path, 'r') as f:
            test_lines = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Found {len(test_lines)} images in test_list.txt")
        all_img_paths.extend([os.path.join(image_folder, name) for name in test_lines])
    else:
        print(f"⚠️  test_list.txt not found at {test_list_path}")

    if not all_img_paths:
        print("❌ No images found. Skipping.")
        return {"inference_time": 0, "total_time": 0}

    print(f"🚀 Total images to process: {len(all_img_paths)}")

    t_scene_start = time.time()

    # Load images
    images = load_and_preprocess_images(all_img_paths).to(device)
    S, C, H, W = images.shape

    # Optional query points for tracking
    query_points = None
    if track:
        qp = generate_grid_points(W, H, step=grid_step).to(device)
        query_points = qp

    print("Starting inference...")

    if device == "cuda":
        torch.cuda.synchronize()
    t_inf_start = time.time()

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            pred = model(images, query_points=query_points)

    if device == "cuda":
        torch.cuda.synchronize()
    t_inf_end = time.time()

    inference_time = t_inf_end - t_inf_start
    print(f"✅ Inference completed in: {inference_time:.4f} seconds")

    # Decode cameras
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
    intrinsic = intrinsic.squeeze(0).float().cpu().numpy()

    depth = pred["depth"].squeeze(0).float().cpu().numpy()
    point_map = pred["world_points"].squeeze(0).float().cpu().numpy()
    point_map_by_unprojection = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)

    imgs_np = images.cpu().numpy()
    colors_for_ply = images.permute(0, 2, 3, 1)

    save_point__cloud_to_ply(
        point_map_by_unprojection, out_dir, "scene_unprojected.ply", colors=colors_for_ply
    )
    save_point__cloud_to_ply(
        point_map, out_dir, "scene_predicted.ply", colors=colors_for_ply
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
    print(f"⏱️  Time Report for {os.path.basename(dataset_path)}:")
    print(f"   - Inference Time: {inference_time:.4f} s")
    print(f"   - Scene Total Time: {scene_total_time:.4f} s")
    print("=" * 30)

    # 释放 GPU 显存，防止累积
    del images, pred, colors_for_ply
    torch.cuda.empty_cache()

    return {
        "inference_time": inference_time,
        "total_time": scene_total_time,
    }


def main():
    t_total_start = time.time()

    parser = argparse.ArgumentParser(
        description="Run VGGT on one or more datasets (model loaded only once)"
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
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16
    )

    # ========== 只加载一次模型 ==========
    model = load_model(device, dtype)

    # ========== 逐个场景推理 ==========
    all_results = {}
    for dpath in args.dataset_path:
        dname = os.path.basename(dpath.rstrip("/"))
        print(f"\n{'='*60}")
        print(f"👉 Processing: {dname}")
        print(f"{'='*60}")
        result = process_single_dataset(
            model, dpath, device, dtype,
            track=args.track, grid_step=args.grid_step,
        )
        all_results[dname] = result

        # 把推理时间写到文件，方便 bash 脚本读取
        time_file = os.path.join(dpath, "vggt_results", "inference_time.json")
        with open(time_file, "w") as f:
            json.dump(result, f, indent=2)

    # ========== 汇总 ==========
    t_total_end = time.time()
    print(f"\n{'='*60}")
    print(f"📊 Summary (model loaded once)")
    print(f"{'='*60}")
    for name, res in all_results.items():
        print(f"  {name:20s}  inference={res['inference_time']:.2f}s  total={res['total_time']:.2f}s")
    print(f"  {'Grand Total':20s}  {t_total_end - t_total_start:.2f}s")


if __name__ == "__main__":
    main()