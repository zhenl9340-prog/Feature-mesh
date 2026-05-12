import os
import glob
import argparse
import numpy as np
import torch
import cv2
import trimesh
import matplotlib.pyplot as plt
from natsort import natsorted
from tqdm import tqdm
from PIL import Image

# PyTorch3D imports
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer
)
from pytorch3d.ops import interpolate_face_attributes


class MeshIDRenderer:
    def __init__(self, mesh_path, vertex_features, device='cuda'):
        self.device = device

        print(f"Loading mesh from {mesh_path}...")
        mesh_data = trimesh.load(mesh_path, process=False)
        if isinstance(mesh_data, trimesh.Scene):
            mesh_data = mesh_data.dump(concatenate=True)

        self.vertices = torch.from_numpy(mesh_data.vertices).float().to(device)
        self.faces = torch.from_numpy(mesh_data.faces).long().to(device)

        self.features = torch.from_numpy(vertex_features).float().to(device)

        if self.features.shape[0] != self.vertices.shape[0]:
            raise ValueError(f"Mismatch! Vertices: {self.vertices.shape[0]}, Features: {self.features.shape[0]}")

        self.num_classes = self.features.shape[1]
        print(f"Mesh loaded. Vertices: {len(self.vertices)}, Num Classes (IDs): {self.num_classes}")

        self.pytorch_mesh = Meshes(verts=[self.vertices], faces=[self.faces])

    def render_id_map(self, w2c_pose, K, H, W):
        w2c_tensor = torch.from_numpy(w2c_pose).float().to(self.device)
        convert_mat = torch.diag(torch.tensor([-1., -1., 1., 1.], device=self.device))
        w2c_p3d = convert_mat @ w2c_tensor

        R_in = w2c_p3d[:3, :3].T.unsqueeze(0)
        T_in = w2c_p3d[:3, 3].unsqueeze(0)

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        cameras = PerspectiveCameras(
            device=self.device,
            R=R_in, T=T_in,
            focal_length=torch.tensor([[fx, fy]], dtype=torch.float32, device=self.device),
            principal_point=torch.tensor([[cx, cy]], dtype=torch.float32, device=self.device),
            image_size=torch.tensor([[H, W]], dtype=torch.float32, device=self.device),
            in_ndc=False
        )

        raster_settings = RasterizationSettings(
            image_size=(H, W),
            blur_radius=0.0,
            faces_per_pixel=1,
        )

        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
        fragments = rasterizer(self.pytorch_mesh)

        faces_features = self.features[self.faces]

        pixel_features = interpolate_face_attributes(
            fragments.pix_to_face,
            fragments.bary_coords,
            faces_features
        )

        prob_map = pixel_features[0, :, :, 0, :]
        mask_valid = fragments.pix_to_face[0, :, :, 0] >= 0
        id_map = torch.argmax(prob_map, dim=-1)

        return id_map, mask_valid, prob_map


def get_prompt_to_id(dataset_path):
    """返回 prompt -> mesh object ID 列表的映射字典，每个 prompt 对应一个 ID 列表"""
    if 'figurines' in dataset_path:
        return {
            "green apple": [12],
            "green toy chair": [27],
            "old camera": [8],
            "porcelain hand": [19],
            "red apple": [25],
            "red toy chair": [26],
            "pink ice cream": [15],
            "bag": [16],
            "jake": [14],
            "toy elephant": [11],
        }
    elif 'ramen' in dataset_path:
        return {
            "bowl": [9],
            "chopsticks": [3],
            "napkin": [11],
            "nori": [4],
            "plate": [13],
            "sake cup": [3],
            "glass of water": [8],
        }
    elif 'teatime' in dataset_path:
        return {
            "apple": [23],
            "bag of cookies": [13],
            "coffee mug": [24],
            "paper napkin": [14],
            "plate": [26],
            "sheep": [12],
            "bear": [22],
            "tea in a glass": [15],
        }
    elif 'waldo_kitchen' in dataset_path:
        return {
            "knife": [30, 7, 38],
            "ottolenghi": [19],
            "pour-over vessel": [23],
            "toaster": [39],
            "yellow desk": [24],
            "plastic ladle": [8],
            "pot": [34],
            "refrigerator": [3],
            "cabinet": [21],
            "ketchup": [32],
            "dark cup": [34],
            "sink": [22],
        }
    elif 'bed' in dataset_path:
        return {
            "banana": [3],
            "black leather shoe": [5],
            "camera": [2],
            "hand": [1],
            "red bag": [6],
            "white sheet": [4],
        }
    elif 'bench' in dataset_path:
        return {
            "dressing doll": [7],
            "green grape": [5],
            "mini offroad car": [4],
            "orange cat": [6],
            "pebbled concrete wall": [1],
            "Portuguese egg tart": [3],
            "wood": [2],
        }    
    elif 'lawn' in dataset_path:
        return {
            "black headphone": [5],
            "green lawn": [1],
            "hand soap": [4],
            "New York Yankees cap": [2],
            "red apple": [3],
            "stapler": [6],
        }
    elif 'office_desk' in dataset_path:
        return {
            "blue partition": [1],
            "book": [5],
            "desktop": [6],
            "pocket tissues": [2],
            "red bull drink": [3],
            "white keyboard": [4],
        }
    elif 'table' in dataset_path:
        return {
            "beige mug": [5],
            "black shoe": [4],
            "GPU card": [6],
            "lime wall": [2, 8],
            "Miku statue": [1],
            "wooden ukulele": [3],
        }
    else:
        print(f"Warning: No predefined prompt-to-id mapping for dataset: {dataset_path}")
        return {}


def visualize_id_map_colored(id_map_tensor, valid_mask_tensor, num_classes):
    id_map_np = id_map_tensor.cpu().numpy()
    valid_mask_np = valid_mask_tensor.cpu().numpy()

    np.random.seed(42)
    color_palette = np.random.randint(0, 255, (num_classes + 1, 3), dtype=np.uint8)
    vis_img = np.zeros((id_map_np.shape[0], id_map_np.shape[1], 3), dtype=np.uint8)
    vis_img[valid_mask_np] = color_palette[id_map_np[valid_mask_np]]

    return vis_img


def main():
    parser = argparse.ArgumentParser(description="Render mesh binary masks matching gt_sam structure")
    parser.add_argument('--dataset_path', type=str, required=True, help="Path to the dataset root")
    parser.add_argument('--output_dir', type=str, default="sam/render_sam_mask", help="Output directory name")
    parser.add_argument('--gt_dir_name', type=str, default="sam/gt_sam", help="GT mask directory name")
    parser.add_argument('--save_id_map', action='store_true', help="Also save full ID map visualization")
    parser.add_argument('--save_vis', action='store_true', help="Save overlay visualization")
    parser.add_argument('--vis_alpha', type=float, default=0.6, help="Alpha for visualization overlay")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ========== 1. Prompt -> ID 映射 ==========
    prompt_to_id = get_prompt_to_id(args.dataset_path)
    if not prompt_to_id:
        print("Error: prompt_to_id mapping is empty. Exiting.")
        return

    print("Prompt -> Object ID mapping:")
    for prompt, oid_list in prompt_to_id.items():
        print(f"  '{prompt}' -> {oid_list}")

    # ========== 2. 加载 Mesh ==========
    mesh_path = os.path.join(args.dataset_path, "mesh", "fused_mesh_mask.ply")
    feature_path = os.path.join(args.dataset_path, "mesh", "fused_mask_attributes.npy")

    if not os.path.exists(mesh_path):
        print(f"Error: Mesh not found at {mesh_path}")
        return

    if os.path.exists(feature_path):
        print(f"Loading vertex features from {feature_path}...")
        vertex_features = np.load(feature_path)
    else:
        print(f"Feature .npy not found. Attempting to load object_id from PLY...")
        mesh_data = trimesh.load(mesh_path, process=False)
        if isinstance(mesh_data, trimesh.Scene):
            mesh_data = mesh_data.dump(concatenate=True)
        if 'object_id' not in mesh_data.vertex_attributes:
            print("Error: No object_id attribute and no .npy file.")
            return
        object_ids = mesh_data.vertex_attributes['object_id']
        num_classes = int(object_ids.max()) + 1
        vertex_features = np.eye(num_classes, dtype=np.float32)[object_ids]

    renderer = MeshIDRenderer(mesh_path, vertex_features, device=device)

    # ========== 3. 加载文件列表 ==========
    rgb_dir = os.path.join(args.dataset_path, 'vggt_results/rgb')
    pose_dir = os.path.join(args.dataset_path, 'vggt_results/pose')
    intr_dir = os.path.join(args.dataset_path, 'vggt_results/intrinsic')
    gt_dir = os.path.join(args.dataset_path, args.gt_dir_name)

    if not os.path.exists(gt_dir):
        print(f"Error: GT directory not found at {gt_dir}")
        return

    all_rgb_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.png')))
    if not all_rgb_files:
        all_rgb_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))

    if not all_rgb_files:
        print("Error: No RGB images found.")
        return

    # 建立 stem -> (rgb, pose, intr) 的索引，方便按帧名查找
    stem_to_paths = {}
    for r in all_rgb_files:
        stem = os.path.splitext(os.path.basename(r))[0]
        pose_path = os.path.join(pose_dir, f"{stem}.txt")
        intr_path = os.path.join(intr_dir, f"{stem}.txt")
        if os.path.exists(pose_path) and os.path.exists(intr_path):
            stem_to_paths[stem] = (r, pose_path, intr_path)
        else:
            print(f"Warning: Missing pose/intrinsic for '{stem}', skipping.")

    print(f"Matched {len(stem_to_paths)} frames with complete rgb+pose+intrinsic.")

    # ========== 4. 从 test_list.txt 获取测试帧 ==========
    test_list_path = os.path.join(args.dataset_path, "test_list.txt")
    if os.path.exists(test_list_path):
        print(f"Loading test frames from {test_list_path}...")
        with open(test_list_path, 'r') as f:
            test_stems = [os.path.splitext(line.strip())[0] for line in f.readlines() if line.strip()]
        test_stems = natsorted(test_stems)
        print(f"Found {len(test_stems)} test frames in test_list.txt")
    else:
        # fallback: 使用 gt_dir 中存在的帧目录
        print(f"test_list.txt not found. Using frames from {gt_dir}")
        test_stems = natsorted([
            d for d in os.listdir(gt_dir)
            if os.path.isdir(os.path.join(gt_dir, d))
        ])
        print(f"Found {len(test_stems)} frames in gt_dir")

    # ========== 5. 创建输出目录 ==========
    output_root = os.path.join(args.dataset_path, args.output_dir)
    os.makedirs(output_root, exist_ok=True)

    if args.save_id_map:
        os.makedirs(os.path.join(output_root, "id_map_vis"), exist_ok=True)

    # ========== 6. 渲染循环 ==========
    total_rendered = 0
    total_skipped = 0

    for stem in tqdm(test_stems, desc="Rendering test frames"):
        # --- 检查该帧是否在我们的数据中 ---
        if stem not in stem_to_paths:
            print(f"Warning: Frame '{stem}' not found in rgb/pose/intr files. Skipping.")
            continue

        rgb_path, pose_path, intr_path = stem_to_paths[stem]

        # --- 检查 gt_sam 中该帧有哪些 prompt ---
        gt_frame_dir = os.path.join(gt_dir, stem)
        if not os.path.exists(gt_frame_dir):
            print(f"Warning: GT frame dir {gt_frame_dir} not found. Skipping.")
            continue

        # 获取 gt_sam/{frame}/ 下所有文件，提取 prompt 名
        gt_files = glob.glob(os.path.join(gt_frame_dir, '*'))
        gt_prompts = {}
        for f in gt_files:
            basename = os.path.basename(f)
            if basename.startswith('.'):
                continue
            prompt_name = os.path.splitext(basename)[0]  # e.g. "green apple"
            ext = os.path.splitext(basename)[1]           # e.g. ".jpg"
            gt_prompts[prompt_name] = ext

        if not gt_prompts:
            continue

        # --- 筛选：只处理在 prompt_to_id 映射中存在的 prompt ---
        prompts_to_render = []
        for prompt_name, ext in gt_prompts.items():
            if prompt_name in prompt_to_id:
                prompts_to_render.append((prompt_name, prompt_to_id[prompt_name], ext))
            else:
                total_skipped += 1

        if not prompts_to_render:
            continue

        # --- 读取帧数据 ---
        w2c = np.loadtxt(pose_path)
        K = np.loadtxt(intr_path)
        image_bgr = cv2.imread(rgb_path)
        H, W = image_bgr.shape[:2]

        # --- 渲染 ID Map（每帧只需渲染一次）---
        rendered_id_map, valid_mask, _ = renderer.render_id_map(w2c, K, H, W)

        # 可选：保存 ID Map 可视化
        if args.save_id_map:
            id_vis = visualize_id_map_colored(rendered_id_map, valid_mask, renderer.num_classes)
            cv2.imwrite(
                os.path.join(output_root, "id_map_vis", f"{stem}.png"),
                cv2.cvtColor(id_vis, cv2.COLOR_RGB2BGR)
            )

        # --- 创建与 gt_sam 相同的输出帧目录 ---
        frame_output_dir = os.path.join(output_root, stem)
        os.makedirs(frame_output_dir, exist_ok=True)

        if args.save_vis:
            frame_vis_dir = os.path.join(frame_output_dir, "vis")
            os.makedirs(frame_vis_dir, exist_ok=True)

        # --- 对该帧中每个需要的 prompt 生成二值化 mask ---
        for prompt_name, oid_list, gt_ext in prompts_to_render:
            # 对 oid_list 中的所有 ID 取并集，生成二值化 mask
            obj_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            for oid in oid_list:
                obj_mask = obj_mask | (rendered_id_map == oid)
            # 只保留有效区域
            obj_mask = obj_mask & valid_mask

            mask_np = obj_mask.cpu().numpy().astype(np.uint8) * 255

            # 保存为与 GT 相同的文件名格式（同扩展名）
            save_filename = f"{prompt_name}{gt_ext}"
            save_path = os.path.join(frame_output_dir, save_filename)

            if gt_ext.lower() in ['.jpg', '.jpeg']:
                cv2.imwrite(save_path, mask_np)
            else:
                Image.fromarray(mask_np).save(save_path)

            total_rendered += 1

            # 可选：保存叠加可视化
            if args.save_vis and mask_np.max() > 0:
                vis_img = image_bgr.copy()
                colored_overlay = np.zeros_like(vis_img)
                colored_overlay[:, :, 1] = 255

                mask_bool = mask_np > 0
                vis_img[mask_bool] = cv2.addWeighted(
                    vis_img[mask_bool], 1 - args.vis_alpha,
                    colored_overlay[mask_bool], args.vis_alpha, 0
                )
                cv2.imwrite(os.path.join(frame_vis_dir, f"{prompt_name}.jpg"), vis_img)

    # ========== 7. 输出统计 ==========
    print("\n" + "=" * 60)
    print(f"Done! Results saved to: {output_root}")
    print(f"Total masks rendered: {total_rendered}")
    print(f"Prompts skipped (not in mapping): {total_skipped}")
    print(f"\nOutput structure matches gt_sam:")
    print(f"  {args.output_dir}/")

    # 列出实际生成的目录
    rendered_frames = natsorted([
        d for d in os.listdir(output_root)
        if os.path.isdir(os.path.join(output_root, d)) and d != "id_map_vis"
    ])
    for frame_name in rendered_frames:
        frame_dir = os.path.join(output_root, frame_name)
        masks = [f for f in os.listdir(frame_dir) if not f.startswith('.') and f != 'vis']
        print(f"  ├── {frame_name}/")
        for m in natsorted(masks):
            print(f"  │   ├── {m}")

    print("=" * 60)


if __name__ == "__main__":
    main()