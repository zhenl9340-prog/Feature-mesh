import os
import glob
import cv2
import numpy as np
import torch
import argparse
import time
from natsort import natsorted # pip install natsort (用于文件名自然排序)
from vggt.utils.mcube_utils import marching_cubes_with_contraction
from typing import List
from tqdm import tqdm
import open3d as o3d
import trimesh
import json


class UnboundedTSDFFuser:
    def __init__(self, 
                 depth_maps: List[torch.Tensor], 
                 rgb_maps: List[torch.Tensor], 
                 w2c_matrices: List[torch.Tensor], 
                 intrinsics: List[torch.Tensor],
                 masks: List[torch.Tensor] = None,
                 device="cuda",
                 mode="rgb",
                 sdf_trunc_multiplier=15.0
                #  encode_mode=False
                 ):
        """
        :param depth_maps: List of [H, W] float32 tensors (metric depth)
        :param rgb_maps: List of [3, H, W] float32 tensors (0-1 range)
        :param c2w_matrices: List of [4, 4] Camera-to-World matrices
        :param intrinsics: List of [3, 3] Intrinsic matrices
        :param masks: List of [H, W] bool tensors (True = valid pixel)
        :param mode = mode
        """
        self.device = device
        self.depth_maps = [d.to(device) for d in depth_maps]
        self.rgb_maps = [f.to(device) for f in rgb_maps]
        self.w2cs = [c.to(device) for c in w2c_matrices]
        self.ks = [k.to(device) for k in intrinsics]
        self.mode = mode
        self.sdf_trunc_multiplier = float(sdf_trunc_multiplier)
        # self.encode_mode = encode_mode
        
        if masks is None:
            self.masks = [torch.ones_like(d, dtype=torch.bool) for d in self.depth_maps]
        else:
            self.masks = [m.to(device) for m in masks]
        
        self.estimate_bounding_sphere()

    def estimate_bounding_sphere(self):
        cam_centers = []
        for w2c in self.w2cs:
            # 求逆得到 c2w
            c2w = torch.inverse(w2c)
            cam_centers.append(c2w[:3, 3])
        
        cam_centers = torch.stack(cam_centers).cpu().numpy()
        center = np.mean(cam_centers, axis=0)
        dists = np.linalg.norm(cam_centers - center, axis=1)
        # 适当放大半径以覆盖场景
        self.radius = np.max(dists) * 1.2 
        self.center = torch.from_numpy(center).float().to(self.device)
        print(f"[Fuser] Scene Center: {self.center.cpu().numpy()}")
        print(f"[Fuser] Scene Radius: {self.radius:.2f}")

    def contract(self, x):
        mag = torch.linalg.norm(x, ord=2, dim=-1)[..., None]
        return torch.where(mag < 1, x, (2 - (1 / mag)) * (x / mag))

    def uncontract(self, y):
        mag = torch.linalg.norm(y, ord=2, dim=-1)[..., None]
        return torch.where(mag < 1, y, (1 / (2-mag) * (y/mag)))

    def compute_sdf_and_attributes_perframe(self, points, depth_map, rgb_map, mask_map, w2c, K, sample_attributes=True):
        """
        适配 UnboundedTSDFFuser 的每帧计算函数
        替代了原有的 project_points + 循环内的采样代码
        """
        H, W = depth_map.shape
 
        # 1. 投影 (原 project_points 的逻辑)
        # World -> Camera
        points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=-1)
        p_cam = points_h @ w2c.T 
        z_cam = p_cam[:, 2:3] # Z depth in camera space
        
        # Camera -> Pixel
        p_pix = p_cam[:, :3] @ K.T 
        u = p_pix[:, 0:1] / (p_pix[:, 2:3] + 1e-6)
        v = p_pix[:, 1:2] / (p_pix[:, 2:3] + 1e-6)
        
        # Pixel -> NDC [-1, 1]
        u_norm = (u / (W - 1)) * 2 - 1
        v_norm = (v / (H - 1)) * 2 - 1
        pix_coords = torch.cat([u_norm, v_norm], dim=-1) # [N, 2]
        
        # Visibility check
        in_view = (u_norm > -1) & (u_norm < 1) & (v_norm > -1) & (v_norm < 1) & (z_cam > 0)
        mask_proj = in_view.squeeze()

        # import ipdb; ipdb.set_trace()
        if not mask_proj.any():
            # import ipdb; ipdb.set_trace()
            return None, None, mask_proj

        # 2. 采样 (Grid Sample)
        grid = pix_coords[None, None, :, :] # [1, 1, N, 2]
        
        # import ipdb; ipdb.set_trace()
        # Sample Depth
        sampled_depth = torch.nn.functional.grid_sample(
            depth_map[None, None, ...], 
            grid, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        ).reshape(-1, 1)
        
        # # Sample Mask
        # sampled_mask = torch.nn.functional.grid_sample(
        #     mask_map[None, None, ...], 
        #     grid, 
        #     mode='bilinear', 
        #     padding_mode='border', 
        #     align_corners=True
        # ).reshape(-1, 1)
        
        sampled_attributes = None
        if sample_attributes:
            # Sample Attributes (RGB or Features)
            # 假设 rgb_map 是 [C, H, W]
            num_channels = rgb_map.shape[0]
            sampled_attributes = torch.nn.functional.grid_sample(
                rgb_map[None, ...], 
                grid, 
                mode='bilinear', 
                padding_mode='border', 
                align_corners=True
            ).reshape(num_channels, -1).T # [N, C]

        # 3. 计算 SDF
        sdf = sampled_depth - z_cam
        # import ipdb; ipdb.set_trace()
        
        # # 过滤无效深度
        # valid_depth = (sampled_depth > 1e-6) & (sampled_mask > 0.5)
        # mask_proj = mask_proj & valid_depth.flatten()

        return sdf, sampled_attributes, mask_proj

    def compute_unbounded_tsdf(self, samples, inv_contraction, voxel_size, num_channels, 
                               return_attributes=False): 

        # Contraction-aware truncation
        if inv_contraction is not None:
            mask_contracted = torch.linalg.norm(samples, dim=-1) > 1
            sdf_trunc = self.sdf_trunc_multiplier * voxel_size * torch.ones_like(samples[:, 0])
            sdf_trunc[mask_contracted] *= 1/(2 - torch.linalg.norm(samples, dim=-1)[mask_contracted].clamp(max=1.9))
            samples = inv_contraction(samples)
        else:
            sdf_trunc = self.sdf_trunc_multiplier * voxel_size
            
        tsdfs = torch.ones_like(samples[:, 0]) 
        weights = torch.zeros_like(samples[:, 0])
        
        attr_weights = torch.zeros_like(samples[:, 0]) 
        attributes = torch.zeros((samples.shape[0], num_channels), device=self.device) if return_attributes else None

        for i in range(len(self.depth_maps)):
            depth_map = self.depth_maps[i]
            rgb_map = self.rgb_maps[i]
            mask_map = self.masks[i].float() # 1.0 valid, 0.0 invalid
            w2c = self.w2cs[i]
            K = self.ks[i]

            if depth_map.ndim == 3:
                depth_map = depth_map.squeeze()

            sdf, new_attributes, mask_proj = self.compute_sdf_and_attributes_perframe(
                samples, 
                depth_map, 
                rgb_map, 
                mask_map, 
                w2c, 
                K,
                sample_attributes=return_attributes
            )

            if sdf is None:
                continue
                
            sdf = sdf.flatten()
            mask_proj = mask_proj & (sdf > -sdf_trunc)

            if not mask_proj.any():
                continue

            sdf_clamped = torch.clamp(sdf/ sdf_trunc, min=-1.0, max=1.0)[mask_proj]
            # --- 几何 (TSDF) 更新 ---
            # 几何更新依然使用标准的加权平均，因为背景也是几何的一部分
            w = weights[mask_proj]
            wp = w + 1
            tsdfs[mask_proj] = (tsdfs[mask_proj] * w + sdf_clamped) / wp
            weights[mask_proj] = wp
            
            if return_attributes :

                curr_attrs = new_attributes[mask_proj] # [N_valid, C]

                # 默认权重为 1.0 (适用于 color 和 feature)
                current_attr_w = torch.ones(curr_attrs.shape[0], device=self.device) 

                # 只有明确指定是 'mask' 模式时，才启用背景抑制
                if self.mode == 'mask':
                    # 假设 Channel 0 是背景类 (Background)
                    # 提取背景的概率 (One-hot 或者是 Softmax 后的概率)
                    prob_bg = curr_attrs[:, 0] 
                    
                    # 如果当前像素被判定为背景 (概率 > 0.5 或最大值是 index 0)
                    is_background = prob_bg > 0.5 
                    
                    # 给背景赋予极低的权重
                    # 这样做的目的是：如果其他帧认为这里是物体，那么物体的信息(权重1.0)会覆盖背景的信息(权重0.05)
                    bg_weight_penalty = 0.05 
                    current_attr_w[is_background] = bg_weight_penalty
                
                # 如果 self.mode 是 'rgb' 或 'feature'，则 current_attr_w 保持全 1.0

                # 执行加权平均更新
                w_a = attr_weights[mask_proj] # 历史累积权重
                wp_a = w_a + current_attr_w # 新的总权重

                # 融合公式: (Old_Attr * Old_Weight + New_Attr * New_Weight) / Total_Weight
                numerator = (attributes[mask_proj] * w_a[:, None] + curr_attrs * current_attr_w[:, None])
                denominator = wp_a[:, None] + 1e-6

                attributes[mask_proj] = numerator / denominator
               
                
                attr_weights[mask_proj] = wp_a
            
            

        if return_attributes:
            return tsdfs, attributes

        return tsdfs

    
    def extract_mesh(self, resolution=512):
        normalize = lambda x: (x - self.center) / self.radius
        unnormalize = lambda x: (x * self.radius) + self.center
        inv_contraction = lambda x: unnormalize(self.uncontract(x))

        N = resolution
        voxel_size = (self.radius * 2 / N)
        print(f"[Fuser] Voxel size: {voxel_size:.4f}, Resolution: {N}")
        print(f"[Fuser] SDF truncation multiplier: {self.sdf_trunc_multiplier:g}")

        if self.device == "cuda":
            torch.cuda.synchronize()
        t_tsdf_start = time.time()

        sdf_function = lambda x: self.compute_unbounded_tsdf(x, inv_contraction, voxel_size,num_channels=0, return_attributes=False)

        R = 1.9
        print(f"[Fuser] Using fixed bounding box radius R = {R}")
        
        print("[Fuser] Running Marching Cubes...")
        trimesh_mesh = marching_cubes_with_contraction(
            sdf=sdf_function,
            bounding_box_min=(-R, -R, -R),
            bounding_box_max=(R, R, R),
            level=0,
            resolution=N,
            inv_contraction=inv_contraction,
        )

        if self.device == "cuda":
            torch.cuda.synchronize()
        tsdf_time = time.time() - t_tsdf_start
        print(f"✅ TSDF fusion (geometry) completed in: {tsdf_time:.4f} seconds")

        print("[Fuser] Texturing mesh...")
        torch.cuda.empty_cache()

        if self.device == "cuda":
            torch.cuda.synchronize()
        t_feat_start = time.time()

        # 1. Create a new Open3D TriangleMesh object
        mesh = o3d.geometry.TriangleMesh()

        # 2. Assign vertices and triangles from the Trimesh object
        mesh.vertices = o3d.utility.Vector3dVector(trimesh_mesh.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(trimesh_mesh.faces)
        
        # It's good practice to compute normals for visualization and other operations
        mesh.compute_vertex_normals()

        num_channels = self.rgb_maps[0].shape[0]
        print("number of num_channels:", num_channels)
        print("Texturing mesh with features..")
 
        _, fused_attributes = self.compute_unbounded_tsdf(
            torch.tensor(np.asarray(mesh.vertices)).float().cuda(), 
            inv_contraction=None, 
            voxel_size=voxel_size, 
            num_channels=num_channels,
            return_attributes=True
        )

        attributes_np = fused_attributes.cpu().numpy()

        final_trimesh = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.triangles),
            process=False
        )

        # --- 可视化处理 ---
        if self.mode == 'rgb':
            # RGB 模式：直接赋值，范围 [0, 1]
            color_vis = np.clip(attributes_np, 0.0, 1.0)
            final_trimesh.visual.vertex_colors = (color_vis * 255).astype(np.uint8)
            
        elif self.mode == 'mask':
            # Mask 模式：C > 3，无法直接存为颜色。
            # 我们取 argmax 得到类别 ID，然后映射为随机颜色以便查看几何分割效果
            print("[Visual] Converting One-Hot probabilities to Class ID colors for visualization...")
            class_ids = np.argmax(attributes_np, axis=1) # [N]

            final_trimesh.vertex_attributes['object_id'] = class_ids.astype(np.int32)
            print(f"[Visual] Saved object_id as vertex attribute. Unique IDs: {np.unique(class_ids).tolist()}")
            
            # 生成一个固定的随机颜色表 (假设最多256类)
            np.random.seed(42)
            color_palette = np.random.randint(0, 255, (attributes_np.shape[1] + 1, 3))
            color_vis = color_palette[class_ids]
            
            final_trimesh.visual.vertex_colors = color_vis.astype(np.uint8)
            
        elif self.mode == 'feature':
            if attributes_np.shape[1] == 3:
                print("[Visual] Using 3D feature attributes as vertex colors.")
                color_vis = attributes_np.astype(np.float32).copy()
                for ch in range(3):
                    lo, hi = np.percentile(color_vis[:, ch], [1.0, 99.0])
                    color_vis[:, ch] = (color_vis[:, ch] - lo) / (hi - lo + 1e-6)
                color_vis = np.clip(color_vis, 0.0, 1.0)
                final_trimesh.visual.vertex_colors = (color_vis * 255).astype(np.uint8)
            else:
                # Feature 模式：C=512 等。通常无法直接看。
                # 用户主要依赖保存的 .npy 文件。
                print("[Visual] High-dim features detected. Mesh will be white in viewer.")


        if self.device == "cuda":
            torch.cuda.synchronize()
        feat_fusion_time = time.time() - t_feat_start
        print(f"✅ Feature fusion completed in: {feat_fusion_time:.4f} seconds")

        return attributes_np, final_trimesh, tsdf_time, feat_fusion_time

def load_train_stems(data_root):
    """
    读取 train_list.txt，返回训练集帧名的集合（不含扩展名）。
    支持每行一个文件名，格式如:
        frame_00001.png
        frame_00002.png
    或不带扩展名:
        frame_00001
        frame_00002
    """
    train_list_path = os.path.join(data_root, 'train_list.txt')
    if not os.path.exists(train_list_path):
        raise FileNotFoundError(
            f"train_list.txt not found at {train_list_path}. "
            f"Please provide a train_list.txt in the dataset root."
        )
    
    train_stems = set()
    with open(train_list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 去掉扩展名（如果有的话）
            stem = os.path.splitext(line)[0]
            train_stems.add(stem)
    
    print(f"[TrainList] Loaded {len(train_stems)} training frame stems from {train_list_path}")
    return train_stems

def load_dataset(data_root, downsample=1.0, device='cuda', mode='rgb', n_components=None, feature_dir=None):
    """
    加载数据并转换为 UnboundedTSDFFuser 需要的格式

    Args:
        data_root: 数据集根目录
        downsample: 下采样倍率 (例如 0.5 表示缩小一半)
        device: 设备 (本函数主要返回 CPU Tensor，但在后续处理可能用到)
        mode: 'rgb', 'feature', or 'mask'
    """
    print(f"Loading data from {data_root} | Mode: {mode}")

    train_stems = load_train_stems(data_root)

    rgb_dir = os.path.join(data_root, 'vggt_results/rgb')
    if feature_dir is not None and not os.path.isabs(feature_dir):
        feature_dir = os.path.join(data_root, feature_dir)
    elif feature_dir is None and n_components is not None:
        feature_dir = os.path.join(data_root, f'clip/dense_features_dim{n_components}')
    # feature_dir = os.path.join(data_root, f'clip/dense_features_auto_dim3')
    mask_dir = os.path.join(data_root, 'sam/object_mask_onehot')

    depth_dir = os.path.join(data_root, 'vggt_results/depth')
    pose_dir = os.path.join(data_root, 'vggt_results/pose')
    intr_dir = os.path.join(data_root, 'vggt_results/intrinsic')

    if mode == 'feature':
        if not os.path.exists(feature_dir):
            raise FileNotFoundError(f"Feature dir not found: {feature_dir}")
        print(f"[Feature] Loading dense feature maps from: {feature_dir}")
        target_files = natsorted(glob.glob(os.path.join(feature_dir, '*.npy')))
    elif mode == 'mask':
        if not os.path.exists(mask_dir):
            # 尝试兼容之前的命名习惯，如果没有 masks 文件夹，可能在 vggt_results/mask
            mask_dir_alt = os.path.join(data_root, 'vggt_results/mask')
            if os.path.exists(mask_dir_alt):
                mask_dir = mask_dir_alt
            else:
                raise FileNotFoundError(f"Mask dir not found: {mask_dir}")
        target_files = natsorted(glob.glob(os.path.join(mask_dir, '*.npy')))
    else: # rgb
        target_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.png')))
        if not target_files: 
            target_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))

    if not target_files:
        raise FileNotFoundError(f"No files found for mode {mode}")

    pose_files = natsorted(glob.glob(os.path.join(pose_dir, "*.txt")))
    intr_files = natsorted(glob.glob(os.path.join(intr_dir, "*.txt")))
    depth_files = natsorted(glob.glob(os.path.join(depth_dir, '*.png')))

    # valid_stems = set()
    
    # for f in target_files:
    #     # 获取文件名: 'frame_00003_dense_c3.npy'
    #     basename = os.path.basename(f)
    #     # 去掉扩展名: 'frame_00003_dense_c3'
    #     stem = os.path.splitext(basename)[0]
        
    #     if mode == 'feature' and "_dense" in stem:
    #         real_stem = stem.split('_dense')[0]
    #     elif mode == 'mask' and "_mask" in stem: # 假设mask文件可能叫 frame_001_mask.npy
    #         real_stem = stem.split('_mask')[0]
    #     else:
    #         real_stem = stem
    #     valid_stems.add(real_stem)

    # def filter_by_stem(file_list, valid_stems):
    #     """只保留文件名主干在 valid_stems 中的文件"""
    #     filtered = []
    #     for f in file_list:
    #         stem = os.path.splitext(os.path.basename(f))[0]
    #         if stem in valid_stems:
    #             filtered.append(f)
    #     return filtered

    # # 过滤 Depth, Pose, Intrinsic 以匹配 Color/Feature
    # print(f"Original counts - Depth: {len(depth_files)}, Pose: {len(pose_files)}")
    
    # depth_files = filter_by_stem(depth_files, valid_stems)
    # pose_files = filter_by_stem(pose_files, valid_stems)
    # intr_files = filter_by_stem(intr_files, valid_stems)
    
    # print(f"Filtered counts - Target: {len(target_files)}, Depth: {len(depth_files)}")

    def extract_stem(filepath, mode):
        """从文件路径提取帧名主干"""
        basename = os.path.basename(filepath)
        stem = os.path.splitext(basename)[0]
        if mode == 'feature' and "_dense" in stem:
            return stem.split('_dense')[0]
        elif mode == 'mask' and "_mask" in stem:
            return stem.split('_mask')[0]
        return stem

    # target 文件自身的 stems
    target_stems = set()
    for f in target_files:
        target_stems.add(extract_stem(f, mode))

    # 取交集：必须同时在 target 目录中存在 且 在训练集列表中
    valid_stems = target_stems & train_stems

    # 打印过滤信息
    excluded_test = target_stems - train_stems
    missing_in_target = train_stems - target_stems
    print(f"[Filter] Target files: {len(target_stems)}, Train list: {len(train_stems)}")
    print(f"[Filter] Valid (intersection): {len(valid_stems)}")
    if excluded_test:
        print(f"[Filter] Excluded {len(excluded_test)} test frames: {sorted(excluded_test)[:5]} ...")
    if missing_in_target:
        print(f"[Filter] {len(missing_in_target)} train frames not found in {mode} dir (ignored)")

    # ========== 过滤所有文件列表 ==========
    def filter_target_files(file_list, mode, valid_stems):
        """过滤 target 文件（需要用 extract_stem 处理特殊后缀）"""
        return [f for f in file_list if extract_stem(f, mode) in valid_stems]

    def filter_by_stem(file_list, valid_stems):
        """过滤 depth/pose/intrinsic 文件（文件名主干直接匹配）"""
        return [f for f in file_list if os.path.splitext(os.path.basename(f))[0] in valid_stems]

    target_files = filter_target_files(target_files, mode, valid_stems)
    depth_files = filter_by_stem(depth_files, valid_stems)
    pose_files = filter_by_stem(pose_files, valid_stems)
    intr_files = filter_by_stem(intr_files, valid_stems)

    print(f"[Filter] Final counts - Target: {len(target_files)}, Depth: {len(depth_files)}, "
          f"Pose: {len(pose_files)}, Intrinsic: {len(intr_files)}")

    # 安全检查：所有列表长度必须一致
    assert len(target_files) == len(depth_files) == len(pose_files) == len(intr_files), \
        (f"File count mismatch after filtering! "
         f"Target: {len(target_files)}, Depth: {len(depth_files)}, "
         f"Pose: {len(pose_files)}, Intrinsic: {len(intr_files)}")

    data_maps = []
    depth_maps = []
    w2cs = []
    intrinsics = []

    for i in tqdm(range(len(target_files)), desc="Reading files"):

        # --- 加载 Attribute 数据 ---
        if mode == 'feature':
            # 加载 Feature (C, H, W) -> 转置为 (H, W, C) 以便统一 resize 处理
            npy_data = np.load(target_files[i])
            img_data = npy_data.transpose(1, 2, 0) 
            
        elif mode == 'mask':
            # 加载 One-Hot Mask
            # 假设存储的是 uint8 或 bool, 形状 (H, W, Classes) 或 (Classes, H, W)
            # 建议存储时统一为 (H, W, C) 或者在这里做判断
            mask_data = np.load(target_files[i])
            
            # 兼容性处理：如果是 (C, H, W)，转为 (H, W, C)
            if mask_data.shape[0] < mask_data.shape[2]: 
                mask_data = mask_data.transpose(1, 2, 0)
                
            # 关键：转为 float32 才能进神经网络插值
            img_data = mask_data.astype(np.float32) 
            
        else: # rgb
            img = cv2.imread(target_files[i])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_data = img.astype(np.float32) / 255.0



    
        depth_raw = cv2.imread(depth_files[i], cv2.IMREAD_UNCHANGED)
        depth = depth_raw.astype(np.float32) / 1000.0 # mm -> meter

        w2c = np.loadtxt(pose_files[i])
        K = np.loadtxt(intr_files[i])

        # 缩放处理 (如果需要)
        if downsample != 1.0:
            H, W = img_data.shape[:2]
            new_H, new_W = int(H * downsample), int(W * downsample)

            img_data = cv2.resize(img_data, (new_W, new_H), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (new_W, new_H), interpolation=cv2.INTER_NEAREST)
            # mask = cv2.resize(mask.astype(float), (new_W, new_H), interpolation=cv2.INTER_NEAREST) > 0.5
            
            # 调整内参
            K[0, :] *= downsample
            K[1, :] *= downsample

        # 转换为 Tensor
         # 无论是 RGB 还是 Feature，此时 img_data 都是 (H, W, C)，我们需要 permute 回去
        data_tensor = torch.from_numpy(img_data).permute(2, 0, 1).float()
        depth_tensor = torch.from_numpy(depth).float()
        w2c_tensor = torch.from_numpy(w2c).float()
        K_tensor = torch.from_numpy(K).float()  

        data_maps.append(data_tensor)
        depth_maps.append(depth_tensor)
        # masks.append(mask_tensor)
        w2cs.append(w2c_tensor)
        intrinsics.append(K_tensor)

    return depth_maps, data_maps, w2cs, intrinsics


def main():
    t_total_start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--mode', type=str, default='rgb', choices=['rgb', 'feature', 'mask'], 
                        help="Fusion mode: 'rgb' for color, 'feature' for CLIP/DINO, 'mask' for one-hot segmentation")
    parser.add_argument('--n_components', type=int, default=None,
                        help="Number of PCA components (required only when --mode=feature)")
    parser.add_argument('--feature_dir', type=str, default=None,
                        help="Dense feature directory for --mode=feature. "
                             "Can be absolute or relative to dataset_path. "
                             "Default: clip/dense_features_dim{n_components}")
    parser.add_argument('--feature_name', type=str, default=None,
                        help="Optional name used in output files for feature mode, e.g. llava. "
                             "Default keeps existing output names.")
    parser.add_argument('--sdf_trunc_multiplier', type=float, default=15.0,
                        help="Multiplier for voxel_size when computing sdf_trunc. "
                             "Default 15.0 improves thin-surface hole filling on noisy FastVGGT depths.")
    args = parser.parse_args()

    if args.mode == 'feature' and args.n_components is None:
        parser.error("--n_components is required when --mode is 'feature'")

    data_root = args.dataset_path
    mode = args.mode
    device = "cuda" if torch.cuda.is_available() else "cpu"

    N_COMPONENTS = args.n_components

    depth_maps, data_maps, w2c_list, intrinsics = load_dataset(
        data_root,
        downsample=1.0,
        device=device,
        mode=mode,
        n_components=N_COMPONENTS,
        feature_dir=args.feature_dir,
        )
    print(f"Loaded {len(data_maps)} frames. Attribute shape: {data_maps[0].shape}")

    print("Data loaded. Initializing Fuser...")

    if device == "cuda":
        torch.cuda.synchronize()
    t_fus_start = time.time()

    fuser = UnboundedTSDFFuser(
        depth_maps=depth_maps,
        rgb_maps=data_maps,
        w2c_matrices=w2c_list,
        intrinsics=intrinsics,
        device=device,
        mode=mode,
        sdf_trunc_multiplier=args.sdf_trunc_multiplier
    )
    # import ipdb; ipdb.set_trace()
    print("Extracting mesh...")
    fused_attributes, mesh, tsdf_time, feat_fusion_time = fuser.extract_mesh(resolution=512)

    if device == "cuda":
        torch.cuda.synchronize()
    t_fus_end = time.time()
    fusion_time = t_fus_end - t_fus_start
    print(f"✅ Depth fusion completed in: {fusion_time:.4f} seconds")

    output_dir = f"{data_root}/mesh"
    # output_dir = f"{data_root}/mesh_auto"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    time_json = os.path.join(output_dir, "extract_mesh_time.json")
    with open(time_json, 'w') as f:
        json.dump({
            "tsdf_fusion_time": round(tsdf_time, 4),
            "feature_fusion_time": round(feat_fusion_time, 4),
            "total_fusion_time": round(fusion_time, 4)
        }, f, indent=2)
    print(f"Saved timing to {time_json}")

    trunc_suffix = ""
    if abs(args.sdf_trunc_multiplier - 15.0) > 1e-6:
        trunc_value = ("%g" % args.sdf_trunc_multiplier).replace(".", "p")
        trunc_suffix = f"_trunc{trunc_value}"

    if mode == 'feature':
        if args.feature_name:
            npy_name = f"fused_{args.feature_name}_{mode}_attributes_dim{N_COMPONENTS}{trunc_suffix}.npy"
            ply_name = f"fused_mesh_{args.feature_name}_{mode}_dim{N_COMPONENTS}{trunc_suffix}.ply"
        else:
            npy_name = f"fused_{mode}_attributes_dim{N_COMPONENTS}{trunc_suffix}.npy"
            ply_name = f"fused_mesh_{mode}_dim{N_COMPONENTS}{trunc_suffix}.ply"

        # npy_name = f"fused_{mode}_attributes_auto_dim3.npy"
        # ply_name = f"fused_mesh_{mode}_auto_dim3.ply"
    else:
        npy_name = f"fused_{mode}_attributes{trunc_suffix}.npy"
        ply_name = f"fused_mesh_{mode}{trunc_suffix}.ply"

    np.save(os.path.join(output_dir, npy_name), fused_attributes)
    print(f"Saved raw attributes to {npy_name}")

    # 保存 Mesh (PLY)
    save_path = os.path.join(output_dir, ply_name)
    print(f"Saving mesh to {save_path}...")
    mesh.export(save_path)

    print("Done!")

    t_total_end = time.time()
    total_time = t_total_end - t_total_start
    
    print("="*30)
    print(f"⏱️  Time Report:")
    print(f"   - Depth fusion Time: {fusion_time:.4f} s")
    print(f"   - Total Run Time: {total_time:.4f} s")
    print("="*30)

if __name__ == "__main__":
    # 确保安装了必要的库
    # pip install trimesh scikit-image opencv-python natsort tqdm
    main()
