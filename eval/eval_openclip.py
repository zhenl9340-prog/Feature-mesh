#!/usr/bin/env python
from __future__ import annotations

import json
import re
import os
import glob
import random
import time
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from tqdm import tqdm

# 替换: 不再使用 maskclip_onnx，改用 open_clip
try:
    import open_clip
except ImportError:
    assert False, "open_clip is not installed, install it with `pip install open-clip-torch`"

# 引入 LangSplat 的工具库 (只保留必要的引用)
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from utils import smooth

# ==============================================================================
# 1. PCA 解码 (保持原样，使用 sklearn CPU)
# ==============================================================================
def decode_pca(compressed_feat, pca):
    # 使用 CPU 进行 PCA 逆变换
    # compressed_feat shape: (H*W, n_components)
    restored_feat = pca.inverse_transform(compressed_feat)
    return restored_feat

# ==============================================================================
# 2. OpenCLIPFeaturizer (替换 MaskCLIPFeaturizer，接口完全对齐)
# ==============================================================================
class OpenCLIPFeaturizer(nn.Module):
    def __init__(self, device, clip_model_type="ViT-B-16", clip_model_pretrained="laion2b_s34b_b88k"):
        super().__init__()
        self.device = device
        print(f"Loading OpenCLIP ({clip_model_type}, {clip_model_pretrained}) on {self.device}...")
        model, _, _ = open_clip.create_model_and_transforms(
            clip_model_type,
            pretrained=clip_model_pretrained,
            precision="fp16",
        )
        model.eval()
        self.model = model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer(clip_model_type)

        for param in self.model.parameters():
            param.requires_grad = False

        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            self.neg_embeds = self._internal_encode_text(self.negatives)

    def _internal_encode_text(self, text_list):
        tokens = torch.cat([self.tokenizer(phrase) for phrase in text_list]).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            self.pos_embeds = self._internal_encode_text(self.positives)

    @torch.no_grad()
    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        """
        与原 MaskCLIPFeaturizer.get_relevancy 完全对齐，返回 shape (N,)。
        embed: (N, D) 已归一化的特征向量
        positive_id: 正样本短语的索引
        """
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)  # phrases x D
        output = torch.mm(embed, p.T)  # N x phrases
        positive_vals = output[..., positive_id : positive_id + 1]  # N x 1
        negative_vals = output[..., len(self.positives) :]  # N x N_neg
        repeated_pos = positive_vals.repeat(1, len(self.negatives))  # N x N_neg

        sims = torch.stack((repeated_pos, negative_vals), dim=-1)  # N x N_neg x 2
        softmax = torch.softmax(10 * sims, dim=-1)  # N x N_neg x 2
        best_id = softmax[..., 0].argmin(dim=1)  # N
        result = torch.gather(
            softmax, 1,
            best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2)
        )[:, 0, 0]  # N  —— 与原 MaskCLIP 版返回值一致
        return result

    def get_max_across_2D(self, feature_map: torch.Tensor):
        """与原 MaskCLIPFeaturizer.get_max_across_2D 完全一致。"""
        h, w, d = feature_map.shape
        flat_feat = feature_map.view(-1, d)
        n_phrases = len(self.positives)
        prompt_sims = []
        for j in range(n_phrases):
            probs = self.get_relevancy(flat_feat, j)
            prompt_sims.append(probs.view(h, w))
        return torch.stack(prompt_sims).unsqueeze(0)

# ==============================================================================
# 3. 数据加载 (保持不变)
# ==============================================================================
def get_logger(name, log_file=None, log_level=logging.INFO, file_mode='w'):
    logger = logging.getLogger(name)
    stream_handler = logging.StreamHandler()
    handlers = [stream_handler]
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        handlers.append(file_handler)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(log_level)
        logger.addHandler(handler)
    logger.setLevel(log_level)
    return logger

def read_mask_from_image(img_path: Path):
    """
    读取 mask 图片，支持 PNG (带 Alpha 通道) 和 JPG/JPEG。
    对于 JPG，通常需要进行二值化处理以消除压缩噪点。
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    
    if img is None:
        return None

    if len(img.shape) == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        mask = (alpha > 127).astype(np.uint8)
    elif len(img.shape) == 2:
        mask = (img > 127).astype(np.uint8)
    else:
        mask = (img.max(axis=2) > 127).astype(np.uint8)
        
    return mask

def eval_gt_png_data(gt_folder: Union[str, Path]) -> Tuple[Dict, Tuple[int, int]]:
    gt_folder = Path(gt_folder)
    gt_ann = defaultdict(lambda: defaultdict(dict))
    
    frame_dirs = sorted([d for d in gt_folder.iterdir() if d.is_dir()])
    
    h_img, w_img = 0, 0
    found_any = False
    processed_indices = set()

    print(f"Scanning GT folder: {gt_folder}")
    
    for f_dir in frame_dirs:
        dir_name = f_dir.name
        numbers = re.findall(r'\d+', dir_name)
        
        if not numbers:
            continue
            
        frame_idx = int(numbers[-1])
        
        if frame_idx in processed_indices:
            continue
        processed_indices.add(frame_idx)

        frame_key = f'{frame_idx:02d}'
        
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
        image_files = []
        for ext in extensions:
            image_files.extend(list(f_dir.glob(ext)))
        image_files = sorted(image_files)
        
        for img_path in image_files:
            label = img_path.stem 
            mask = read_mask_from_image(img_path)
            
            if mask is None:
                continue
            
            if h_img == 0:
                h_img, w_img = mask.shape[:2]

            gt_ann[frame_key][label]['mask'] = mask
            found_any = True

    if not found_any:
        print(f"Warning: No valid mask images found in {gt_folder}.")

    return gt_ann, (h_img, w_img)

# ==============================================================================
# 4. RGB 图片查找辅助函数 (保持不变)
# ==============================================================================

def find_rgb_image(rgb_dir: str, frame_key: str) -> Optional[np.ndarray]:
    """
    根据 frame_key (例如 '00', '01') 在 rgb_dir 中查找对应的 RGB 图片。
    支持多种常见命名模式和扩展名。
    返回 BGR 格式的 numpy 数组，找不到返回 None。
    """
    if not rgb_dir or not os.path.isdir(rgb_dir):
        return None

    frame_int = int(frame_key)
    
    # 常见命名候选列表
    candidates = [
        f"{frame_key}",                     # 00, 01
        f"{frame_int}",                     # 0, 1
        f"frame_{frame_int:05d}",           # frame_00000
        f"frame_{frame_int:04d}",           # frame_0000
        f"frame_{frame_key}",               # frame_00
        f"image_{frame_int:05d}",           # image_00000
        f"image_{frame_int:04d}",           # image_0000
        f"r_{frame_int}",                   # r_0
        f"{frame_int:05d}",                 # 00000
        f"{frame_int:04d}",                 # 0000
        f"{frame_int:03d}",                 # 000
    ]
    
    extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    
    for name in candidates:
        for ext in extensions:
            path = os.path.join(rgb_dir, name + ext)
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
    
    return None

# ==============================================================================
# 5. 热力图生成辅助函数 (保持不变)
# ==============================================================================

def generate_heatmap_overlay(heatmap_np: np.ndarray, 
                             rgb_image: np.ndarray, 
                             alpha: float = 0.5,
                             colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    将 [0, 1] 范围的 heatmap 上采样至 RGB 分辨率，着色后与原图融合。
    
    Args:
        heatmap_np: (H_feat, W_feat) float32, 值域 [0, 1]
        rgb_image:  (H_rgb, W_rgb, 3) uint8, BGR 格式
        alpha:      原图权重 (1 - alpha 为热力图权重)
        colormap:   OpenCV colormap 类型
    
    Returns:
        overlay: (H_rgb, W_rgb, 3) uint8, BGR 格式
    """
    h_rgb, w_rgb = rgb_image.shape[:2]
    
    # 上采样 heatmap 到 RGB 分辨率（双线性插值保证平滑）
    heatmap_resized = cv2.resize(heatmap_np, (w_rgb, h_rgb), interpolation=cv2.INTER_LINEAR)
    
    # 转为 uint8 并应用 colormap
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    
    # Alpha blend: overlay = alpha * rgb + (1 - alpha) * heatmap_color
    overlay = cv2.addWeighted(rgb_image, alpha, heatmap_color, 1.0 - alpha, 0)
    
    return overlay

# ==============================================================================
# 6. 核心计算 (保持不变，clip_model 现在是 OpenCLIPFeaturizer 实例)
# ==============================================================================

def compute_iou_and_save_mask(sem_map, 
                              clip_model, 
                              mask_save_dir: Path,
                              heatmap_save_dir: Path,
                              img_ann: Dict, 
                              rgb_image: Optional[np.ndarray] = None,
                              thresh: float = 0.5,
                              heatmap_alpha: float = 0.5) -> Dict[str, float]:
    """
    计算 IoU，保存 Mask，并（可选）生成热力图叠加在 RGB 图片上。
    
    Args:
        sem_map:           (H, W, D) 语义特征图
        clip_model:        OpenCLIPFeaturizer 实例
        mask_save_dir:     mask 保存目录
        heatmap_save_dir:  热力图保存目录
        img_ann:           该帧的 GT 标注 dict
        rgb_image:         原始 RGB 图片 (BGR, uint8)，None 则跳过热力图
        thresh:            二值化阈值
        heatmap_alpha:     原图在融合时的权重
        
    Returns:
        Dict[str, float]: {label_name: iou_value}
    """
    valid_map = clip_model.get_max_across_2D(sem_map)
    n_head, n_prompt, h_feat, w_feat = valid_map.shape
    
    iou_results = {}
    
    for k in range(n_prompt):
        raw_heatmap = valid_map[0][k]
        
        scale = 30
        kernel = np.ones((scale, scale)) / (scale ** 2)
        np_relev = raw_heatmap.cpu().numpy()
        avg_filtered = cv2.filter2D(np_relev, -1, kernel)
        avg_filtered = torch.from_numpy(avg_filtered).to(raw_heatmap.device)
        mixed_heatmap = 0.5 * (avg_filtered + raw_heatmap)
        
        output = mixed_heatmap
        output = output - torch.min(output)
        output = output / (torch.max(output) + 1e-9)
        output = output * (1.0 - (-1.0)) + (-1.0) 
        output = torch.clip(output, 0, 1)

        heatmap_np = output.cpu().numpy()
        
        mask_pred = (heatmap_np > thresh).astype(np.uint8)
        mask_pred = smooth(mask_pred)
        
        label_name = clip_model.positives[k]
        
        # ---------- 保存 Mask ----------
        save_path = mask_save_dir / f'{label_name}.png'
        if not save_path.parent.exists():
            save_path.parent.mkdir(exist_ok=True, parents=True)
        cv2.imwrite(str(save_path), mask_pred * 255)

        # ---------- 保存热力图叠加 ----------
        if rgb_image is not None:
            overlay = generate_heatmap_overlay(heatmap_np, rgb_image, alpha=heatmap_alpha)
            
            heatmap_path = heatmap_save_dir / f'{label_name}.png'
            if not heatmap_path.parent.exists():
                heatmap_path.parent.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(heatmap_path), overlay)

        # ---------- 计算 IoU ----------
        mask_gt = img_ann[label_name]['mask'].astype(np.uint8)
        
        if mask_gt.shape != mask_pred.shape:
            target_size = (mask_pred.shape[1], mask_pred.shape[0])
            mask_gt = cv2.resize(mask_gt, target_size, interpolation=cv2.INTER_NEAREST)

        intersection = np.sum(np.logical_and(mask_gt, mask_pred))
        union = np.sum(np.logical_or(mask_gt, mask_pred))
        iou = np.sum(intersection) / (np.sum(union) + 1e-6)
        
        iou_results[label_name] = iou

    return iou_results

# ==============================================================================
# 7. IoU 表格生成 (保持不变)
# ==============================================================================

def generate_iou_table(all_iou_records: Dict[str, Dict[str, float]]) -> Tuple[str, float]:
    """
    生成 ASCII 表格，并返回全局 mIoU。
    all_iou_records: { 'class_name': { 'frame_key': iou_value, ... }, ... }
    Returns:
        (table_string, global_miou)
    """
    if not all_iou_records:
        return "No IoU records found.", float('nan')

    all_frames = set()
    for cls_name, frames_dict in all_iou_records.items():
        all_frames.update(frames_dict.keys())
    
    sorted_frames = sorted(list(all_frames))
    sorted_classes = sorted(list(all_iou_records.keys()))
    
    max_cls_len = max([len(c) for c in sorted_classes] + [len("Class Name"), len("Overall Average")])
    col_width_cls = max_cls_len + 2
    col_width_frame = max([len(f"frame_{f}") for f in sorted_frames] + [10]) + 2
    col_width_miou = 10
    
    total_width = col_width_cls + len(sorted_frames) * (col_width_frame + 1) + (col_width_miou + 1) + 2
    separator = "=" * total_width
    dashed_line = "-" * total_width
    
    lines = []
    lines.append(separator)
    
    header = f"{'Class Name'.ljust(col_width_cls)}|"
    for f in sorted_frames:
        header += f"{f'frame_{f}'.center(col_width_frame)}|"
    header += f"{'mIoU'.center(col_width_miou)}"
    lines.append(header)
    lines.append(dashed_line)
    
    col_sums = defaultdict(float)
    col_counts = defaultdict(int)
    
    for cls_name in sorted_classes:
        row_str = f"{cls_name.ljust(col_width_cls)}|"
        cls_ious = []
        
        for f in sorted_frames:
            val = all_iou_records[cls_name].get(f, None)
            if val is not None:
                cell_str = f"{val:.4f}".center(col_width_frame)
                cls_ious.append(val)
                col_sums[f] += val
                col_counts[f] += 1
            else:
                cell_str = "-".center(col_width_frame)
            row_str += f"{cell_str}|"
            
        if cls_ious:
            row_avg = sum(cls_ious) / len(cls_ious)
            row_str += f"{row_avg:.4f}".center(col_width_miou)
        else:
            row_str += "-".center(col_width_miou)
            
        lines.append(row_str)
        
    lines.append(dashed_line)
    
    footer = f"{'Overall Average'.ljust(col_width_cls)}|"
    
    for f in sorted_frames:
        if col_counts[f] > 0:
            col_avg = col_sums[f] / col_counts[f]
            footer += f"{col_avg:.4f}".center(col_width_frame) + "|"
        else:
            footer += "-".center(col_width_frame) + "|"
            
    # 计算全局 mIoU: 每个类别 mIoU 的平均值
    row_avgs = []
    for cls_name in sorted_classes:
        vals = [all_iou_records[cls_name][f] for f in sorted_frames if f in all_iou_records[cls_name]]
        if vals:
            row_avgs.append(sum(vals) / len(vals))
            
    if row_avgs:
        global_avg = sum(row_avgs) / len(row_avgs)
        footer += f"{global_avg:.4f}".center(col_width_miou)
    else:
        global_avg = float('nan')
        footer += "-".center(col_width_miou)
        
    lines.append(footer)
    lines.append(separator)
    
    return "\n".join(lines), global_avg

# ==============================================================================
# 8. 主流程
# ==============================================================================

def evaluate(feat_dir, output_path, gt_folder, mask_thresh, pca_path, rgb_dir, heatmap_alpha,
             clip_model_type, clip_model_pretrained, logger):
    # 检查设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.warning("!!! WARNING: CUDA not available. Running on CPU. !!!")

    # 1. 读取 GT
    gt_ann, image_shape = eval_gt_png_data(Path(gt_folder))
    all_eval_keys = list(gt_ann.keys())
    
    # 2. 匹配特征文件
    valid_eval_keys = []
    print(f"Checking feature availability in {feat_dir}...")
    
    for key in all_eval_keys:
        npy_path_short = os.path.join(feat_dir, f"{key}.npy")
        npy_path_long = os.path.join(feat_dir, f"frame_{int(key):05d}.npy")
        npy_path_single = os.path.join(feat_dir, f"{int(key)}.npy")
        
        if os.path.exists(npy_path_short):
            valid_eval_keys.append((key, npy_path_short))
        elif os.path.exists(npy_path_long):
            valid_eval_keys.append((key, npy_path_long))
        elif os.path.exists(npy_path_single):
            valid_eval_keys.append((key, npy_path_single))
        else:
            print(f"Missing feature for frame {key}")

    valid_eval_keys = sorted(valid_eval_keys, key=lambda x: x[0])

    if not valid_eval_keys:
        logger.error(f"No valid feature files found in {feat_dir} matching GT frames!")
        return

    # 3. 加载 PCA 模型
    print(f"Loading PCA model from {pca_path}...")
    if not os.path.exists(pca_path):
        logger.error(f"PCA model not found at {pca_path}")
        return
    pca_model = joblib.load(pca_path)
    print("PCA model loaded successfully.")

    # 4. 加载 OpenCLIP（替换 MaskCLIP）
    clip_model = OpenCLIPFeaturizer(device,
                                    clip_model_type=clip_model_type,
                                    clip_model_pretrained=clip_model_pretrained)

    # 5. 检查 RGB 目录
    has_rgb = rgb_dir is not None and os.path.isdir(rgb_dir)
    if has_rgb:
        logger.info(f"RGB directory found: {rgb_dir}  -> heatmap overlays ENABLED")
    else:
        if rgb_dir is not None:
            logger.warning(f"RGB directory not found: {rgb_dir}  -> heatmap overlays DISABLED")
        else:
            logger.info("No --rgb_dir specified -> heatmap overlays DISABLED")

    all_iou_records = defaultdict(dict)

    # 6. 循环处理
    for key, npy_path in tqdm(valid_eval_keys):
        mask_save_dir = Path(output_path) / 'masks' / f'frame_{key}'
        heatmap_save_dir = Path(output_path) / 'heatmaps' / f'frame_{key}'
        
        compressed_feat_np = np.load(npy_path)
        h_feat, w_feat, n_comp = compressed_feat_np.shape
        
        flat_compressed = compressed_feat_np.reshape(-1, n_comp)
        decoded_feat_np = decode_pca(flat_compressed, pca_model)
        
        decoded_feat = torch.from_numpy(decoded_feat_np).to(device)
        decoded_feat = F.normalize(decoded_feat, dim=-1)
        sem_feat = decoded_feat.view(h_feat, w_feat, -1)
        
        img_ann = gt_ann[key]
        prompts = [k for k in img_ann.keys()]
        
        if not prompts:
            continue

        clip_model.set_positives(prompts)
        
        # 尝试加载对应的 RGB 图片
        rgb_image = None
        if has_rgb:
            rgb_image = find_rgb_image(rgb_dir, key)
            if rgb_image is None:
                logger.warning(f"  RGB image not found for frame {key}, skipping heatmap for this frame.")
        
        frame_iou_dict = compute_iou_and_save_mask(
            sem_map=sem_feat, 
            clip_model=clip_model, 
            mask_save_dir=mask_save_dir,
            heatmap_save_dir=heatmap_save_dir,
            img_ann=img_ann,
            rgb_image=rgb_image,
            thresh=mask_thresh,
            heatmap_alpha=heatmap_alpha
        )
        for label, iou in frame_iou_dict.items():
            all_iou_records[label][key] = iou

    # ====================================================================
    # 生成表格 + 获取全局 mIoU
    # ====================================================================
    table_str, overall_miou = generate_iou_table(all_iou_records)
    
    # 打印完整表格到控制台
    print("\n" + table_str + "\n")
    
    # 写入表格文件
    final_iou_path = os.path.join(output_path, 'final_iou.txt')
    with open(final_iou_path, 'w') as f:
        f.write(table_str)
    logger.info(f"Final IoU table saved to {final_iou_path}")

    # ====================================================================
    # 输出 summary（与 evaluate_sam_mask.py 对齐）
    # ====================================================================
    if not np.isnan(overall_miou):
        # 1) 打印到 stdout，供 bash 脚本 grep 解析
        print(f"Overall mIoU: {overall_miou:.4f}")

        # 2) 写入 final_miou.txt，供 bash 脚本直接读取
        final_miou_path = os.path.join(output_path, 'final_miou.txt')
        with open(final_miou_path, 'w') as f:
            f.write(f"{overall_miou:.4f}\n")
        logger.info(f"Overall mIoU: {overall_miou:.4f} -> saved to {final_miou_path}")
    else:
        print("Overall mIoU: N/A")
        logger.warning("Overall mIoU is NaN, skipping final_miou.txt")

    # 打印热力图保存位置提示
    if has_rgb:
        heatmap_root = os.path.join(output_path, 'heatmaps')
        if os.path.isdir(heatmap_root):
            n_heatmaps = sum(len(files) for _, _, files in os.walk(heatmap_root))
            logger.info(f"Heatmap overlays saved: {n_heatmaps} files under {heatmap_root}")
        else:
            logger.warning("Heatmap directory was not created (no RGB images matched?).")


def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

if __name__ == "__main__":
    seed_num = 42
    seed_everything(seed_num)
    
    parser = ArgumentParser(description="Evaluate VGGT rendered features with PNG Masks (OpenCLIP version)")
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset/scene")
    parser.add_argument('--feat_dir', type=str, required=True, help="Path to the folder containing .npy feature files")
    parser.add_argument("--output_dir", type=str, required=True, help="Root directory for output results")
    parser.add_argument("--label_folder", type=str, required=True, help="Path to the 'label' folder containing frame ID subfolders")
    parser.add_argument("--pca_model_path", type=str, required=True, help="Path to the pca_model.pkl file")
    parser.add_argument("--mask_thresh", type=float, default=0.4, help="Threshold for segmentation mask")
    parser.add_argument("--rgb_dir", type=str, default=None,
                        help="Path to the folder containing original RGB images (e.g. data/scene/images). "
                             "If provided, heatmap overlays will be generated alongside masks.")
    parser.add_argument("--heatmap_alpha", type=float, default=0.5,
                        help="Alpha weight for the original RGB image when blending with heatmap. "
                             "0.0 = pure heatmap, 1.0 = pure RGB. Default: 0.5")
    # OpenCLIP 相关参数
    parser.add_argument("--clip_model_type", type=str, default="ViT-B-16",
                        help="OpenCLIP model architecture (default: ViT-B-16)")
    parser.add_argument("--clip_model_pretrained", type=str, default="laion2b_s34b_b88k",
                        help="OpenCLIP pretrained weights (default: laion2b_s34b_b88k)")
    
    args = parser.parse_args()

    output_path = os.path.join(args.output_dir, args.dataset_name)
    os.makedirs(output_path, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(output_path, f'{timestamp}.log')
    logger = get_logger(f'{args.dataset_name}', log_file=log_file, log_level=logging.INFO)

    logger.info(f"Evaluating dataset: {args.dataset_name}")
    logger.info(f"Features from: {args.feat_dir}")
    logger.info(f"GT Masks from: {args.label_folder}")
    logger.info(f"PCA Model: {args.pca_model_path}")
    logger.info(f"OpenCLIP Model: {args.clip_model_type} / {args.clip_model_pretrained}")
    if args.rgb_dir:
        logger.info(f"RGB images from: {args.rgb_dir}")
        logger.info(f"Heatmap alpha: {args.heatmap_alpha}")

    evaluate(
        feat_dir=args.feat_dir,
        output_path=output_path,
        gt_folder=args.label_folder,
        mask_thresh=args.mask_thresh,
        pca_path=args.pca_model_path,
        rgb_dir=args.rgb_dir,
        heatmap_alpha=args.heatmap_alpha,
        clip_model_type=args.clip_model_type,
        clip_model_pretrained=args.clip_model_pretrained,
        logger=logger
    )