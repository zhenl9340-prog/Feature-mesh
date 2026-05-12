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

# 假设 maskclip_onnx 已安装
import maskclip_onnx

# 引入 LangSplat 的工具库 (只保留必要的引用)
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from utils import smooth

# ===== NEW: 尝试从 utils 导入 polygon_to_mask / stack_mask，不可用则提供 fallback =====
try:
    from utils import polygon_to_mask, stack_mask
except ImportError:
    def polygon_to_mask(shape, segmentation):
        """将 segmentation polygon 列表转为二值 mask。"""
        mask = np.zeros(shape, dtype=np.uint8)
        if segmentation is None:
            return mask
        for seg in segmentation:
            pts = np.array(seg, dtype=np.float64).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def stack_mask(mask1, mask2):
        """合并两个二值 mask（逻辑或）。"""
        return np.logical_or(mask1, mask2).astype(np.uint8)
# ===== END NEW =====


# ==============================================================================
# 1. PCA 解码 (保持原样，使用 sklearn CPU)
# ==============================================================================
def decode_pca(compressed_feat, pca):
    restored_feat = pca.inverse_transform(compressed_feat)
    return restored_feat

# ==============================================================================
# 2. MaskCLIPFeaturizer (保持不变)
# ==============================================================================
class MaskCLIPFeaturizer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        print(f"Loading MaskCLIP (ViT-B/16) on {self.device}...")
        self.model, self.preprocess = maskclip_onnx.clip.load(
            "ViT-B/16",
            download_root=os.getenv('TORCH_HOME', os.path.join(os.path.expanduser('~'), '.cache', 'torch'))
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            self.neg_embeds = self._internal_encode_text(self.negatives)
        
    def _internal_encode_text(self, text_list):
        tokens = maskclip_onnx.clip.tokenize(text_list).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            self.pos_embeds = self._internal_encode_text(self.positives)

    @torch.no_grad()
    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)
        output = torch.mm(embed, p.T)
        positive_vals = output[..., positive_id : positive_id + 1]
        negative_vals = output[..., len(self.positives) :]
        repeated_pos = positive_vals.repeat(1, len(self.negatives))
        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(10 * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        return torch.gather(softmax, 1, best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[:, 0, 0]

    def get_max_across_2D(self, feature_map: torch.Tensor):
        h, w, d = feature_map.shape
        flat_feat = feature_map.view(-1, d)
        n_phrases = len(self.positives)
        prompt_sims = []
        for j in range(n_phrases):
            probs = self.get_relevancy(flat_feat, j)
            prompt_sims.append(probs.view(h, w))
        return torch.stack(prompt_sims).unsqueeze(0)

# ==============================================================================
# 3. 数据加载 — PNG mask GT (保持不变)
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
# 3b. ===== NEW: 数据加载 — LERF JSON GT (含 bbox) =====
# ==============================================================================
def eval_gt_json_data(json_folder: Union[str, Path]) -> Tuple[Dict, Tuple[int, int]]:
    """
    读取 LERF 格式 JSON 标注，提取 bbox 和 mask。
    
    JSON 文件结构:
        {
            "info": {"height": H, "width": W, "name": "..."},
            "objects": [
                {"category": "label", "bbox": [x1,y1,x2,y2], "segmentation": [...]},
                ...
            ]
        }
    文件名: frame_*.json
    
    Returns:
        json_ann: { frame_key(02d): { label: { 'bboxes': np.array(N,4), 'mask': np.array(H,W) } } }
        (h_orig, w_orig): JSON 中标注的原始图像分辨率
    """
    json_folder = Path(json_folder)
    gt_json_paths = sorted(glob.glob(str(json_folder / 'frame_*.json')))

    if not gt_json_paths:
        print(f"Warning: No frame_*.json files found in {json_folder}")
        return {}, (0, 0)

    json_ann = {}
    h_orig, w_orig = 0, 0

    print(f"Scanning JSON GT folder: {json_folder} ({len(gt_json_paths)} files)")

    for js_path in gt_json_paths:
        img_ann = defaultdict(dict)
        with open(js_path, 'r') as f:
            gt_data = json.load(f)

        h, w = gt_data['info']['height'], gt_data['info']['width']
        if h_orig == 0:
            h_orig, w_orig = h, w

        # 从文件名解析帧 ID: frame_0.json -> 0
        filename = os.path.basename(js_path)
        try:
            file_id_str = filename.split('.json')[0].split('_')[-1]
            idx = int(file_id_str)
        except ValueError:
            print(f"  Error parsing ID from {filename}, skipping.")
            continue

        frame_key = f'{idx:02d}'

        for prompt_data in gt_data["objects"]:
            label = prompt_data['category']
            box = np.asarray(prompt_data['bbox']).reshape(-1)  # x1y1x2y2
            mask = polygon_to_mask((h, w), prompt_data.get('segmentation', None))

            if img_ann[label].get('mask', None) is not None:
                mask = stack_mask(img_ann[label]['mask'], mask)
                img_ann[label]['bboxes'] = np.concatenate(
                    [img_ann[label]['bboxes'].reshape(-1, 4), box.reshape(-1, 4)], axis=0)
            else:
                img_ann[label]['bboxes'] = box
            img_ann[label]['mask'] = mask

        json_ann[frame_key] = dict(img_ann)

    print(f"  JSON GT loaded: {len(json_ann)} frames, "
          f"original resolution ({h_orig} x {w_orig})")
    return json_ann, (h_orig, w_orig)


# ==============================================================================
# 4. RGB 图片查找辅助函数 (保持不变)
# ==============================================================================
def find_rgb_image(rgb_dir: str, frame_key: str) -> Optional[np.ndarray]:
    if not rgb_dir or not os.path.isdir(rgb_dir):
        return None
    frame_int = int(frame_key)
    candidates = [
        f"{frame_key}",
        f"{frame_int}",
        f"frame_{frame_int:05d}",
        f"frame_{frame_int:04d}",
        f"frame_{frame_key}",
        f"image_{frame_int:05d}",
        f"image_{frame_int:04d}",
        f"r_{frame_int}",
        f"{frame_int:05d}",
        f"{frame_int:04d}",
        f"{frame_int:03d}",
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
    h_rgb, w_rgb = rgb_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap_np, (w_rgb, h_rgb), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    overlay = cv2.addWeighted(rgb_image, alpha, heatmap_color, 1.0 - alpha, 0)
    return overlay


# ==============================================================================
# 5b. ===== NEW: Localization 可视化辅助函数 =====
# ==============================================================================
def draw_localization_result(image: np.ndarray,
                             max_point: Tuple[int, int],
                             bboxes: np.ndarray,
                             save_path: Union[str, Path],
                             is_correct: bool = False):
    """
    在图像上绘制 GT bounding box 和预测的最大响应点，保存结果。
    
    Args:
        image:      (H, W, 3) uint8 BGR
        max_point:  (x, y) 最大响应点坐标（在 image 分辨率下）
        bboxes:     (N, 4) [x1, y1, x2, y2]（在 image 分辨率下）
        save_path:  保存路径
        is_correct: 定位是否正确（影响点的颜色）
    """
    vis = image.copy()
    bboxes = np.asarray(bboxes).reshape(-1, 4)

    # 绘制 GT bounding box（绿色）
    for box in bboxes:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 绘制最大响应点
    px, py = int(max_point[0]), int(max_point[1])
    point_color = (0, 255, 0) if is_correct else (0, 0, 255)  # 正确=绿, 错误=红
    cv2.circle(vis, (px, py), 10, point_color, -1)
    cv2.circle(vis, (px, py), 12, (255, 255, 255), 2)  # 白色外圈

    # 在点旁标注 "correct" / "wrong"
    text = "HIT" if is_correct else "MISS"
    cv2.putText(vis, text, (px + 15, py + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, point_color, 2, cv2.LINE_AA)

    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True, parents=True)
    cv2.imwrite(str(save_path), vis)


def compute_smoothed_heatmaps(sem_feat: torch.Tensor,
                               clip_model: MaskCLIPFeaturizer) -> Dict[str, np.ndarray]:
    """
    仅计算平滑后的 heatmap（不做 IoU），用于 localization。
    
    Returns:
        { label: avg_filtered_np (h_feat, w_feat) }
    """
    valid_map = clip_model.get_max_across_2D(sem_feat)
    n_head, n_prompt, h, w = valid_map.shape

    scale = 30
    kernel = np.ones((scale, scale)) / (scale ** 2)

    smoothed = {}
    for k in range(n_prompt):
        np_relev = valid_map[0][k].cpu().numpy()
        avg_filtered = cv2.filter2D(np_relev, -1, kernel)
        label = clip_model.positives[k]
        smoothed[label] = avg_filtered

    return smoothed


def compute_localization_for_frame(smoothed_heatmaps: Dict[str, np.ndarray],
                                    json_img_ann: Dict,
                                    h_feat: int, w_feat: int,
                                    h_orig: int, w_orig: int,
                                    rgb_image: Optional[np.ndarray],
                                    heatmap_alpha: float,
                                    localization_save_dir: Path) -> int:
    """
    对一帧图像执行 localization：找最大响应点并与 GT bbox 比较。
    
    坐标系处理:
        - smoothed_heatmaps: 特征分辨率 (h_feat x w_feat)
        - json bbox: 原始图像分辨率 (h_orig x w_orig)
        - 判断定位时，将 bbox 缩放到特征分辨率
        - 可视化时，将 bbox 和点缩放到 overlay 图像分辨率（rgb 或 feat）
    
    Returns:
        acc_num: 该帧中定位正确的 prompt 数量
    """
    acc_num = 0
    localization_save_dir = Path(localization_save_dir)

    # 特征/原始分辨率 缩放因子
    sx_o2f = w_feat / max(w_orig, 1)
    sy_o2f = h_feat / max(h_orig, 1)

    for label in json_img_ann:
        if label not in smoothed_heatmaps:
            continue

        heatmap_smooth = smoothed_heatmaps[label]  # (h_feat, w_feat)
        bboxes_orig = np.asarray(json_img_ann[label]['bboxes']).reshape(-1, 4)  # 原始坐标

        # ---- 1. 在特征分辨率上找最大响应点 ----
        max_val = heatmap_smooth.max()
        max_locs = np.where(heatmap_smooth == max_val)  # (rows, cols)
        max_y_feat = int(max_locs[0][0])
        max_x_feat = int(max_locs[1][0])

        # ---- 2. 将 bbox 缩放到特征分辨率，判断定位是否正确 ----
        is_correct = False
        for box in bboxes_orig:
            x1, y1, x2, y2 = box
            x_min_f = min(x1, x2) * sx_o2f
            x_max_f = max(x1, x2) * sx_o2f
            y_min_f = min(y1, y2) * sy_o2f
            y_max_f = max(y1, y2) * sy_o2f

            if (x_min_f <= max_x_feat <= x_max_f and
                y_min_f <= max_y_feat <= y_max_f):
                is_correct = True
                break

        if is_correct:
            acc_num += 1

        # ---- 3. 生成可视化 ----
        # 归一化 heatmap 到 [0, 1] 用于可视化
        vis_heatmap = heatmap_smooth - heatmap_smooth.min()
        vis_heatmap = vis_heatmap / (vis_heatmap.max() + 1e-9)

        if rgb_image is not None:
            # overlay 分辨率 = RGB 分辨率
            overlay = generate_heatmap_overlay(vis_heatmap, rgb_image, alpha=heatmap_alpha)
            h_vis, w_vis = rgb_image.shape[:2]

            # 缩放因子: 特征 -> RGB
            sx_f2r = w_vis / max(w_feat, 1)
            sy_f2r = h_vis / max(h_feat, 1)
            # 缩放因子: 原始 -> RGB
            sx_o2r = w_vis / max(w_orig, 1)
            sy_o2r = h_vis / max(h_orig, 1)

            max_x_vis = int(max_x_feat * sx_f2r)
            max_y_vis = int(max_y_feat * sy_f2r)

            bboxes_vis = bboxes_orig.copy().astype(np.float64)
            bboxes_vis[:, [0, 2]] *= sx_o2r
            bboxes_vis[:, [1, 3]] *= sy_o2r
        else:
            # 无 RGB 时，直接在特征分辨率的 colormap 上绘制
            heatmap_uint8 = (vis_heatmap * 255).astype(np.uint8)
            overlay = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

            max_x_vis = max_x_feat
            max_y_vis = max_y_feat

            bboxes_vis = bboxes_orig.copy().astype(np.float64)
            bboxes_vis[:, [0, 2]] *= sx_o2f
            bboxes_vis[:, [1, 3]] *= sy_o2f

        save_path = localization_save_dir / f'{label}.png'
        draw_localization_result(overlay, (max_x_vis, max_y_vis), bboxes_vis,
                                 save_path, is_correct)

    return acc_num


# ==============================================================================
# 6. 核心计算 — IoU + Mask + Heatmap (修改：额外返回平滑 heatmap)
# ==============================================================================
def compute_iou_and_save_mask(sem_map,
                              clip_model,
                              mask_save_dir: Path,
                              heatmap_save_dir: Path,
                              img_ann: Dict,
                              rgb_image: Optional[np.ndarray] = None,
                              thresh: float = 0.5,
                              heatmap_alpha: float = 0.5
                              ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """
    计算 IoU，保存 Mask 和热力图。
    
    Returns:
        iou_results:       { label: iou_value }
        smoothed_heatmaps: { label: avg_filtered_np (h_feat, w_feat) }  ← NEW
    """
    valid_map = clip_model.get_max_across_2D(sem_map)
    n_head, n_prompt, h_feat, w_feat = valid_map.shape

    iou_results = {}
    smoothed_heatmaps = {}  # ← NEW

    for k in range(n_prompt):
        raw_heatmap = valid_map[0][k]

        scale = 30
        kernel = np.ones((scale, scale)) / (scale ** 2)
        np_relev = raw_heatmap.cpu().numpy()
        avg_filtered_np = cv2.filter2D(np_relev, -1, kernel)   # ← NEW: 保留 numpy 版本
        avg_filtered = torch.from_numpy(avg_filtered_np).to(raw_heatmap.device)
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

        # ---- 保存平滑 heatmap 供 localization 使用 ---- NEW
        smoothed_heatmaps[label_name] = avg_filtered_np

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

    return iou_results, smoothed_heatmaps   # ← MODIFIED: 返回 tuple

# ==============================================================================
# 7. IoU 表格生成 (保持不变)
# ==============================================================================
def generate_iou_table(all_iou_records: Dict[str, Dict[str, float]]) -> Tuple[str, float]:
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
# 8. 主流程 (修改: 新增 json_folder 参数 + localization 逻辑)
# ==============================================================================
def evaluate(feat_dir, output_path, gt_folder, mask_thresh, pca_path,
             rgb_dir, heatmap_alpha, json_folder, logger):
    # 检查设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.warning("!!! WARNING: CUDA not available. Running on CPU. !!!")

    # 1. 读取 PNG mask GT (用于 IoU)
    gt_ann, image_shape = eval_gt_png_data(Path(gt_folder))
    all_eval_keys = list(gt_ann.keys())

    # ===== NEW: 读取 JSON GT (用于 localization) =====
    json_ann = None
    h_orig, w_orig = 0, 0
    if json_folder and os.path.isdir(json_folder):
        json_ann, (h_orig, w_orig) = eval_gt_json_data(json_folder)
        if json_ann:
            # 将 JSON 中有但 PNG 中没有的帧也加入待评估列表
            for jkey in json_ann:
                if jkey not in all_eval_keys:
                    all_eval_keys.append(jkey)
            all_eval_keys = sorted(set(all_eval_keys))
            logger.info(f"JSON GT loaded: {len(json_ann)} frames, "
                        f"original resolution = ({h_orig}, {w_orig})")
        else:
            logger.warning(f"No valid JSON GT found in {json_folder}")
            json_ann = None
    elif json_folder:
        logger.warning(f"JSON folder not found: {json_folder} -> localization DISABLED")
    # ===== END NEW =====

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

    # 4. 加载 CLIP
    clip_model = MaskCLIPFeaturizer(device)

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
    # ===== NEW: localization 统计 =====
    total_loc_acc = 0
    total_loc_prompts = 0
    # ===== END NEW =====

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

        # 尝试加载对应的 RGB 图片
        rgb_image = None
        if has_rgb:
            rgb_image = find_rgb_image(rgb_dir, key)
            if rgb_image is None:
                logger.warning(f"  RGB image not found for frame {key}, "
                               f"skipping heatmap/localization-overlay for this frame.")

        # ------------------------------------------------------------------
        # A. IoU 评估 (已有逻辑，微调返回值)
        # ------------------------------------------------------------------
        smoothed_heatmaps = {}
        has_png_gt = key in gt_ann and len(gt_ann[key]) > 0

        if has_png_gt:
            img_ann = gt_ann[key]
            prompts = [k for k in img_ann.keys()]
            if prompts:
                clip_model.set_positives(prompts)
                frame_iou_dict, smoothed_heatmaps = compute_iou_and_save_mask(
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

        # ------------------------------------------------------------------
        # B. ===== NEW: Localization 评估 =====
        # ------------------------------------------------------------------
        if json_ann is not None and key in json_ann:
            json_img_ann = json_ann[key]
            json_prompts = list(json_img_ann.keys())

            if json_prompts:
                # 检查是否需要重新计算 heatmap
                # 如果 IoU 的 prompts 与 JSON prompts 完全一致，复用 smoothed_heatmaps
                missing_prompts = [p for p in json_prompts if p not in smoothed_heatmaps]
                if missing_prompts:
                    # prompts 不匹配或 IoU 阶段未执行 → 为 JSON prompts 单独计算
                    clip_model.set_positives(json_prompts)
                    smoothed_heatmaps_loc = compute_smoothed_heatmaps(sem_feat, clip_model)
                else:
                    smoothed_heatmaps_loc = smoothed_heatmaps

                localization_save_dir = Path(output_path) / 'localization' / f'frame_{key}'

                frame_acc = compute_localization_for_frame(
                    smoothed_heatmaps=smoothed_heatmaps_loc,
                    json_img_ann=json_img_ann,
                    h_feat=h_feat,
                    w_feat=w_feat,
                    h_orig=h_orig,
                    w_orig=w_orig,
                    rgb_image=rgb_image,
                    heatmap_alpha=heatmap_alpha,
                    localization_save_dir=localization_save_dir
                )
                total_loc_acc += frame_acc
                total_loc_prompts += len(json_prompts)
        # ===== END NEW =====

    # ====================================================================
    # 生成 IoU 表格 + 获取全局 mIoU
    # ====================================================================
    if all_iou_records:
        table_str, overall_miou = generate_iou_table(all_iou_records)
        print("\n" + table_str + "\n")
        final_iou_path = os.path.join(output_path, 'final_iou.txt')
        with open(final_iou_path, 'w') as f:
            f.write(table_str)
        logger.info(f"Final IoU table saved to {final_iou_path}")

        if not np.isnan(overall_miou):
            print(f"Overall mIoU: {overall_miou:.4f}")
            final_miou_path = os.path.join(output_path, 'final_miou.txt')
            with open(final_miou_path, 'w') as f:
                f.write(f"{overall_miou:.4f}\n")
            logger.info(f"Overall mIoU: {overall_miou:.4f} -> saved to {final_miou_path}")
        else:
            print("Overall mIoU: N/A")
            logger.warning("Overall mIoU is NaN, skipping final_miou.txt")
    else:
        print("No IoU records (--label_folder may not match any frames).")

    # 打印热力图保存位置提示
    if has_rgb:
        heatmap_root = os.path.join(output_path, 'heatmaps')
        if os.path.isdir(heatmap_root):
            n_heatmaps = sum(len(files) for _, _, files in os.walk(heatmap_root))
            logger.info(f"Heatmap overlays saved: {n_heatmaps} files under {heatmap_root}")

    # ====================================================================
    # ===== NEW: 输出 Localization 结果 =====
    # ====================================================================
    if json_ann is not None and total_loc_prompts > 0:
        loc_accuracy = total_loc_acc / total_loc_prompts
        print(f"\nLocalization Accuracy: {total_loc_acc}/{total_loc_prompts} = {loc_accuracy:.4f}")

        final_loc_path = os.path.join(output_path, 'final_localization.txt')
        with open(final_loc_path, 'w') as f:
            f.write(f"Localization Accuracy: {total_loc_acc}/{total_loc_prompts} = {loc_accuracy:.4f}\n")
        logger.info(f"Localization Accuracy: {loc_accuracy:.4f} "
                     f"({total_loc_acc}/{total_loc_prompts}) -> saved to {final_loc_path}")

        loc_vis_root = os.path.join(output_path, 'localization')
        if os.path.isdir(loc_vis_root):
            n_loc_imgs = sum(len(files) for _, _, files in os.walk(loc_vis_root))
            logger.info(f"Localization visualizations saved: {n_loc_imgs} files under {loc_vis_root}")
    elif json_ann is not None:
        logger.warning("JSON GT loaded but no localization prompts matched any evaluated frame.")
    # ===== END NEW =====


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

    parser = ArgumentParser(description="Evaluate VGGT rendered features with PNG Masks + LERF Localization")
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset/scene")
    parser.add_argument('--feat_dir', type=str, required=True, help="Path to the folder containing .npy feature files")
    parser.add_argument("--output_dir", type=str, required=True, help="Root directory for output results")
    parser.add_argument("--label_folder", type=str, required=True, help="Path to the 'label' folder containing frame ID subfolders (PNG masks)")
    parser.add_argument("--pca_model_path", type=str, required=True, help="Path to the pca_model.pkl file")
    parser.add_argument("--mask_thresh", type=float, default=0.4, help="Threshold for segmentation mask")
    parser.add_argument("--rgb_dir", type=str, default=None,
                        help="Path to the folder containing original RGB images. "
                             "If provided, heatmap overlays and localization visualizations will be generated.")
    parser.add_argument("--heatmap_alpha", type=float, default=0.5,
                        help="Alpha weight for the original RGB image when blending with heatmap. "
                             "0.0 = pure heatmap, 1.0 = pure RGB. Default: 0.5")
    # ===== NEW =====
    parser.add_argument("--json_folder", type=str, default=None,
                        help="Path to folder containing LERF-style frame_*.json GT files (with bboxes). "
                             "If provided, localization evaluation will be performed in addition to IoU.")
    # ===== END NEW =====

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
    if args.rgb_dir:
        logger.info(f"RGB images from: {args.rgb_dir}")
        logger.info(f"Heatmap alpha: {args.heatmap_alpha}")
    if args.json_folder:
        logger.info(f"JSON GT (localization) from: {args.json_folder}")

    evaluate(
        feat_dir=args.feat_dir,
        output_path=output_path,
        gt_folder=args.label_folder,
        mask_thresh=args.mask_thresh,
        pca_path=args.pca_model_path,
        rgb_dir=args.rgb_dir,
        heatmap_alpha=args.heatmap_alpha,
        json_folder=args.json_folder,
        logger=logger
    )