#!/usr/bin/env python
from __future__ import annotations

import json
import os
import glob
import random
import time
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Union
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

# 引入 LangSplat 的工具库
# 确保当前目录在 sys.path 中以便导入
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

import colormaps
from utils import smooth, colormap_saving, vis_mask_save, polygon_to_mask, stack_mask, show_result

# ==============================================================================
# 0. PCA 解码工具函数 (保持不变)
# ==============================================================================
def decode_pca(compressed_tensor, pca):
    compressed_np = compressed_tensor.cpu().numpy()
    restored_np = pca.inverse_transform(compressed_np)
    restored_tensor = torch.from_numpy(restored_np).float()
    return restored_tensor

# ==============================================================================
# 1. MaskCLIPFeaturizer (保持不变)
# ==============================================================================
class MaskCLIPFeaturizer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        print("Loading MaskCLIP (ViT-B/16)...")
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
        # 返回形状: (1, n_prompt, h, w) 模拟单头情况
        h, w, d = feature_map.shape
        flat_feat = feature_map.view(-1, d)
        n_phrases = len(self.positives)
        prompt_sims = []
        for j in range(n_phrases):
            probs = self.get_relevancy(flat_feat, j)
            prompt_sims.append(probs.view(h, w))
        return torch.stack(prompt_sims).unsqueeze(0)

# ==============================================================================
# 2. 数据加载 (保持不变)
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

def eval_gt_lerfdata(json_folder: Union[str, Path] = None, ouput_path: Path = None) -> Dict:
    gt_json_paths = sorted(glob.glob(os.path.join(str(json_folder), 'frame_*.json')))
    img_paths_map = {}
    possible_exts = ['*.jpg', '*.png', '*.jpeg']
    for ext in possible_exts:
        for p in glob.glob(os.path.join(str(json_folder), ext)):
            key = os.path.splitext(os.path.basename(p))[0]
            img_paths_map[key] = p

    gt_ann = {}
    h, w = 0, 0 
    for js_path in gt_json_paths:
        img_ann = defaultdict(dict)
        with open(js_path, 'r') as f:
            gt_data = json.load(f)
        h, w = gt_data['info']['height'], gt_data['info']['width']
        filename_no_ext = os.path.splitext(os.path.basename(js_path))[0]
        try:
            file_id_str = filename_no_ext.split('_')[-1]
            idx = int(file_id_str)
        except ValueError:
            idx = int(hash(filename_no_ext) % 100000)
        original_img_path = img_paths_map.get(filename_no_ext, None)
        img_ann['image_path'] = original_img_path
        for prompt_data in gt_data["objects"]:
            label = prompt_data['category']
            box = np.asarray(prompt_data['bbox']).reshape(-1)
            mask = polygon_to_mask((h, w), prompt_data['segmentation'])
            if img_ann[label].get('mask', None) is not None:
                mask = stack_mask(img_ann[label]['mask'], mask)
                img_ann[label]['bboxes'] = np.concatenate(
                    [img_ann[label]['bboxes'].reshape(-1, 4), box.reshape(-1, 4)], axis=0)
            else:
                img_ann[label]['bboxes'] = box
            img_ann[label]['mask'] = mask
            save_path = ouput_path / 'gt' / filename_no_ext / f'{label}.jpg'
            if save_path.parent:
                save_path.parent.mkdir(exist_ok=True, parents=True)
            vis_mask_save(mask, save_path)
        gt_ann[f'{idx:05d}'] = img_ann
    return gt_ann, (h, w)

# ==============================================================================
# 3. 核心评估逻辑 (已修改 activate_stream)
# ==============================================================================
def generate_iou_table(all_iou_records: Dict[str, Dict[str, float]]) -> Tuple[str, float]:
    """
    生成 ASCII 表格，并返回全局 mIoU。
    all_iou_records: { 'class_name': { 'frame_key': iou_value, ... }, ... }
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

    lines = [separator]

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

def activate_stream(sem_map, 
                    image_tensor, # 新增：RGB 图像 Tensor (H, W, 3)
                    clip_model, 
                    image_name: Path,
                    img_ann: Dict, 
                    gt_shape: tuple, 
                    thresh : float = 0.5, 
                    colormap_options = None):
    
    # 1. 获取相关性图 (1, n_prompt, h_feat, w_feat)
    valid_map = clip_model.get_max_across_2D(sem_map) 
    
    n_head, n_prompt, h_feat, w_feat = valid_map.shape
    h_gt, w_gt = gt_shape

    iou_dict = {}   
    
    # 确保 image_tensor 在正确的设备上
    if image_tensor.device != valid_map.device:
        image_tensor = image_tensor.to(valid_map.device)

    for k in range(n_prompt):
        # 取第一个 head (通常只有一个)
        raw_heatmap = valid_map[0][k] # (h_feat, w_feat)
        
        # --- 滤波处理 ---
        scale = 30
        kernel = np.ones((scale,scale)) / (scale**2)
        np_relev = raw_heatmap.cpu().numpy()
        avg_filtered = cv2.filter2D(np_relev, -1, kernel)
        avg_filtered = torch.from_numpy(avg_filtered).to(raw_heatmap.device)
        mixed_heatmap = 0.5 * (avg_filtered + raw_heatmap)
        
        # --- 归一化 ---
        output = mixed_heatmap
        output = output - torch.min(output)
        output = output / (torch.max(output) + 1e-9)
        output = output * (1.0 - (-1.0)) + (-1.0) 
        output = torch.clip(output, 0, 1) # (h_feat, w_feat)

        # --- Resize 到 GT 尺寸以便显示和计算 ---
        heatmap_np = output.cpu().numpy()
        heatmap_resized_np = cv2.resize(heatmap_np, (w_gt, h_gt), interpolation=cv2.INTER_LINEAR)
        heatmap_resized = torch.from_numpy(heatmap_resized_np).to(output.device) # (H_gt, W_gt)

        # ======================================================================
        # 1. 保存纯热力图 (Heatmap)
        # ======================================================================
        output_path_relev = image_name / 'heatmap' / f'{clip_model.positives[k]}'
        output_path_relev.parent.mkdir(exist_ok=True, parents=True)
        
        colormap_saving(
            image=heatmap_resized.unsqueeze(-1), 
            colormap_options=colormap_options, 
            save_path=output_path_relev
        )
        
        # ======================================================================
        # 2. 保存叠加图 (Composited) - 仿照 LangSplat 逻辑
        # ======================================================================
        # 准备数据：p_i 用于上色
        p_i = torch.clip(heatmap_resized - 0.5, 0, 1).unsqueeze(-1) # (H, W, 1)
        
        # 生成彩色热力图 Tensor
        valid_composited = colormaps.apply_colormap(
            p_i / (p_i.max() + 1e-6), 
            colormaps.ColormapOptions("turbo")
        ) # (H, W, 3)
        
        # 创建背景 Mask (相关性 < 0.5 的区域)
        mask_bg = (heatmap_resized < 0.5) # (H, W)
        
        # 融合：背景区域使用变暗的原图 (image * 0.3)
        # 注意：image_tensor 必须是 (H, W, 3) 且值在 0-1 之间
        valid_composited[mask_bg, :] = image_tensor[mask_bg, :] * 0.3
        
        output_path_compo = image_name / 'composited' / f'{clip_model.positives[k]}'
        output_path_compo.parent.mkdir(exist_ok=True, parents=True)
        
        # 调用 colormap_saving 保存合成后的图
        colormap_saving(
            image=valid_composited, 
            colormap_options=colormap_options, 
            save_path=output_path_compo
        )

        # ======================================================================
        # 3. 计算 IoU
        # ======================================================================
        mask_pred = (heatmap_resized_np > thresh).astype(np.uint8)
        mask_pred = smooth(mask_pred)
        
        label_name = clip_model.positives[k]
        mask_gt = img_ann[clip_model.positives[k]]['mask'].astype(np.uint8)
        
        intersection = np.sum(np.logical_and(mask_gt, mask_pred))
        union = np.sum(np.logical_or(mask_gt, mask_pred))
        iou = np.sum(intersection) / (np.sum(union) + 1e-6)
        
        iou_dict[label_name] = iou 
        
        save_path = image_name / 'masks' / f'{label_name}.png'
        save_path.parent.mkdir(exist_ok=True, parents=True)
        vis_mask_save(mask_pred, save_path)

    return iou_dict

def lerf_localization(sem_map, 
                      clip_model, 
                      image_name, 
                      img_ann,
                      gt_shape):
    # 这里的逻辑保持不变，它本身就包含了自己的可视化逻辑
    output_path_loca = image_name / 'localization'
    output_path_loca.mkdir(exist_ok=True, parents=True)

    original_image_path = img_ann.get('image_path')
    if original_image_path and os.path.exists(original_image_path):
        vis_bg = cv2.imread(original_image_path)
        vis_bg = cv2.cvtColor(vis_bg, cv2.COLOR_BGR2RGB)
        vis_bg = vis_bg.astype(np.float32) / 255.0
    else:
        vis_bg = np.zeros((gt_shape[0], gt_shape[1], 3), dtype=np.float32)

    valid_map = clip_model.get_max_across_2D(sem_map)
    h_gt, w_gt = gt_shape
    
    acc_num = 0
    positives = [k for k in img_ann.keys() if k != 'image_path']
    
    for k in range(len(positives)):
        label = positives[k]
        raw_heatmap = valid_map[0, k] 
        
        scale = 30
        kernel = np.ones((scale,scale)) / (scale**2)
        np_relev = raw_heatmap.cpu().numpy()
        avg_filtered = cv2.filter2D(np_relev, -1, kernel)
        
        heatmap_resized = cv2.resize(avg_filtered, (w_gt, h_gt), interpolation=cv2.INTER_LINEAR)
        
        score = heatmap_resized.max()
        coord = np.nonzero(heatmap_resized == score)
        coord_final = np.asarray(coord).transpose(1,0)[..., ::-1]
        
        hit = False
        for box in img_ann[label]['bboxes'].reshape(-1, 4):
            x1, y1, x2, y2 = box
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)
            
            for pt in coord_final:
                px, py = pt
                if x_min <= px <= x_max and y_min <= py <= y_max:
                    acc_num += 1
                    hit = True
                    break
            if hit:
                break
        
        heatmap_vis = torch.from_numpy(heatmap_resized).unsqueeze(-1)
        p_i = torch.clip(heatmap_vis - 0.5, 0, 1)
        valid_composited = colormaps.apply_colormap(p_i / (p_i.max() + 1e-6), colormaps.ColormapOptions("turbo"))
        valid_composited = valid_composited.cpu().numpy()

        mask = (heatmap_resized < 0.5)
        valid_composited[mask, :] = vis_bg[mask, :] * 0.5 + valid_composited[mask, :] * 0.5
        
        save_path = output_path_loca / f"{label}.png"
        show_result(valid_composited, coord_final,
                    img_ann[label]['bboxes'], save_path)

    return acc_num

# ==============================================================================
# 4. 主流程
# ==============================================================================

def evaluate(feat_dir, output_path, json_folder, mask_thresh, pca_path, logger):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    colormap_options = colormaps.ColormapOptions(
        colormap="turbo",
        normalize=True,
        colormap_min=-1.0,
        colormap_max=1.0,
    )

    # 1. 加载 GT
    gt_ann, image_shape = eval_gt_lerfdata(Path(json_folder), Path(output_path))
    all_eval_index_list = [int(idx) for idx in list(gt_ann.keys())]
    
    # 2. 检查特征文件
    valid_eval_index_list = []
    print(f"Checking feature availability in {feat_dir}...")
    for idx in all_eval_index_list:
        npy_path = os.path.join(feat_dir, f"frame_{idx:05d}.npy")
        if os.path.exists(npy_path):
            valid_eval_index_list.append(idx)
        else:
            logger.warning(f"Missing feature file: {npy_path}")

    if not valid_eval_index_list:
        logger.error("No valid feature files found!")
        return

    # 3. 加载 PCA 模型
    print(f"Loading PCA model from {pca_path}...")
    if not os.path.exists(pca_path):
        logger.error(f"PCA model not found at {pca_path}")
        return
    pca_model = joblib.load(pca_path)
    print("PCA model loaded successfully.")

    # 4. 初始化 CLIP
    clip_model = MaskCLIPFeaturizer(device)

    all_iou_records = defaultdict(dict) 
    acc_num = 0
    total_bboxes = 0

    # 5. 循环评估
    for idx in tqdm(valid_eval_index_list):
        image_name = Path(output_path) / f'frame_{idx:05d}' 
        image_name.mkdir(exist_ok=True, parents=True)
        
        # --- 加载压缩特征 ---
        npy_path = os.path.join(feat_dir, f"frame_{idx:05d}.npy")
        compressed_feat_np = np.load(npy_path)
        h_feat, w_feat, n_comp = compressed_feat_np.shape
        flat_compressed = torch.from_numpy(compressed_feat_np.reshape(-1, n_comp)).float()
        decoded_feat = decode_pca(flat_compressed, pca_model)
        decoded_feat = F.normalize(decoded_feat, dim=-1)
        sem_feat = decoded_feat.view(h_feat, w_feat, -1).to(device)
        
        # --- 准备数据 ---
        img_ann = gt_ann[f'{idx:05d}']
        prompts = [k for k in img_ann.keys() if k != 'image_path']
        clip_model.set_positives(prompts)
        
        # --- 加载 RGB 原图用于可视化 ---
        original_image_path = img_ann.get('image_path')
        if original_image_path and os.path.exists(original_image_path):
            rgb_image = cv2.imread(original_image_path)
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
            rgb_image_float = torch.from_numpy(rgb_image).float() / 255.0
        else:
            # 如果找不到图，用黑色背景代替
            rgb_image_float = torch.zeros((image_shape[0], image_shape[1], 3))
        
        # --- 传递 RGB 图像给 activate_stream ---
        frame_iou_dict = activate_stream(
            sem_map=sem_feat, 
            image_tensor=rgb_image_float,  # 传入 RGB Tensor
            clip_model=clip_model, 
            image_name=image_name, 
            img_ann=img_ann,
            gt_shape=image_shape,
            thresh=mask_thresh, 
            colormap_options=colormap_options
        )
        frame_key = f'{idx}'
        for label, iou in frame_iou_dict.items():
            all_iou_records[label][frame_key] = iou

        acc_num_img = lerf_localization(sem_feat, clip_model, image_name, img_ann, 
                                        gt_shape=image_shape)
        acc_num += acc_num_img
        total_bboxes += len(prompts)

    table_str, overall_miou = generate_iou_table(all_iou_records)
    print("\n" + table_str + "\n")

    final_iou_path = os.path.join(output_path, 'final_iou.txt')
    with open(final_iou_path, 'w') as f:
        f.write(table_str)
    logger.info(f"IoU table saved to {final_iou_path}")

    if not np.isnan(overall_miou):
        print(f"Overall mIoU: {overall_miou:.4f}")
        final_miou_path = os.path.join(output_path, 'final_miou.txt')
        with open(final_miou_path, 'w') as f:
            f.write(f"{overall_miou:.4f}\n")
        logger.info(f"Overall mIoU: {overall_miou:.4f} -> saved to {final_miou_path}")

    if total_bboxes > 0:
        acc = acc_num / total_bboxes
    else:
        acc = 0.0

    logger.info(f'Trunc thresh: {mask_thresh}')
    logger.info(f"mIoU: {overall_miou:.4f}")
    logger.info(f"Localization Accuracy: {acc:.4f}")

    final_loc_path = os.path.join(output_path, 'final_localization.txt')
    with open(final_loc_path, 'w') as f:
        f.write(f"Localization Accuracy: {acc_num}/{total_bboxes} = {acc:.4f}\n")
    logger.info(f"Localization result saved to {final_loc_path}")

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
    
    parser = ArgumentParser(description="Evaluate VGGT rendered features with PCA decoding")
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset/scene")
    parser.add_argument('--feat_dir', type=str, required=True, help="Path to the folder containing .npy feature files")
    parser.add_argument("--output_dir", type=str, required=True, help="Root directory for output results")
    parser.add_argument("--json_folder", type=str, required=True, help="Path to the folder containing GT JSONs and Images")
    parser.add_argument("--pca_model_path", type=str, required=True, help="Path to the pca_model.pkl file")
    parser.add_argument("--mask_thresh", type=float, default=0.4, help="Threshold for segmentation mask")
    
    args = parser.parse_args()

    output_path = os.path.join(args.output_dir, args.dataset_name)
    os.makedirs(output_path, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(output_path, f'{timestamp}.log')
    logger = get_logger(f'{args.dataset_name}', log_file=log_file, log_level=logging.INFO)

    logger.info(f"Evaluating dataset: {args.dataset_name}")
    logger.info(f"Features from: {args.feat_dir}")
    logger.info(f"GT from: {args.json_folder}")
    logger.info(f"PCA Model: {args.pca_model_path}")

    evaluate(args.feat_dir, output_path, args.json_folder, args.mask_thresh, args.pca_model_path, logger)