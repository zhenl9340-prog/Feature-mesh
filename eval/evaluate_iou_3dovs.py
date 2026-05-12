#!/usr/bin/env python
"""
evaluate_iou_3dovs.py

3D-OVS 数据集评估脚本 (仅计算 IoU)。

GT label 目录结构 (--label_dir):
    label_dir/
        00/                         # 帧 ID 文件夹
            banana.png              # 文件名(去掉.png) = 类别名 = CLIP prompt
            camera.png
            ...
        01/
            banana.png
            ...

用法示例:
    python evaluate_iou_3dovs.py \
        --dataset_name bed \
        --feat_dir /path/to/output \
        --ae_ckpt_dir /path/to/ae_ckpts \
        --output_dir /path/to/eval_output \
        --label_dir /path/to/3D_OVS/bed/label \
        --mask_thresh 0.4
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from PIL import Image

import cv2
import numpy as np
import torch
from tqdm import tqdm

# ---- path setup ----
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

import colormaps
from autoencoder.model import Autoencoder
from openclip_encoder import OpenCLIPNetwork
from utils import smooth, vis_mask_save, colormap_saving


# --------------------------------------------------------------------------- #
#  Logger
# --------------------------------------------------------------------------- #
def get_logger(name, log_file=None, log_level=logging.INFO, file_mode='w'):
    logger = logging.getLogger(name)
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, file_mode))
    fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for h in handlers:
        h.setFormatter(fmt)
        h.setLevel(log_level)
        logger.addHandler(h)
    logger.setLevel(log_level)
    return logger


# --------------------------------------------------------------------------- #
#  GT mask loading for 3D-OVS
# --------------------------------------------------------------------------- #
def load_3dovs_gt(label_dir: str):
    gt_ann = {}
    image_shape = None

    frame_dirs = sorted([
        d for d in os.listdir(label_dir)
        if os.path.isdir(os.path.join(label_dir, d))
    ])

    if not frame_dirs:
        raise FileNotFoundError(
            f"label_dir 中没有找到帧子文件夹: {label_dir}\n"
            f"期望结构: label_dir/00/banana.png ..."
        )

    print(f"找到 {len(frame_dirs)} 个标注帧: {frame_dirs}")

    for frame_id in frame_dirs:
        frame_path = os.path.join(label_dir, frame_id)
        img_ann = {}

        mask_files = sorted(
            glob.glob(os.path.join(frame_path, '*.png'))
            + glob.glob(os.path.join(frame_path, '*.jpg'))
        )

        for mf in mask_files:
            category = os.path.splitext(os.path.basename(mf))[0]

            mask = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"  Warning: 无法读取 {mf}，跳过。")
                continue

            if image_shape is None:
                image_shape = mask.shape[:2]

            mask = (mask > 127).astype(np.uint8)
            img_ann[category] = {'mask': mask}

        if img_ann:
            gt_ann[frame_id] = img_ann

    if image_shape is None:
        raise RuntimeError("未能从任何 mask 文件推断图像尺寸，请检查 label_dir。")

    return gt_ann, image_shape


# --------------------------------------------------------------------------- #
#  Core IoU computation (per image)
# --------------------------------------------------------------------------- #
def compute_iou(sem_map, clip_model, img_ann,
                image_name=None, mask_thresh=0.5, colormap_options=None):
    valid_map = clip_model.get_max_across(sem_map)
    n_head, n_prompt, h, w = valid_map.shape

    iou_list, chosen_lvl_list = [], []

    for k in range(n_prompt):
        iou_per_lvl = np.zeros(n_head)
        mask_per_lvl = np.zeros((n_head, h, w))

        for i in range(n_head):
            scale = 30
            kernel = np.ones((scale, scale)) / (scale ** 2)
            np_relev = valid_map[i][k].cpu().numpy()
            avg_filtered = cv2.filter2D(np_relev, -1, kernel)
            avg_filtered_t = torch.from_numpy(avg_filtered).to(valid_map.device)
            valid_map[i][k] = 0.5 * (avg_filtered_t + valid_map[i][k])

            if colormap_options is not None and image_name is not None:
                p = image_name / 'heatmap' / f'{clip_model.positives[k]}_{i}'
                p.parent.mkdir(exist_ok=True, parents=True)
                colormap_saving(valid_map[i][k].unsqueeze(-1), colormap_options, p)

            output = valid_map[i][k]
            output = output - output.min()
            output = output / (output.max() + 1e-9)
            output = output * 2.0 - 1.0
            output = torch.clip(output, 0, 1)

            mask_pred = (output.cpu().numpy() > mask_thresh).astype(np.uint8)
            mask_pred = smooth(mask_pred)
            mask_per_lvl[i] = mask_pred

            mask_gt = img_ann[clip_model.positives[k]]['mask'].astype(np.uint8)
            if mask_gt.shape != mask_pred.shape:
                mask_gt = cv2.resize(
                    mask_gt,
                    (mask_pred.shape[1], mask_pred.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            inter = np.logical_and(mask_gt, mask_pred).sum()
            union = np.logical_or(mask_gt, mask_pred).sum()
            iou_per_lvl[i] = inter / (union + 1e-9)

        score_lvl = torch.tensor(
            [valid_map[i, k].max().item() for i in range(n_head)]
        )
        chosen = torch.argmax(score_lvl).item()

        iou_list.append(iou_per_lvl[chosen])
        chosen_lvl_list.append(chosen)

        if image_name is not None:
            sp = image_name / f'chosen_{clip_model.positives[k]}.png'
            sp.parent.mkdir(exist_ok=True, parents=True)
            vis_mask_save(mask_per_lvl[chosen], sp)

    return iou_list, chosen_lvl_list


# --------------------------------------------------------------------------- #
#  Results table printing
# --------------------------------------------------------------------------- #
def print_results_table(per_cat_frame_iou, valid_frames, logger):
    """
    输出如下格式的表格:

    ==================================================================================
    Class Name              | frame_00  | frame_01  | frame_02  | frame_03  |   mIoU
    ----------------------------------------------------------------------------------
    banana                  |   0.4084  |   0.1342  |   0.0206  |   0.0951  |  0.1646
    camera                  |      -    |   0.2804  |   0.5285  |   0.4448  |  0.4179
    ...
    ----------------------------------------------------------------------------------

    Overall Average         |   0.5278  |   0.3088  |   0.5003  |   0.3675  |  0.4528
    ==================================================================================

    Returns
    -------
    overall_miou : float
    """
    all_cats = sorted(per_cat_frame_iou.keys())
    frame_ids = sorted(valid_frames)

    # ---- 计算 per-category mIoU (仅对存在的帧求均值) ----
    cat_miou = {}
    for cat in all_cats:
        vals = [per_cat_frame_iou[cat][fid]
                for fid in frame_ids if fid in per_cat_frame_iou[cat]]
        cat_miou[cat] = float(np.mean(vals)) if vals else 0.0

    # ---- 计算 per-frame average (仅对该帧中存在的类别求均值) ----
    frame_avg = {}
    for fid in frame_ids:
        vals = [per_cat_frame_iou[cat][fid]
                for cat in all_cats if fid in per_cat_frame_iou[cat]]
        frame_avg[fid] = float(np.mean(vals)) if vals else 0.0

    # ---- Overall mIoU = 所有 per-class mIoU 的均值 ----
    overall_miou = float(np.mean(list(cat_miou.values()))) if cat_miou else 0.0

    # ---- 列宽计算 ----
    frame_headers = [f"frame_{fid}" for fid in frame_ids]
    name_col_w = max(len("Overall Average"), max((len(c) for c in all_cats), default=0)) + 2
    data_col_w = max(10, max((len(h) for h in frame_headers), default=0) + 2)

    num_data_cols = len(frame_ids) + 1  # frames + mIoU
    total_w = name_col_w + num_data_cols * (data_col_w + 3) + 1

    sep_double = "=" * total_w
    sep_single = "-" * total_w

    lines = []
    lines.append(sep_double)

    # ---- Header ----
    header = f"{'Class Name':<{name_col_w}}"
    for fh in frame_headers:
        header += f" | {fh:>{data_col_w}}"
    header += f" | {'mIoU':>{data_col_w}}"
    lines.append(header)
    lines.append(sep_single)

    # ---- Data rows ----
    for cat in all_cats:
        row = f"{cat:<{name_col_w}}"
        for fid in frame_ids:
            if fid in per_cat_frame_iou[cat]:
                val = per_cat_frame_iou[cat][fid]
                row += f" | {val:>{data_col_w}.4f}"
            else:
                row += f" | {'-':>{data_col_w}}"
        row += f" | {cat_miou[cat]:>{data_col_w}.4f}"
        lines.append(row)

    lines.append(sep_single)

    # ---- Overall Average row ----
    avg_row = f"\n{'Overall Average':<{name_col_w}}"
    for fid in frame_ids:
        avg_row += f" | {frame_avg[fid]:>{data_col_w}.4f}"
    avg_row += f" | {overall_miou:>{data_col_w}.4f}"
    lines.append(avg_row)
    lines.append(sep_double)

    # ---- 输出 ----
    table_str = "\n".join(lines)
    print("\n" + table_str + "\n")
    logger.info("\n" + table_str)

    return overall_miou


# --------------------------------------------------------------------------- #
#  Main evaluation loop
# --------------------------------------------------------------------------- #
def evaluate(feat_dir, output_path, ae_ckpt_path, label_dir,
             mask_thresh, encoder_hidden_dims, decoder_hidden_dims, logger):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmap_opts = colormaps.ColormapOptions(
        colormap="turbo", normalize=True,
        colormap_min=-1.0, colormap_max=1.0,
    )

    # -------- 1. 加载 GT --------
    gt_ann, image_shape = load_3dovs_gt(label_dir)
    logger.info(f"GT 帧数: {len(gt_ann)}, 图像尺寸 (H,W): {image_shape}")
    for fid in sorted(gt_ann):
        cats = list(gt_ann[fid].keys())
        logger.info(f"  frame {fid}: {cats}")

    # -------- 2. 过滤: 只保留所有尺度特征均存在的帧 --------
    valid_frames = []
    for fid in sorted(gt_ann.keys()):
        ok = all(
            os.path.exists(os.path.join(fd, f"{fid}.npy"))
            for fd in feat_dir
        )
        if ok:
            valid_frames.append(fid)
        else:
            logger.warning(f"跳过 frame {fid}: 特征文件缺失")

    if not valid_frames:
        logger.error("没有有效帧可评估，退出。")
        return
    logger.info(f"有效评估帧 ({len(valid_frames)}): {valid_frames}")

    # -------- 3. 加载压缩特征 --------
    sample_npy = np.load(os.path.join(feat_dir[0], f"{valid_frames[0]}.npy"))
    feat_H, feat_W, ae_dim = sample_npy.shape
    logger.info(f"特征图尺寸 (H,W,C): ({feat_H}, {feat_W}, {ae_dim})")
    logger.info(f"GT 标注尺寸 (H,W):  {image_shape}")

    compressed = np.zeros(
        (len(feat_dir), len(valid_frames), feat_H, feat_W, ae_dim),
        dtype=np.float32,
    )
    for i, fd in enumerate(feat_dir):
        for j, fid in enumerate(valid_frames):
            npy_path = os.path.join(fd, f"{fid}.npy")
            compressed[i][j] = np.load(npy_path)

    # -------- 4. 加载 Autoencoder + CLIP --------
    clip_model = OpenCLIPNetwork(device)

    ckpt = torch.load(ae_ckpt_path, map_location=device)
    ae = Autoencoder(encoder_hidden_dims, decoder_hidden_dims).to(device)
    ae.load_state_dict(ckpt)
    ae.eval()

    # -------- 5. 逐帧评估 --------
    # 改用 per_cat_frame_iou[cat][fid] = iou_value
    per_cat_frame_iou: dict[str, dict[str, float]] = defaultdict(dict)

    for j, fid in enumerate(tqdm(valid_frames, desc="Evaluating")):
        out_name = Path(output_path) / fid
        out_name.mkdir(exist_ok=True, parents=True)

        # 解码 —— 分块，避免 OOM
        sem = torch.from_numpy(compressed[:, j]).float().to(device)
        with torch.no_grad():
            lvl, h, w, c = sem.shape
            flat = sem.flatten(0, 2)

            chunk_size = 65536
            decoded_chunks = []
            for start in range(0, flat.shape[0], chunk_size):
                end = min(start + chunk_size, flat.shape[0])
                decoded_chunks.append(ae.decode(flat[start:end]))
            restored = torch.cat(decoded_chunks, dim=0).view(lvl, h, w, -1)

            del flat, decoded_chunks, sem
            torch.cuda.empty_cache()

        img_ann = gt_ann[fid]

        # ---- resize 所有 GT mask 到特征图尺寸 ----
        for label_name in img_ann:
            orig_mask = img_ann[label_name]['mask']
            if orig_mask.shape[:2] != (feat_H, feat_W):
                resized = np.array(
                    Image.fromarray(orig_mask).resize(
                        (feat_W, feat_H),
                        resample=Image.NEAREST,
                    )
                )
                img_ann[label_name]['mask'] = resized

        clip_model.set_positives(list(img_ann.keys()))

        ious, lvls = compute_iou(
            restored, clip_model, img_ann, out_name,
            mask_thresh=mask_thresh, colormap_options=cmap_opts,
        )

        del restored
        torch.cuda.empty_cache()

        # 收集结果: per_cat_frame_iou[cat][fid] = iou
        for cat, iou_val in zip(img_ann.keys(), ious):
            per_cat_frame_iou[cat][fid] = iou_val
            logger.info(f"  frame {fid} | {cat:25s} | IoU={iou_val:.4f}")

    # -------- 6. 输出表格 --------
    overall_miou = print_results_table(per_cat_frame_iou, valid_frames, logger)
    logger.info(f"Mask threshold: {mask_thresh}")
    logger.info(f"Overall mIoU: {overall_miou:.4f}")


# --------------------------------------------------------------------------- #
#  Seed & Entry
# --------------------------------------------------------------------------- #
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    seed_everything(42)

    parser = argparse.ArgumentParser(description="3D-OVS IoU Evaluation")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--feat_dir",     type=str, required=True)
    parser.add_argument("--ae_ckpt_dir",  type=str, required=True)
    parser.add_argument("--output_dir",   type=str, required=True)
    parser.add_argument("--label_dir",    type=str, required=True,
                        help="GT mask 根目录, 结构: label_dir/00/banana.png ...")
    parser.add_argument("--mask_thresh",  type=float, default=0.4)
    parser.add_argument('--encoder_dims', nargs='+', type=int,
                        default=[256, 128, 64, 32, 3])
    parser.add_argument('--decoder_dims', nargs='+', type=int,
                        default=[16, 32, 64, 128, 256, 256, 512])
    args = parser.parse_args()

    dataset_name = args.dataset_name
    feat_dir = args.feat_dir
    output_path = os.path.join(args.output_dir, dataset_name)
    ae_ckpt_path = os.path.join(args.ae_ckpt_dir, dataset_name, "best_ckpt.pth")

    os.makedirs(output_path, exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(output_path, f'{ts}.log')
    logger = get_logger(dataset_name, log_file=log_file)

    logger.info(f"Feature dirs: {feat_dir}")
    logger.info(f"AE ckpt: {ae_ckpt_path}")
    logger.info(f"Label dir: {args.label_dir}")

    evaluate(feat_dir, output_path, ae_ckpt_path, args.label_dir,
             args.mask_thresh, args.encoder_dims, args.decoder_dims, logger)