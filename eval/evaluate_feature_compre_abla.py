#!/usr/bin/env python
"""
evaluate_feature_compre_abla.py

Unified evaluation script supporting two decode modes for ablation:
  1. PCA decode   (--decode_mode pca)        ← strictly aligned with evaluate_clip_feature.py
  2. Autoencoder decode  (--decode_mode autoencoder)

Both modes use MaskCLIP for text-feature relevancy computation.

Changes vs original to align PCA mode with Script B:
  [ALIGNED-1] set_positives called PER FRAME with only that frame's GT labels
  [ALIGNED-2] Heatmap post-processing: 0.5 * (smoothed + raw) mixing
  [ALIGNED-3] Normalization: min-max -> *2-1 -> clip(0,1)
  [ALIGNED-4] smooth() applied to predicted mask
  [ALIGNED-5] GT resized to prediction size (INTER_NEAREST), IoU denom +1e-6
  [ALIGNED-6] PCA decode keeps numpy dtype (no .float() roundtrip)
  [ALIGNED-7] Feature file matching logic aligned with Script B
  [ALIGNED-8] IoU table generation aligned with Script B (generate_iou_table)
  [ALIGNED-9] seed_everything added
"""

from __future__ import annotations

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

# ---- path setup ----
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from utils import smooth

# ---- MaskCLIP (always required) ----
try:
    import maskclip_onnx
    HAS_MASKCLIP = True
except ImportError:
    HAS_MASKCLIP = False

# ---- Autoencoder (only needed for AE mode) ----
try:
    from autoencoder.model import Autoencoder
    HAS_AUTOENCODER = True
except ImportError:
    HAS_AUTOENCODER = False


# ==============================================================================
# 0. Seed — [ALIGNED-9]
# ==============================================================================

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


# ==============================================================================
# 1. Decoding Functions
# ==============================================================================

def decode_pca(compressed_feat: np.ndarray, pca) -> np.ndarray:
    """
    PCA inverse transform (CPU, sklearn).
    Input:  (N, n_components) numpy
    Output: (N, clip_dim) numpy
    """
    return pca.inverse_transform(compressed_feat)


def decode_autoencoder(compressed_tensor: torch.Tensor, ae_model: nn.Module,
                       chunk_size: int = 65536) -> torch.Tensor:
    """
    Autoencoder decode with chunked inference to avoid OOM.
    """
    chunks = []
    with torch.no_grad():
        for start in range(0, compressed_tensor.shape[0], chunk_size):
            end = min(start + chunk_size, compressed_tensor.shape[0])
            chunks.append(ae_model.decode(compressed_tensor[start:end]))
    return torch.cat(chunks, dim=0)


# ==============================================================================
# 2. MaskCLIPFeaturizer
# ==============================================================================

class MaskCLIPFeaturizer(nn.Module):
    def __init__(self, device):
        super().__init__()
        if not HAS_MASKCLIP:
            raise ImportError(
                "maskclip_onnx is required. Install with: pip install maskclip_onnx"
            )
        self.device = device
        print(f"Loading MaskCLIP (ViT-B/16) on {self.device}...")
        self.model, self.preprocess = maskclip_onnx.clip.load(
            "ViT-B/16",
            download_root=os.getenv(
                'TORCH_HOME',
                os.path.join(os.path.expanduser('~'), '.cache', 'torch'),
            ),
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            self.neg_embeds = self._encode_text(self.negatives)

    def _encode_text(self, text_list):
        tokens = maskclip_onnx.clip.tokenize(text_list).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            self.pos_embeds = self._encode_text(self.positives)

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
        return torch.gather(
            softmax, 1,
            best_id[..., None, None].expand(
                best_id.shape[0], len(self.negatives), 2
            ),
        )[:, 0, 0]

    def get_max_across_2D(self, feature_map: torch.Tensor):
        """
        Compute relevancy maps for all positive prompts.
        Returns (1, n_prompt, H, W) — matches Script B interface.
        """
        h, w, d = feature_map.shape
        flat_feat = feature_map.view(-1, d)
        n_phrases = len(self.positives)
        prompt_sims = []
        for j in range(n_phrases):
            probs = self.get_relevancy(flat_feat, j)
            prompt_sims.append(probs.view(h, w))
        return torch.stack(prompt_sims).unsqueeze(0)


# ==============================================================================
# 3. Logger & GT Loading
# ==============================================================================

def get_logger(name, log_file=None, log_level=logging.INFO, file_mode='w'):
    logger = logging.getLogger(name)
    stream_handler = logging.StreamHandler()
    handlers = [stream_handler]
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        handlers.append(file_handler)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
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


def eval_gt_png_data(
    gt_folder: Union[str, Path],
) -> Tuple[Dict, Tuple[int, int]]:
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
# 4. RGB & Heatmap Helpers
# ==============================================================================

def find_rgb_image(rgb_dir: str, frame_key: str) -> Optional[np.ndarray]:
    if not rgb_dir or not os.path.isdir(rgb_dir):
        return None
    frame_int = int(frame_key)
    candidates = [
        f"{frame_key}", f"{frame_int}",
        f"frame_{frame_int:05d}", f"frame_{frame_int:04d}", f"frame_{frame_key}",
        f"image_{frame_int:05d}", f"image_{frame_int:04d}",
        f"r_{frame_int}",
        f"{frame_int:05d}", f"{frame_int:04d}", f"{frame_int:03d}",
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


def generate_heatmap_overlay(
    heatmap_np: np.ndarray,
    rgb_image: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    h_rgb, w_rgb = rgb_image.shape[:2]
    heatmap_resized = cv2.resize(
        heatmap_np, (w_rgb, h_rgb), interpolation=cv2.INTER_LINEAR
    )
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    overlay = cv2.addWeighted(rgb_image, alpha, heatmap_color, 1.0 - alpha, 0)
    return overlay


# ==============================================================================
# 5. IoU Computation — strictly aligned with Script B
#    [ALIGNED-2] 0.5*(smoothed + raw) mixing
#    [ALIGNED-3] *2-1 + clip(0,1) normalization
#    [ALIGNED-4] smooth() on predicted mask
#    [ALIGNED-5] GT resized to pred size, IoU denom +1e-6
# ==============================================================================

def compute_iou_and_save(
    sem_map: torch.Tensor,
    clip_model: MaskCLIPFeaturizer,
    mask_save_dir: Path,
    heatmap_save_dir: Path,
    img_ann: Dict,
    rgb_image: Optional[np.ndarray] = None,
    thresh: float = 0.5,
    heatmap_alpha: float = 0.5,
) -> Dict[str, float]:
    """
    Compute IoU, save masks, and optionally generate heatmap overlays.
    Strictly aligned with Script B's compute_iou_and_save_mask.

    Requires: clip_model.positives == list(img_ann.keys())
              (i.e., set_positives was called with current frame's GT labels)
    """
    # [ALIGNED] Use get_max_across_2D matching Script B
    valid_map = clip_model.get_max_across_2D(sem_map)  # (1, n_prompt, H, W)
    n_head, n_prompt, h_feat, w_feat = valid_map.shape

    iou_results = {}

    for k in range(n_prompt):
        raw_heatmap = valid_map[0][k]  # (H, W) tensor on device

        # ---- [ALIGNED-2] Spatial smoothing: 0.5 * (smoothed + raw) ----
        scale = 30
        kernel = np.ones((scale, scale)) / (scale ** 2)
        np_relev = raw_heatmap.cpu().numpy()
        avg_filtered = cv2.filter2D(np_relev, -1, kernel)
        avg_filtered = torch.from_numpy(avg_filtered).to(raw_heatmap.device)
        mixed_heatmap = 0.5 * (avg_filtered + raw_heatmap)

        # ---- [ALIGNED-3] Normalization: min-max -> *2-1 -> clip(0,1) ----
        output = mixed_heatmap
        output = output - torch.min(output)
        output = output / (torch.max(output) + 1e-9)
        output = output * (1.0 - (-1.0)) + (-1.0)
        output = torch.clip(output, 0, 1)

        heatmap_np = output.cpu().numpy()

        # ---- [ALIGNED-4] Binarise + morphological smooth ----
        mask_pred = (heatmap_np > thresh).astype(np.uint8)
        mask_pred = smooth(mask_pred)

        label_name = clip_model.positives[k]

        # ---- Save predicted mask ----
        save_path = mask_save_dir / f'{label_name}.png'
        if not save_path.parent.exists():
            save_path.parent.mkdir(exist_ok=True, parents=True)
        cv2.imwrite(str(save_path), mask_pred * 255)

        # ---- Save heatmap overlay ----
        if rgb_image is not None:
            overlay = generate_heatmap_overlay(
                heatmap_np, rgb_image, alpha=heatmap_alpha
            )
            heatmap_path = heatmap_save_dir / f'{label_name}.png'
            if not heatmap_path.parent.exists():
                heatmap_path.parent.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(heatmap_path), overlay)

        # ---- [ALIGNED-5] Compute IoU: resize GT to pred size ----
        mask_gt = img_ann[label_name]['mask'].astype(np.uint8)
        if mask_gt.shape != mask_pred.shape:
            target_size = (mask_pred.shape[1], mask_pred.shape[0])
            mask_gt = cv2.resize(
                mask_gt, target_size, interpolation=cv2.INTER_NEAREST
            )

        intersection = np.sum(np.logical_and(mask_gt, mask_pred))
        union = np.sum(np.logical_or(mask_gt, mask_pred))
        iou = np.sum(intersection) / (np.sum(union) + 1e-6)

        iou_results[label_name] = iou

    return iou_results


# ==============================================================================
# 6. Feature Loading & Decoder Builder
# ==============================================================================

def load_feature(feat_path: str) -> np.ndarray:
    """Load a single rendered feature map. Supports .npy and .npz."""
    if feat_path.endswith('.npz'):
        data = np.load(feat_path)
        key = list(data.keys())[0]
        return data[key]
    else:
        return np.load(feat_path)


def build_decoder(args, device):
    """
    Build the decoder based on --decode_mode.

    Returns:
        decode_fn: callable(numpy_HWC) -> torch.Tensor(H, W, clip_dim) on device

    For PCA mode: [ALIGNED-6] operates in numpy space, no .float() roundtrip,
                  matching Script B's data flow exactly.
    """
    if args.decode_mode == 'pca':
        print(f"Loading PCA model from: {args.pca_model_path}")
        pca = joblib.load(args.pca_model_path)
        clip_dim = pca.components_.shape[1]
        print(f"  PCA: {pca.n_components} -> {clip_dim}")

        # [ALIGNED-6] PCA decode: numpy in -> torch out
        # Matches Script B:
        #   flat_compressed = compressed_feat_np.reshape(-1, n_comp)
        #   decoded_feat_np = decode_pca(flat_compressed, pca_model)
        #   decoded_feat = torch.from_numpy(decoded_feat_np).to(device)
        #   decoded_feat = F.normalize(decoded_feat, dim=-1)
        #   sem_feat = decoded_feat.view(h_feat, w_feat, -1)
        def decode_fn(raw_feat_np: np.ndarray) -> torch.Tensor:
            """raw_feat_np: (H, W, pca_dim) numpy -> (H, W, clip_dim) tensor"""
            h, w, c = raw_feat_np.shape
            flat_compressed = raw_feat_np.reshape(-1, c)
            decoded_np = decode_pca(flat_compressed, pca)
            decoded_t = torch.from_numpy(decoded_np).to(device)
            decoded_t = F.normalize(decoded_t, dim=-1)
            return decoded_t.view(h, w, -1)

        return decode_fn

    elif args.decode_mode == 'autoencoder':
        if not HAS_AUTOENCODER:
            raise ImportError(
                "autoencoder.model.Autoencoder is required for AE mode."
            )
        print(f"Loading Autoencoder from: {args.ae_ckpt_path}")
        ae_model = Autoencoder(args.encoder_dims, args.decoder_dims).to(device)
        ckpt = torch.load(args.ae_ckpt_path, map_location=device)
        ae_model.load_state_dict(ckpt)
        ae_model.eval()
        for p in ae_model.parameters():
            p.requires_grad = False
        print(f"  AE encoder_dims: {args.encoder_dims}")
        print(f"  AE decoder_dims: {args.decoder_dims}")

        def decode_fn(raw_feat_np: np.ndarray) -> torch.Tensor:
            """raw_feat_np: (H, W, ae_dim) numpy -> (H, W, clip_dim) tensor"""
            h, w, c = raw_feat_np.shape
            feat_tensor = torch.from_numpy(raw_feat_np).float().to(device)
            flat = feat_tensor.reshape(-1, c)
            decoded = decode_autoencoder(flat, ae_model)
            decoded = F.normalize(decoded, dim=-1)
            return decoded.reshape(h, w, -1)

        return decode_fn

    else:
        raise ValueError(f"Unknown decode_mode: {args.decode_mode}")


# ==============================================================================
# 7. IoU Table Generation — [ALIGNED-8] aligned with Script B
# ==============================================================================

def generate_iou_table(
    all_iou_records: Dict[str, Dict[str, float]],
) -> Tuple[str, float]:
    """
    Generate ASCII table and return global mIoU.
    all_iou_records: { 'class_name': { 'frame_key': iou_value, ... }, ... }
    Returns: (table_string, global_miou)

    Identical to Script B's generate_iou_table.
    """
    if not all_iou_records:
        return "No IoU records found.", float('nan')

    all_frames = set()
    for cls_name, frames_dict in all_iou_records.items():
        all_frames.update(frames_dict.keys())

    sorted_frames = sorted(list(all_frames))
    sorted_classes = sorted(list(all_iou_records.keys()))

    max_cls_len = max(
        [len(c) for c in sorted_classes]
        + [len("Class Name"), len("Overall Average")]
    )
    col_width_cls = max_cls_len + 2
    col_width_frame = max(
        [len(f"frame_{f}") for f in sorted_frames] + [10]
    ) + 2
    col_width_miou = 10

    total_width = (
        col_width_cls
        + len(sorted_frames) * (col_width_frame + 1)
        + (col_width_miou + 1)
        + 2
    )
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

    row_avgs_list = []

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
            row_avgs_list.append(row_avg)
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

    if row_avgs_list:
        global_avg = sum(row_avgs_list) / len(row_avgs_list)
        footer += f"{global_avg:.4f}".center(col_width_miou)
    else:
        global_avg = float('nan')
        footer += "-".center(col_width_miou)

    lines.append(footer)
    lines.append(separator)

    return "\n".join(lines), global_avg


# ==============================================================================
# 8. Main Pipeline
# ==============================================================================

def main():
    # [ALIGNED-9] Seed for reproducibility
    seed_everything(42)

    parser = ArgumentParser(description="Evaluate CLIP feature quality via IoU")

    # ---- mode ----
    parser.add_argument(
        '--decode_mode', type=str, default='pca',
        choices=['pca', 'autoencoder'],
        help='Feature decode mode: pca or autoencoder',
    )

    # ---- dataset / paths ----
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument(
        '--feat_dir', type=str, required=True,
        help='Directory of rendered low-dim feature maps (.npy/.npz)',
    )
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument(
        '--label_folder', type=str, required=True,
        help='GT label folder (frame_XX/label.png)',
    )
    parser.add_argument(
        '--rgb_dir', type=str, default=None,
        help='Optional: directory of RGB images for heatmap overlays',
    )

    # ---- PCA mode ----
    parser.add_argument(
        '--pca_model_path', type=str, default=None,
        help='Path to sklearn PCA model (.pkl) for PCA mode',
    )

    # ---- AE mode ----
    parser.add_argument(
        '--ae_ckpt_path', type=str, default=None,
        help='Path to Autoencoder checkpoint (.pth) for AE mode',
    )
    parser.add_argument(
        '--encoder_dims', type=int, nargs='+',
        default=[256, 128, 64, 32, 3],
        help='Autoencoder encoder dimensions',
    )
    parser.add_argument(
        '--decoder_dims', type=int, nargs='+',
        default=[16, 32, 64, 128, 256, 256, 512],
        help='Autoencoder decoder dimensions',
    )

    # ---- eval params ----
    parser.add_argument('--thresh', type=float, default=0.5)
    parser.add_argument('--heatmap_alpha', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    # Validate mode-specific arguments
    if args.decode_mode == 'pca' and args.pca_model_path is None:
        parser.error("--pca_model_path is required when --decode_mode=pca")
    if args.decode_mode == 'autoencoder' and args.ae_ckpt_path is None:
        parser.error("--ae_ckpt_path is required when --decode_mode=autoencoder")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # ---- Setup output dirs ----
    output_dir = Path(args.output_dir) / args.dataset_name / args.decode_mode
    mask_root = output_dir / 'masks'
    heatmap_root = output_dir / 'heatmaps'
    log_file = output_dir / 'eval.log'
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    logger = get_logger('eval', str(log_file))

    logger.info(f"Decode mode : {args.decode_mode}")
    logger.info(f"Dataset     : {args.dataset_name}")
    logger.info(f"Feature dir : {args.feat_dir}")
    logger.info(f"Label folder: {args.label_folder}")
    logger.info(f"Device      : {device}")
    if args.rgb_dir:
        logger.info(f"RGB dir     : {args.rgb_dir}")
        logger.info(f"Heatmap alpha: {args.heatmap_alpha}")

    # ---- Load GT ----
    gt_ann, (h_gt, w_gt) = eval_gt_png_data(args.label_folder)
    if not gt_ann:
        logger.error("No GT annotations found. Exiting.")
        return
    logger.info(f"GT frames: {len(gt_ann)}, mask size: ({h_gt}, {w_gt})")

    # ---- Build decoder ----
    decode_fn = build_decoder(args, device)

    # ---- Build MaskCLIP model ----
    clip_model = MaskCLIPFeaturizer(device)

    # ---- Check RGB directory ----
    has_rgb = args.rgb_dir is not None and os.path.isdir(args.rgb_dir)
    if has_rgb:
        logger.info(f"RGB directory found: {args.rgb_dir} -> heatmap overlays ENABLED")
    else:
        if args.rgb_dir is not None:
            logger.warning(f"RGB directory not found: {args.rgb_dir} -> heatmap overlays DISABLED")
        else:
            logger.info("No --rgb_dir specified -> heatmap overlays DISABLED")

    # ---- [ALIGNED-7] Feature file matching (aligned with Script B) ----
    all_eval_keys = list(gt_ann.keys())
    valid_eval_keys = []

    print(f"Checking feature availability in {args.feat_dir}...")
    for key in all_eval_keys:
        npy_path_short = os.path.join(args.feat_dir, f"{key}.npy")
        npy_path_long = os.path.join(args.feat_dir, f"frame_{int(key):05d}.npy")
        npy_path_single = os.path.join(args.feat_dir, f"{int(key)}.npy")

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
        logger.error(
            f"No valid feature files found in {args.feat_dir} matching GT frames!"
        )
        return
    logger.info(f"Found {len(valid_eval_keys)} matching feature files.")

    # ---- Evaluate each frame ----
    # [ALIGNED-8] Use Script B's record structure: {class_name: {frame_key: iou}}
    all_iou_records = defaultdict(dict)

    for key, feat_path in tqdm(valid_eval_keys):
        mask_save_dir = mask_root / f'frame_{key}'
        heatmap_save_dir = heatmap_root / f'frame_{key}'

        # Load compressed feature as numpy: (H, W, compressed_dim)
        raw_feat = load_feature(feat_path)
        if raw_feat.ndim == 4 and raw_feat.shape[0] == 1:
            raw_feat = raw_feat[0]
        assert raw_feat.ndim == 3, f"Expected (H, W, C), got {raw_feat.shape}"

        # ---- Decode to full CLIP feature space ----
        # [ALIGNED-6] decode_fn takes numpy input directly for PCA mode
        decoded_feat = decode_fn(raw_feat)  # (H, W, clip_dim) tensor on device

        logger.info(f"Frame {key}: {feat_path}")
        logger.info(
            f"  Decoded: {list(raw_feat.shape)} -> {list(decoded_feat.shape)}"
        )

        # ---- [ALIGNED-1] Get CURRENT FRAME's GT labels only ----
        img_ann = gt_ann[key]
        prompts = [k for k in img_ann.keys()]

        if not prompts:
            continue

        # ---- [ALIGNED-1] Set positives PER FRAME ----
        clip_model.set_positives(prompts)

        logger.info(f"  Labels: {prompts}")

        # ---- Load RGB for overlay ----
        rgb_image = None
        if has_rgb:
            rgb_image = find_rgb_image(args.rgb_dir, key)
            if rgb_image is None:
                logger.warning(
                    f"  RGB image not found for frame {key}, "
                    f"skipping heatmap for this frame."
                )

        # ---- Compute IoU (aligned with Script B) ----
        frame_ious = compute_iou_and_save(
            sem_map=decoded_feat,
            clip_model=clip_model,
            mask_save_dir=mask_save_dir,
            heatmap_save_dir=heatmap_save_dir,
            img_ann=img_ann,
            rgb_image=rgb_image,
            thresh=args.thresh,
            heatmap_alpha=args.heatmap_alpha,
        )

        for label, iou in frame_ious.items():
            all_iou_records[label][key] = iou
            logger.info(f"  {label}: IoU = {iou:.4f}")

    # ---- [ALIGNED-8] Generate table using Script B's format ----
    table_str, overall_miou = generate_iou_table(all_iou_records)

    # Print full table to console
    print("\n" + table_str + "\n")

    # Write table file
    final_iou_path = output_dir / 'final_iou.txt'
    with open(final_iou_path, 'w') as f:
        f.write(table_str)
    logger.info(f"Final IoU table saved to {final_iou_path}")

    # Write mIoU summary (aligned with Script B)
    if not np.isnan(overall_miou):
        print(f"Overall mIoU: {overall_miou:.4f}")
        final_miou_path = output_dir / 'final_miou.txt'
        with open(final_miou_path, 'w') as f:
            f.write(f"{overall_miou:.4f}\n")
        logger.info(
            f"Overall mIoU: {overall_miou:.4f} -> saved to {final_miou_path}"
        )
    else:
        print("Overall mIoU: N/A")
        logger.warning("Overall mIoU is NaN, skipping final_miou.txt")

    # Heatmap summary
    if has_rgb:
        heatmap_root_str = str(heatmap_root)
        if os.path.isdir(heatmap_root_str):
            n_heatmaps = sum(
                len(files) for _, _, files in os.walk(heatmap_root_str)
            )
            logger.info(
                f"Heatmap overlays saved: {n_heatmaps} files under {heatmap_root_str}"
            )
        else:
            logger.warning(
                "Heatmap directory was not created (no RGB images matched?)."
            )

    print(f"\nResults saved to: {output_dir}")
    print(f"Log file: {log_file}")


if __name__ == '__main__':
    main()