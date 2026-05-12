import os
import glob
import argparse
import numpy as np
import cv2
from natsort import natsorted
from collections import defaultdict


def compute_iou(mask_pred, mask_gt, threshold=128):
    """计算两个 mask 之间的 IoU"""
    pred_bin = (mask_pred > threshold).astype(np.bool_)
    gt_bin = (mask_gt > threshold).astype(np.bool_)

    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()

    if union == 0:
        return float('nan')  # 两个 mask 都为空
    return intersection / union


def load_mask_gray(path):
    """加载 mask 为灰度图"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    return img


def main():
    parser = argparse.ArgumentParser(description="Evaluate render_sam_mask vs gt_sam (IoU)")
    parser.add_argument('--dataset_path', type=str, required=True, help="Path to the dataset root")
    parser.add_argument('--pred_dir_name', type=str, default="sam/render_sam_mask", help="Predicted mask directory name")
    parser.add_argument('--gt_dir_name', type=str, default="sam/gt_sam", help="GT mask directory name")
    parser.add_argument('--threshold', type=int, default=128, help="Binarization threshold for masks")
    args = parser.parse_args()

    gt_dir = os.path.join(args.dataset_path, args.gt_dir_name)
    pred_dir = os.path.join(args.dataset_path, args.pred_dir_name)

    if not os.path.exists(gt_dir):
        print(f"Error: GT directory not found: {gt_dir}")
        return
    if not os.path.exists(pred_dir):
        print(f"Error: Pred directory not found: {pred_dir}")
        return

    # ========== 1. 收集所有帧和所有 class ==========
    gt_frames = natsorted([
        d for d in os.listdir(gt_dir)
        if os.path.isdir(os.path.join(gt_dir, d))
    ])

    pred_frames = natsorted([
        d for d in os.listdir(pred_dir)
        if os.path.isdir(os.path.join(pred_dir, d)) and d != "id_map_vis"
    ])

    # 只评估两边都有的帧
    common_frames = natsorted(list(set(gt_frames) & set(pred_frames)))
    if not common_frames:
        print("Error: No common frames found between gt and pred directories.")
        return

    print(f"GT frames: {len(gt_frames)}, Pred frames: {len(pred_frames)}, Common: {len(common_frames)}")

    # ========== 2. 遍历所有帧，收集 IoU ==========
    # iou_table[class_name][frame_name] = iou_value
    iou_table = defaultdict(dict)
    all_classes = set()

    for frame_name in common_frames:
        gt_frame_dir = os.path.join(gt_dir, frame_name)
        pred_frame_dir = os.path.join(pred_dir, frame_name)

        # 获取该帧 GT 中的所有 mask 文件
        gt_files = [
            f for f in os.listdir(gt_frame_dir)
            if not f.startswith('.') and os.path.isfile(os.path.join(gt_frame_dir, f))
        ]

        for gt_file in gt_files:
            class_name = os.path.splitext(gt_file)[0]
            gt_ext = os.path.splitext(gt_file)[1]
            all_classes.add(class_name)

            gt_path = os.path.join(gt_frame_dir, gt_file)

            # 在 pred 中查找同名文件（尝试相同扩展名，或其他常见扩展名）
            pred_path = os.path.join(pred_frame_dir, gt_file)
            if not os.path.exists(pred_path):
                # 尝试其他扩展名
                for ext in ['.png', '.jpg', '.jpeg']:
                    alt_path = os.path.join(pred_frame_dir, class_name + ext)
                    if os.path.exists(alt_path):
                        pred_path = alt_path
                        break

            if not os.path.exists(pred_path):
                # pred 中没有该 mask，IoU 视为 0（GT 存在但 pred 缺失）
                iou_table[class_name][frame_name] = 0.0
                continue

            # 加载并计算 IoU
            try:
                gt_mask = load_mask_gray(gt_path)
                pred_mask = load_mask_gray(pred_path)

                # 确保尺寸一致
                if gt_mask.shape != pred_mask.shape:
                    pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)

                iou = compute_iou(pred_mask, gt_mask, threshold=args.threshold)
                iou_table[class_name][frame_name] = iou
            except Exception as e:
                print(f"  Error processing {frame_name}/{class_name}: {e}")
                iou_table[class_name][frame_name] = 0.0

    all_classes = natsorted(list(all_classes))

    # ========== 3. 打印表格 ==========
    # 计算列宽
    class_col_w = max(len("Class Name"), max(len(c) for c in all_classes)) + 2
    frame_col_w = max(len(f) for f in common_frames) + 2
    miou_col_w = max(len("mIoU"), 8) + 2

    lines = []

    # 表头
    header = f"{'Class Name':<{class_col_w}}"
    for frame_name in common_frames:
        header += f" | {frame_name:^{frame_col_w}}"
    header += f" | {'mIoU':^{miou_col_w}}"

    separator = "=" * len(header)
    dash_line = "-" * len(header)

    lines.append(separator)
    lines.append(header)
    lines.append(separator)

    # 每帧的所有有效 IoU（用于计算 per-frame average）
    per_frame_ious = defaultdict(list)
    all_ious = []

    for class_name in all_classes:
        row = f"{class_name:<{class_col_w}}"
        class_ious = []

        for frame_name in common_frames:
            if frame_name in iou_table[class_name]:
                iou_val = iou_table[class_name][frame_name]
                if np.isnan(iou_val):
                    row += f" | {'-':^{frame_col_w}}"
                else:
                    row += f" | {iou_val:^{frame_col_w}.4f}"
                    class_ious.append(iou_val)
                    per_frame_ious[frame_name].append(iou_val)
            else:
                row += f" | {'-':^{frame_col_w}}"

        if class_ious:
            class_miou = np.mean(class_ious)
            all_ious.extend(class_ious)
            row += f" | {class_miou:^{miou_col_w}.4f}"
        else:
            row += f" | {'-':^{miou_col_w}}"

        lines.append(row)

    # ========== 4. Overall Average 行 ==========
    lines.append(dash_line)
    avg_row = f"{'Overall Average':<{class_col_w}}"
    for frame_name in common_frames:
        if per_frame_ious[frame_name]:
            frame_avg = np.mean(per_frame_ious[frame_name])
            avg_row += f" | {frame_avg:^{frame_col_w}.4f}"
        else:
            avg_row += f" | {'-':^{frame_col_w}}"

    if all_ious:
        overall_avg = np.mean(all_ious)
        avg_row += f" | {overall_avg:^{miou_col_w}.4f}"
    else:
        avg_row += f" | {'-':^{miou_col_w}}"

    lines.append(avg_row)
    lines.append(separator)

    # ========== 4. 打印并保存 ==========
    table_str = "\n".join(lines)
    print(f"\n{table_str}")

    # 保存 txt
    txt_path = os.path.join(args.dataset_path, f"eval_iou_{args.pred_dir_name}.txt")
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, 'w') as f:
        f.write(table_str + "\n")
        f.write(f"\nFrames evaluated: {len(common_frames)}\n")
        f.write(f"Classes found:    {len(all_classes)}\n")
        f.write(f"Total IoU pairs:  {len(all_ious)}\n")
        if not np.isnan(overall_avg):
            f.write(f"Overall mIoU:     {overall_avg:.4f}\n")

    print(f"\nResults saved to: {txt_path}")

    # 简要统计
    print(f"\nSummary:")
    print(f"  Frames evaluated: {len(common_frames)}")
    print(f"  Classes found:    {len(all_classes)}")
    print(f"  Total IoU pairs:  {len(all_ious)}")
    if not np.isnan(overall_avg):
        print(f"  Overall mIoU:     {overall_avg:.4f}")


if __name__ == "__main__":
    main()