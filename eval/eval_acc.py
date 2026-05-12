"""
从 data_path/eval_result_clip/dataset_name/final_iou.txt 中解析 IoU 表格，
统计每个场景的 mIoU / Acc@0.25 / Acc@0.50，并输出汇总表格。

Usage:
    python compute_macc.py \
        --data_path /path/to/data \
        --dataset_names figurines ramen teatime waldo_kitchen
"""

import numpy as np
import os
import argparse
from collections import OrderedDict


# ============================================================
# 解析 final_iou.txt 表格
# ============================================================
def parse_iou_table(filepath):
    """
    解析 final_iou.txt，提取：
      - all_ious:     所有有效的 per-(class, frame) IoU 值（不含 '-'）
      - class_mious:  每个类别的 mIoU（表格最后一列）
      - overall_miou: Overall Average 行的 mIoU
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    all_ious = []                    # 所有单帧 IoU
    class_mious = OrderedDict()      # class_name -> mIoU
    overall_miou = None

    header_found = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # 跳过分隔线
        if stripped.startswith("===") or stripped.startswith("---"):
            continue

        # 检测表头行
        if "Class Name" in stripped and "mIoU" in stripped:
            header_found = True
            continue

        # 只解析表头之后的数据行
        if not header_found or "|" not in stripped:
            continue

        parts = [p.strip() for p in stripped.split("|")]
        parts = [p for p in parts if p != ""]      # 去掉首尾空串

        if len(parts) < 2:
            continue

        name = parts[0]
        miou_str = parts[-1]
        frame_vals = parts[1:-1]                    # 中间列 = 各帧 IoU

        # ---------- Overall Average 行 ----------
        if "overall" in name.lower() or "average" in name.lower():
            try:
                overall_miou = float(miou_str)
            except ValueError:
                pass
            continue

        # ---------- 普通类别行 ----------
        # 收集该类别在各帧上的有效 IoU
        for v in frame_vals:
            if v == "-":
                continue
            try:
                all_ious.append(float(v))
            except ValueError:
                pass

        # 收集该类别的 mIoU
        try:
            class_mious[name] = float(miou_str)
        except ValueError:
            pass

    return all_ious, class_mious, overall_miou


# ============================================================
# 指标计算
# ============================================================
def compute_metrics(ious):
    """返回 (mIoU, Acc@0.25, Acc@0.50, n_samples)"""
    ious = np.array(ious, dtype=np.float64)
    n = len(ious)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    miou = float(np.mean(ious))
    acc_025 = float((ious > 0.25).sum() / n)
    acc_050 = float((ious > 0.5).sum() / n)
    return miou, acc_025, acc_050, n


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="统计每个场景的 mIoU / Acc@0.25 / Acc@0.50"
    )
    parser.add_argument("--data_path", type=str, required=True,
                        help="数据根目录")
    parser.add_argument("--dataset_names", nargs="+", required=True,
                        help="场景名称列表")
    parser.add_argument("--eval_dir", type=str, default="eval_result_final",
                        help="评估结果子目录名 (default: eval_result_clip)")
    parser.add_argument("--iou_file", type=str, default="final_iou.txt",
                        help="IoU 表格文件名 (default: final_iou.txt)")
    args = parser.parse_args()

    # ---- 逐场景解析 ----
    results = OrderedDict()

    for scene in args.dataset_names:
        path = os.path.join(args.data_path, args.eval_dir, scene, args.iou_file)

        if not os.path.exists(path):
            print(f"  ⚠️  {scene}: 文件不存在 → {path}，跳过")
            continue

        all_ious, class_mious, overall_miou = parse_iou_table(path)

        if len(all_ious) == 0:
            print(f"  ⚠️  {scene}: 未解析到有效 IoU，跳过")
            continue

        # Acc 基于所有单帧 IoU 计算
        _, acc_025, acc_050, n = compute_metrics(all_ious)

        # mIoU 优先使用表格中的 Overall Average（= mean of per-class mIoU）
        miou = overall_miou if overall_miou is not None else np.mean(list(class_mious.values()))

        results[scene] = {
            "mIoU":     miou,
            "Acc@0.25": acc_025,
            "Acc@0.50": acc_050,
            "n_samples": n,
            "n_classes": len(class_mious),
        }

    if not results:
        print("❌ 没有找到有效的 IoU 结果文件，请检查路径。")
        return

    # ---- 打印汇总表格 ----
    W = 75
    print()
    print("=" * W)
    print("  Performance Comparison (mAcc)")
    print()
    header = (f"  {'Dataset':<20s} | {'mIoU':>8s} | {'Acc@0.25':>8s} | {'Acc@0.50':>8s}")
    print(header)
    print("-" * W)

    all_miou, all_acc025, all_acc050 = [], [], []

    for scene, m in results.items():
        print(f"  {scene:<20s} | {m['mIoU']:>8.4f} | {m['Acc@0.25']:>8.4f} | {m['Acc@0.50']:>8.4f}")
        all_miou.append(m["mIoU"])
        all_acc025.append(m["Acc@0.25"])
        all_acc050.append(m["Acc@0.50"])

    print("-" * W)
    avg_miou  = np.mean(all_miou)
    avg_025   = np.mean(all_acc025)
    avg_050   = np.mean(all_acc050)
    print(f"  {'OVERALL AVERAGE':<20s} | {avg_miou:>8.4f} | {avg_025:>8.4f} | {avg_050:>8.4f}")
    print("=" * W)
    print()

    # ---- 保存到文件 ----
    output_path = os.path.join(args.data_path, args.eval_dir, "macc_summary.txt")
    with open(output_path, "w") as f:
        f.write("=" * W + "\n")
        f.write("  Performance Comparison (mAcc)\n\n")
        f.write(header + "\n")
        f.write("-" * W + "\n")
        for scene, m in results.items():
            f.write(f"  {scene:<20s} | {m['mIoU']:>8.4f} | {m['Acc@0.25']:>8.4f} | {m['Acc@0.50']:>8.4f}\n")
        f.write("-" * W + "\n")
        f.write(f"  {'OVERALL AVERAGE':<20s} | {avg_miou:>8.4f} | {avg_025:>8.4f} | {avg_050:>8.4f}\n")
        f.write("=" * W + "\n")

    print(f"📄 汇总结果已保存至: {output_path}")


if __name__ == "__main__":
    main()