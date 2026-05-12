import os
import cv2
import numpy as np
import pandas as pd
import argparse
import re
from pathlib import Path
from datetime import datetime

def calculate_iou(gt_mask, pred_mask):
    """
    计算二值 Mask 的 IoU
    """
    # 确保是二值 (0, 1)
    gt_mask = (gt_mask > 127).astype(np.uint8)
    pred_mask = (pred_mask > 127).astype(np.uint8)

    intersection = np.logical_and(gt_mask, pred_mask)
    union = np.logical_or(gt_mask, pred_mask)
    
    union_sum = np.sum(union)
    if union_sum == 0:
        return 0.0
    
    return np.sum(intersection) / union_sum

def print_and_save(text, file_handle):
    print(text)
    if file_handle:
        file_handle.write(text + '\n')

def format_value(val):
    """格式化单元格数据：如果是 NaN 返回 -，否则返回 4位小数"""
    if pd.isna(val):
        return "-"
    return f"{val:.4f}"

def extract_number(folder_name):
    """
    从文件夹名称中提取数字，用于排序和配对。
    例如: 'frame_05' -> 5, '02' -> 2, 'view_10' -> 10
    如果找不到数字，返回 -1
    """
    match = re.search(r'\d+', folder_name)
    if match:
        return int(match.group())
    return -1

def main(eval_root, gt_root):
    # 1. 准备工作
    gt_path = Path(gt_root) 
    pred_path = Path(eval_root) / 'masks'
    
    # 获取所有子文件夹
    gt_subdirs = [d for d in gt_path.iterdir() if d.is_dir()]
    pred_subdirs = [d for d in pred_path.iterdir() if d.is_dir()]

    # 建立映射关系: 数字 ID -> 文件夹路径
    # 这样即使 GT 叫 "02" 而 Pred 叫 "frame_02"，只要数字一样就能配对
    gt_map = {}
    for d in gt_subdirs:
        num = extract_number(d.name)
        if num != -1:
            gt_map[num] = d

    pred_map = {}
    for d in pred_subdirs:
        num = extract_number(d.name)
        if num != -1:
            pred_map[num] = d

    # 找出共有的 ID (即需要评估的视角)
    common_ids = sorted(list(set(gt_map.keys()) & set(pred_map.keys())))
    
    if not common_ids:
        print(f"Error: No matching folders found between GT and Pred based on numeric ID.")
        print(f"GT folders: {[d.name for d in gt_subdirs]}")
        print(f"Pred folders: {[d.name for d in pred_subdirs]}")
        return

    # 字典结构: data[class_name][test_view_name] = iou
    data = {}
    all_classes = set()

    print(f"Start evaluating...")
    print(f"GT Root: {gt_path}")
    print(f"Pred Root: {pred_path}")
    print(f"Found {len(common_ids)} matching views: {common_ids}")

    # 2. 遍历每个共有的视角 ID
    for view_id in common_ids:
        current_gt_dir = gt_map[view_id]
        current_pred_dir = pred_map[view_id]
        
        # 为了表格列名统一，使用 GT 的文件夹名作为列名，或者统一格式化
        # 这里为了兼容性，我们使用 GT 的原始文件夹名作为列标识
        view_col_name = current_gt_dir.name 
        
        # 获取该视角下 GT 里的所有图片文件 (假设文件名即为类别名)
        gt_files = [f for f in os.listdir(current_gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for filename in gt_files:
            file_stem = os.path.splitext(filename)[0] # 去除后缀作为类名
            class_name = file_stem
            all_classes.add(class_name)
            
            if class_name not in data:
                data[class_name] = {}

            # 读取 GT
            gt_img_path = current_gt_dir / filename
            gt_img = cv2.imread(str(gt_img_path), cv2.IMREAD_GRAYSCALE)
            
            # 寻找对应的 Pred
            search_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
            pred_img_path = None
            
            for ext in search_extensions:
                # 构造候选文件名： green apple + .png
                candidate_name = f"{file_stem}{ext}"
                candidate_path = current_pred_dir / candidate_name
                
                if candidate_path.exists():
                    pred_img_path = candidate_path
                    break # 找到了就停止尝试其他后缀
            # import ipdb; ipdb.set_trace()
            iou = 0.0
            if pred_img_path is None:
                # 情况：有 GT 但没有 Pred -> IoU = 0
                # print(f"Warning: Pred mask not found for class '{class_name}' in view {view_id}")
                iou = 0.0
            else:
                pred_img = cv2.imread(str(pred_img_path), cv2.IMREAD_GRAYSCALE)
                if pred_img is None:
                    # 文件存在但无法读取
                    iou = 0.0
                elif pred_img.shape != gt_img.shape:
                    # print(f"Warning: Shape mismatch for {class_name} in View {view_id}. GT: {gt_img.shape}, Pred: {pred_img.shape}")
                    pred_img = cv2.resize(pred_img, (gt_img.shape[1], gt_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    iou = calculate_iou(gt_img, pred_img)
                else:
                    iou = calculate_iou(gt_img, pred_img)
            
            # 记录数据
            data[class_name][view_col_name] = iou

    # 3. 构建 DataFrame
    df = pd.DataFrame(data).T # 转置，让行是 Class，列是 Test Views
    
    # 确保所有 common_ids 对应的列都在 (即使某些 view 没有任何 mask)
    all_view_cols = [gt_map[vid].name for vid in common_ids]
    for col in all_view_cols:
        if col not in df.columns:
            df[col] = np.nan

    # 按列名排序 (基于提取出的数字 ID)
    def sort_key(col_name):
        return extract_number(col_name)
            
    sorted_cols = sorted(df.columns, key=sort_key)
    df = df[sorted_cols]
    
    # 按行名(Class Name)排序
    df = df.sort_index()

    # 4. 计算统计数据
    # 计算每行的 mIoU (忽略 NaN)
    df['mIoU'] = df.mean(axis=1, skipna=True)
    
    # 计算每列的 Average (忽略 NaN)
    col_avgs = df.mean(axis=0, skipna=True)
    
    # 5. 格式化输出 (模拟截图样式)
    # 创建保存路径
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_file_path = Path(eval_root) / f"iou_result.log"
    
    with open(save_file_path, 'w', encoding='utf-8') as f:
        
        # 定义列宽
        col_width = 12
        name_width = 21
        
        header_line = "=" * (name_width + (col_width + 3) * (len(df.columns)) + 3)
        dash_line = "-" * (name_width + (col_width + 3) * (len(df.columns)) + 3)
        
        # 打印表头
        print_and_save(header_line, f)
        header_str = f"{'Class Name':<{name_width}} | " + " | ".join([f"{c:^{col_width}}" for c in df.columns])
        print_and_save(header_str, f)
        print_and_save(dash_line, f)
        
        # 打印每一行数据
        for idx, row in df.iterrows():
            row_str = f"{idx:<{name_width}} | "
            vals = []
            for col in df.columns:
                vals.append(f"{format_value(row[col]):^{col_width}}")
            row_str += " | ".join(vals)
            print_and_save(row_str, f)
            
        print_and_save(dash_line, f)
        
        # 打印 Overall Average
        avg_str = f"{'Overall Average':<{name_width}} | "
        avg_vals = []
        for col in df.columns:
            val = col_avgs[col]
            avg_vals.append(f"{format_value(val):^{col_width}}")
        avg_str += " | ".join(avg_vals)
        
        print_and_save(avg_str, f)
        print_and_save(header_line, f)

    print(f"\nResult saved to: {save_file_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument('--dataset_name', type=str, default='bed', help='Path to folder containing gt ande frame_*')
    parser.add_argument('--eval_path', type=str, default='3D_OVS/eval_result/bed', help='Path to folder containing gt ande frame_*')
    parser.add_argument('--gt_path', type=str, default='3D_OVS/bed/label', help='Path to GT folder containing test_*')
    # parser.add_argument('--pred_path', type=str, default='output/lerf_ovs/eval_result/figurines', help='Path to Prediction folder containing frame_*')
    # parser.add_argument('--save_path', type=str, default='output/lerf_ovs/eval_result/figurines', help='Path to save the log file')
    
    args = parser.parse_args()

    main(args.eval_path, args.gt_path)