import json
import numpy as np
import os
from PIL import Image
import argparse
from tqdm import tqdm 

def load_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def build_id_mapping(data, include_background=True):
    """
    从 JSON 数据中提取所有唯一的 ID，并构建映射字典。
    
    Args:
        data: json 数据
        include_background: 是否保留 0 作为背景类 (通常 DEVA 输出的 mask 中 0 是背景)
    
    Returns:
        id_to_idx: {原始ID: 连续索引}
        idx_to_id: {连续索引: 原始ID}
        num_classes: 总类别数
    """
    all_ids = set()
    
    # 1. 遍历所有帧，收集出现过的所有 ID
    for frame in data['annotations']:
        for segment in frame['segments_info']:
            all_ids.add(segment['id'])
            
    # 2. 排序以保证映射的确定性
    sorted_ids = sorted(list(all_ids))
    
    # 3. 构建映射
    id_to_idx = {}
    idx_to_id = {}
    
    current_idx = 0
    
    # 如果需要背景类 (通常 ID 0)，且 JSON 里没有 0，我们手动添加
    if include_background:
        id_to_idx[0] = 0
        idx_to_id[0] = 0
        current_idx = 1
        # 如果 JSON 里包含 0，从 set 里移除以免重复处理
        if 0 in sorted_ids:
            sorted_ids.remove(0)

    for original_id in sorted_ids:
        id_to_idx[original_id] = current_idx
        idx_to_id[current_idx] = original_id
        current_idx += 1
        
    return id_to_idx, idx_to_id, current_idx

def mask_to_one_hot(mask_path, id_to_idx, num_classes):
    """
    读取灰度 Mask 图片并转换为 One-Hot 编码。
    
    Args:
        mask_path: Mask 图片路径
        id_to_idx: ID 映射字典
        num_classes: 类别总数
        
    Returns:
        one_hot_mask: shape 为 (H, W, num_classes) 的 numpy 数组
    """
    # 1. 读取图片 (假设是单通道灰度图，像素值即为 ID)
    mask = Image.open(mask_path).convert('L') # 确保转为单通道
    mask_np = np.array(mask)
    
    # 2. 创建一个 lookup table (查找表) 用于快速映射
    # 假设最大 ID 不超过 255 (如果是 16位图，需要增加这个大小)
    max_id_in_image = mask_np.max()
    lookup_size = max(max_id_in_image + 1, 256)
    
    lookup_table = np.zeros(lookup_size, dtype=np.int64)
    
    # 填充查找表：默认映射到 0 (背景)，已知的 ID 映射到对应索引
    for original_id, idx in id_to_idx.items():
        if original_id < lookup_size:
            lookup_table[original_id] = idx
            
    # 3. 将原始 Mask 的 ID 映射为连续索引 (0, 1, 2...)
    mapped_mask = lookup_table[mask_np]
    
    # 4. 生成 One-Hot
    # np.eye 生成单位矩阵，通过索引直接取行向量
    one_hot_mask = np.eye(num_classes, dtype=np.uint8)[mapped_mask]
    
    return one_hot_mask

# ================= 使用示例 =================

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    args = parser.parse_args()
    # 1. 设置路径
    dataset_path = args.dataset_path
    json_file = os.path.join(dataset_path, 'sam/pred.json' ) # 你的 json 文件路径
    # 假设你的 mask 图片在 Annotations 文件夹下 (DEVA 的标准输出结构)
    mask_folder =  os.path.join(dataset_path, 'sam/object_mask' )

    # 设置输出路径
    output_folder = os.path.join(dataset_path, 'sam/object_mask_onehot')
    os.makedirs(output_folder, exist_ok=True)
    print(f"输出目录已创建: {output_folder}")

    # 2. 加载并构建映射
    if os.path.exists(json_file):
        data = load_json(json_file)
        id_map, idx_map, num_classes = build_id_mapping(data, include_background=True)

        print(f"检测到 {len(id_map)} 个唯一类别 (包含背景).")
        print(f"总类别数 (num_classes): {num_classes}")
        
        # 保存映射关系，以备后续查阅 (可选)
        mapping_save_path = os.path.join(dataset_path, 'sam/id_mapping.json')
        with open(mapping_save_path, 'w') as f:
            json.dump(id_map, f, indent=4)
        print(f"ID 映射表已保存至: {mapping_save_path}")

        # 3. 遍历所有帧进行转换并保存
        print("开始转换 Mask...")
        
        # 使用 tqdm 显示进度条，如果没有安装 tqdm，可以将 range 改为 data['annotations']
        for frame_info in tqdm(data['annotations'], desc="Processing"):
            file_name_jpg = frame_info['file_name'] # e.g., frame_00003.jpg
            
            # 构造输入 mask 路径 (假设是 .png)
            mask_filename = file_name_jpg.replace('.jpg', '.png')
            mask_path = os.path.join(mask_folder, mask_filename)
            
            # 构造输出 npy 路径
            save_filename = file_name_jpg.replace('.jpg', '.npy')
            save_path = os.path.join(output_folder, save_filename)
            
            if os.path.exists(mask_path):
                # 转换
                one_hot = mask_to_one_hot(mask_path, id_map, num_classes)
                
                # 保存为 .npy 文件
                # one_hot shape: (H, W, num_classes)
                np.save(save_path, one_hot)
            else:
                print(f"警告: 找不到文件 {mask_path}，跳过。")

        print("所有处理完成！")

    else:
        print(f"错误: 找不到 {json_file}")