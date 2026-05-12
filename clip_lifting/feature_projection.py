
import numpy as np
import torch
import os
import argparse
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tqdm import tqdm
import glob

def load_data(file_path_s, file_path_f):
    """
    加载 _s.npy 和 _f.npy
    """
    if not os.path.exists(file_path_s) or not os.path.exists(file_path_f):
        raise FileNotFoundError(f"Could not find files: {file_path_s} or {file_path_f}")
    
    seg_maps = np.load(file_path_s) # Shape: (4, H, W)
    features = np.load(file_path_f) # Shape: (N, 512)
    return seg_maps, features


def generate_dense_feature_map(seg_map_channel, compressed_features, background_val=0.0):
    """
    核心函数：将 (N, C) 的特征映射回 ( H, W) 的像素，生成 ( C, H, W)
    
    Args:
        seg_map_channel (np.ndarray): 形状 ( H, W)，内容为物体 ID (int)。
        compressed_features (np.ndarray): 形状 (N, C)，压缩后的特征库。
        background_val (float): 背景像素（ID=-1）的填充值，通常为 0。
        
    Returns:
        dense_feat_map (np.ndarray): 形状 (C, H, W)
    """
    H, W = seg_map_channel.shape
    N, C = compressed_features.shape
    
    # 1. 初始化画布 (H, W, C)
    # 默认填充背景值 (通常是零向量)
    dense_feat_map_hwc = np.full((H, W, C), background_val, dtype=np.float32)
    
    # 2. 找到所有有效的像素 (ID != -1)
    # seg_map 中 -1 代表没有被 SAM 识别到的背景区域
    valid_mask = seg_map_channel >= 0
    valid_ids = seg_map_channel[valid_mask].astype(int) # 取出这些像素对应的 ID
    
    # 3. 安全性检查 (防止 ID 越界)
    # 理论上 valid_ids 最大值应该 < N，但为了防止数据不一致报错
    valid_ids = np.clip(valid_ids, 0, N - 1)

    # import pdb; pdb.set_trace()
    
    # 4. 向量化赋值 (Vectorized Assignment) - 速度极快
    # 直接利用 numpy 的高级索引，将对应 ID 的特征填入对应像素
    dense_feat_map_hwc[valid_mask] = compressed_features[valid_ids]
    
    # 5. 调整维度 (H, W, C) -> (C, H, W) 以符合 PyTorch 习惯
    dense_feat_map = dense_feat_map_hwc.transpose(2, 0, 1)
    
    return dense_feat_map   


def generate_multilevel_dense_feature_map(seg_map, compressed_features, background_val=0.0):
    """
    将 (n_levels, H, W) 的索引映射回 (n_levels, H, W, C) 的特征图。
    不需要 for 循环，直接利用 Numpy 向量化操作。
    
    Args:
        seg_map (np.ndarray): 形状 (n_levels, H, W)，内容为物体 ID。
        compressed_features (np.ndarray): 形状 (N, C)，特征库。
        background_val (float): 背景填充值。
        
    Returns:
        dense_feat_map (np.ndarray): 形状 (n_levels, H, W, C)
    """
    n_levels, H, W = seg_map.shape
    N, C = compressed_features.shape

    dense_feat_map = np.full((n_levels, H, W, C), background_val, dtype=np.float32)

    valid_mask = seg_map >=0
    valid_ids = seg_map[valid_mask].astype(int)

    valid_ids = np.clip(valid_ids, 0, N - 1)

    # dense_feat_map[valid_mask] 会选择出形状为 (Total_Valid_Pixels, C) 的区域
    # compressed_features[valid_ids] 也会取出形状为 (Total_Valid_Pixels, C) 的特征
    # 两者形状匹配，直接赋值
    dense_feat_map[valid_mask] = compressed_features[valid_ids]

    return dense_feat_map


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--pca_flag', action='store_true', help='Enable PCA')
    parser.add_argument('--n_components', type=int, default=64)
    args = parser.parse_args()

    flag_use_pca = args.pca_flag
    N_COMPONENTS = args.n_components

    data_path = args.dataset_path
    if flag_use_pca:
        file_path = os.path.join(data_path,f"clip/pca_encode_features_dim{N_COMPONENTS}")
        # file_path = os.path.join(data_path,"clip/pca_features_dim3")
    else:
        file_path = os.path.join(data_path,"clip/language_features_dim3")

    print("File path of source features:", file_path)
    # import ipdb; ipdb.set_trace()
    search_pattern = os.path.join(file_path, "*_f.npy")
    feature_files = sorted(glob.glob(search_pattern))
    # path_s = file_path.replace("_f.npy", "_s.npy")

    if not feature_files:
        print(f"未在 {file_path} 找到任何 _f.npy 文件。")


    print(f"找到 {len(feature_files)} 个特征文件，开始处理...")


    # 设定参数
    # TARGET_DIM = 3   # 你的 Encoder 输出维度 C，比如 3, 16, 32, 64
    SEG_LEVEL = 0  # 选择哪一层分割图？0:default, 1:small, 2:medium, 3:large

    # print(f"目标维度 (C): {TARGET_DIM}, 分割层级 (Level): {SEG_LEVEL}")

    

    for f_path in tqdm(feature_files, desc="Processing features"):

        base_name = os.path.basename(f_path)

        s_path= f_path.replace("_f.npy", "_s.npy")

        seg_map, features_map = load_data(s_path, f_path)
        # import ipdb; ipdb.set_trace()

        # 单层级
        dense_map = generate_dense_feature_map(seg_map[SEG_LEVEL], features_map)

        # 所有层级
        # multilevel_dense_map = generate_multilevel_dense_feature_map(seg_map, features_map)
        if flag_use_pca:
            os.makedirs(f"{data_path}/clip/dense_features_dim{N_COMPONENTS}", exist_ok=True)
            save_path = os.path.join(f"{data_path}/clip/dense_features_dim{N_COMPONENTS}", base_name.replace("_f.npy", f"_dense.npy")) #(n_levels, H, W ,C)
        else:
            os.makedirs(f"{data_path}/clip/dense_features_auto_dim3", exist_ok=True)
            save_path = os.path.join(f"{data_path}/clip/dense_features_auto_dim3", base_name.replace("_f.npy", f"_dense.npy")) #(n_levels, H, W ,C)
        
        np.save(save_path, dense_map)

    print("所有特征文件处理完成")

    
