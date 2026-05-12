from sklearn.decomposition import PCA
import numpy as np
import torch
import torch.nn.functional as F
import os
import joblib 
import argparse
import glob
import time
import shutil

# 假设 feats 是形状为 (Total_Samples, C) 的大量特征采样数据
def fit_pca(feats, n_components):
    # feats shape: (N_samples, n_features)
    pca = PCA(n_components=n_components, svd_solver='full')
    pca.fit(feats)
    return pca

# 编码：(N, C) -> (N, n_components)
def encode_pca(feat, pca, n_components):
    # feat: (N, C) Tensor
    feat_np = feat.cpu().numpy()
    
    # transform: (N, n_components)
    compressed_np = pca.transform(feat_np)
    
    # back to Tensor
    compressed_tensor = torch.from_numpy(compressed_np).float()

    return compressed_tensor

# 解码：(N, n_components) -> (N, C)
def decode_pca(compressed, pca, n_features):
    # compressed: (N, n_components) Tensor
    compressed_np = compressed.cpu().numpy()
    
    # inverse_transform: (N, C)
    restored_np = pca.inverse_transform(compressed_np)
    
    # back to Tensor
    restored_tensor = torch.from_numpy(restored_np).float()

    return restored_tensor

# def l2_loss(compressed, original):
#     return ((compressed - original) ** 2).mean()

# def cos_loss(compressed, original):
#     # import ipdb; ipdb.set_trace()
#     return 1 - F.cosine_similarity(compressed, original, dim=1).mean()

def calculate_pca_reconstruction_loss(original_feats, pca, n_components):
    """
    计算 PCA 压缩再恢复后的余弦相似度损失。
    
    Args:
        original_feats (torch.Tensor): 形状 (N, C) 的原始特征
        pca (sklearn.decomposition.PCA): 训练好的 PCA 对象
        
    Returns:
        loss (torch.Tensor): 标量损失值 (1 - 平均余弦相似度)
        similarity_map (torch.Tensor): (N,) 每个点的相似度
        reconstructed_feats (torch.Tensor): (N, C) 重构后的特征
    """
    original_feats = original_feats.float()
    n_features = original_feats.shape[1] # C is at index 1 now

    compressed_feats = encode_pca(original_feats, pca, n_components)
    reconstructed_feats = decode_pca(compressed_feats, pca, n_features)

    device = original_feats.device
    reconstructed_feats = reconstructed_feats.to(device)

    # 计算模长 (dim=1, 因为是 N, C)
    norms = torch.norm(original_feats, dim=1)
    # 创建掩码：只关心模长 > 1e-3 的有效特征点
    valid_mask = norms > 1e-3

    # 计算余弦相似度 (dim=1)
    similarity_map = F.cosine_similarity(original_feats, reconstructed_feats, dim=1, eps=1e-8)

    # 只计算有效区域的 Loss
    if valid_mask.sum() > 0:
        loss = 1.0 - similarity_map[valid_mask].mean()
        valid_sim = similarity_map[valid_mask]
    else:
        loss = torch.tensor(0.0)
        valid_sim = similarity_map

    return loss, valid_sim, reconstructed_feats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--n_components', type=int, default=64)
    args = parser.parse_args()

    N_COMPONENTS = args.n_components
    TRAIN_SAMPLE_RATE = 1.0

    dataset_path = args.dataset_path
    input_dir = f"{dataset_path}/clip/language_features"
    output_dir = f"{dataset_path}/clip/pca_encode_features_dim{N_COMPONENTS}"
    model_save_path = f"{dataset_path}/clip/pca_model_dim{N_COMPONENTS}.pkl"


    if not os.path.exists(input_dir):
        print(f"错误：输入文件夹 {input_dir} 不存在")
        return

    os.makedirs(output_dir, exist_ok=True)

    npy_files = sorted(glob.glob(os.path.join(input_dir, "*_f.npy")))
    if not npy_files:
        print("未找到 _f.npy 文件")
        return

    print(f"找到 {len(npy_files)} 个特征文件。")

    # copy the segmentation map
    for filename in os.listdir(input_dir):
        if filename.endswith("_s.npy"):
            source_path = os.path.join(input_dir, filename)
            target_path = os.path.join(output_dir, filename)
            shutil.copy(source_path, target_path)

    start_pca = time.time()

    # ================= 第一阶段：收集数据并训练 PCA =================
    print("-" * 50)
    print("阶段 1/3: 读取数据并训练全局 PCA 模型...")

    training_data_list = []

    for idx, fpath in enumerate(npy_files):
        # 加载数据，预期形状 (N, C)
        feat = np.load(fpath)

        s_path= fpath.replace("_f.npy", "_s.npy")
        # seg_maps = np.load(s_path) # Shape: (4, H, W)
        # n0 = np.max(seg_maps[0])
        # import ipdb; ipdb.set_trace()
        # 确保是 2D 数组
        if len(feat.shape) != 2:
            print(f"警告: 文件 {fpath} 形状为 {feat.shape}，跳过。预期形状应为 (N, C)。")
            continue

        # feat = feat[:n0]
        # feat = feat[seg_maps[0]]

        # 随机采样以节省内存 (可选)
        if TRAIN_SAMPLE_RATE < 1.0:
            num_samples = int(feat.shape[0] * TRAIN_SAMPLE_RATE)
            if num_samples > 0:
                indices = np.random.choice(feat.shape[0], num_samples, replace=False)
                sampled_feat = feat[indices]
                training_data_list.append(sampled_feat)
        else:
            training_data_list.append(feat)

        if (idx + 1) % 10 == 0:
            print(f"  已读取 {idx + 1}/{len(npy_files)} 用于训练...")

    if not training_data_list:
        print("没有有效的训练数据。")
        return

    # 合并所有采样数据 (Total_N, C)
    train_data_block = np.concatenate(training_data_list, axis=0)

    # 计算模长用于归一化 (axis=1, 因为是 N, C)
    print("max norm length", np.max(np.linalg.norm(train_data_block, axis=1)))
    print("min norm length", np.min(np.linalg.norm(train_data_block, axis=1)))
    
    # 归一化：除以模长
    train_data_block = train_data_block / (np.linalg.norm(train_data_block, axis=1, keepdims=True) + 1e-6)
    
    print(f"  训练数据收集完毕，总样本数: {train_data_block.shape}")

    print("max norm length (after norm)", np.max(np.linalg.norm(train_data_block, axis=1)))
    
    # 训练并保存 PCA
    pca_model = fit_pca(train_data_block, n_components=N_COMPONENTS)
    print(f"  PCA 解释方差比 (前{N_COMPONENTS}维总和): {np.sum(pca_model.explained_variance_ratio_):.4f}")
    
    # ================= 第二阶段：保存模型 =================
    print("-" * 50)
    print(f"阶段 2/3: 保存 PCA 模型至 {model_save_path}")
    joblib.dump(pca_model, model_save_path)
    print("  模型保存成功。")

    # ================= 第三阶段：批量压缩并保存 =================
    print("-" * 50)
    print("阶段 3/3: 批量压缩特征并保存...")
    
    for idx, fpath in enumerate(npy_files):
        filename = os.path.basename(fpath)
        save_path = os.path.join(output_dir, filename)

        feat_numpy = np.load(fpath)
        
        if len(feat_numpy.shape) != 2:
            continue

        feat_tensor = torch.from_numpy(feat_numpy)

        # import ipdb; ipdb.set_trace()
        
        # 归一化 (dim=1)
        feat_tensor = feat_tensor / (torch.norm(feat_tensor, dim=1, keepdim=True) + 1e-6)

        # 编码
        compressed_tensor = encode_pca(feat_tensor, pca_model, N_COMPONENTS)

        compressed_numpy = compressed_tensor.cpu().numpy()
        np.save(save_path, compressed_numpy)

        if True:
            # 还原用于验证
            rec_feat = decode_pca(compressed_tensor, pca_model, n_features=feat_numpy.shape[1])

            norms = torch.norm(feat_tensor, dim=1)
            valid_mask = norms > 1e-3

            # 计算相似度 (dim=1)
            sim_map = F.cosine_similarity(feat_tensor, rec_feat, dim=1, eps=1e-8)
            
            if valid_mask.sum() > 0:
                avg_sim = sim_map[valid_mask].mean().item()
            else:
                avg_sim = 0.0

            print(f"  [{idx+1}/{len(npy_files)}] {filename} -> 压缩后形状: {compressed_numpy.shape} | 还原相似度: {avg_sim:.4f}")

    end_pca = time.time()
    dur_pca = end_pca - start_pca

    print("-" * 50)
    print("所有处理完成！")
    print(f"原始特征目录: {input_dir}")
    print(f"压缩特征目录: {output_dir}")
    print(f"PCA模型路径: {model_save_path}")

    print(f"PCA压缩时间：{dur_pca:.2f} s")


if __name__ == "__main__":
    main()