import os
import glob
import argparse
import numpy as np
import torch
import cv2
import trimesh
from natsort import natsorted
from tqdm import tqdm
from sklearn.decomposition import PCA

from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras, 
    RasterizationSettings, 
    MeshRasterizer
)
# 从 ops 模块导入插值函数
from pytorch3d.ops import interpolate_face_attributes

class SemanticFeatureRenderer:
    def __init__(self, mesh_path, vertex_features, device='cuda'):
        """
        初始化渲染器
        :param mesh_path: Mesh 文件路径 (.ply / .obj)
        :param vertex_features: numpy array, shape (N_vertices, Feature_Dim) 
                                对应每个顶点的语义特征 (如 CLIP embedding)
        :param device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # 1. 加载 Mesh
        print(f"Loading mesh from {mesh_path}...")
        mesh_data = trimesh.load(mesh_path, process=False)

        if isinstance(mesh_data, trimesh.Scene):
            mesh_data = mesh_data.dump(concatenate=True)
            
        self.vertices = torch.from_numpy(mesh_data.vertices).float().to(device)
        self.faces = torch.from_numpy(mesh_data.faces).long().to(device)
        
        # 2. 加载特征
        print(f"Loading feature data shape: {vertex_features.shape}...")
        self.features = torch.from_numpy(vertex_features).float().to(device)
        
       # 检查维度匹配
        if self.features.shape[0] != self.vertices.shape[0]:
            raise ValueError(f"Mismatch! Vertices: {self.vertices.shape[0]}, Features: {self.features.shape[0]}")
        
        self.feature_dim = self.features.shape[1]
        print(f"Mesh loaded. Vertices: {len(self.vertices)}, Feature Dim: {self.feature_dim}")

        # 构建 PyTorch3D Meshes 对象
        # 注意：PyTorch3D 需要 batch 维度，所以加 [ ]
        self.pytorch_mesh = Meshes(verts=[self.vertices], faces=[self.faces])

    def render(self, w2c_pose, K, H, W):
        """
        渲染单帧
        :param w2c_pose: World-to-Camera 矩阵 (4x4 numpy), OpenCV 格式
        :param K: 内参矩阵 (3x3 numpy)
        :param H: 图像高度
        :param W: 图像宽度
        :return: feature_map (H, W, D), mask (H, W)
        """
        # --- 1. 坐标系转换: OpenCV W2C -> PyTorch3D W2C ---
        # OpenCV 相机坐标系:    +X right, +Y down, +Z forward
        # PyTorch3D 相机坐标系: +X left,  +Y up,   +Z forward
        # 关系: x_p3d = -x_cv, y_p3d = -y_cv, z_p3d = z_cv
        
        w2c_tensor = torch.from_numpy(w2c_pose).float().to(self.device)
        
        # 构建转换矩阵: 对角线为 [-1, -1, 1, 1]
        convert_mat = torch.diag(torch.tensor([-1., -1., 1., 1.], device=self.device))
        
        # 组合变换: w2c_p3d = Convert * w2c_cv
        w2c_p3d = convert_mat @ w2c_tensor
        
        # 分解 R, T
        # PyTorch3D 的 PerspectiveCameras 期望 R 是 (N, 3, 3)，T 是 (N, 3)
        # 且 PyTorch3D 内部计算通常使用行向量乘法: points_cam = points_world @ R + T
        # 因此我们需要传入旋转矩阵的转置
        R_in = w2c_p3d[:3, :3].T.unsqueeze(0) # (1, 3, 3)
        T_in = w2c_p3d[:3, 3].unsqueeze(0)    # (1, 3)
        
        # --- 2. 设置相机 (修复报错的关键部分) ---
        # 从 K 矩阵提取焦距和主点
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        
        # 使用 PerspectiveCameras
        # 关键参数:
        # - focal_length: ((fx, fy),)
        # - principal_point: ((cx, cy),)
        # - image_size: ((H, W),)  <- 必须提供
        # - in_ndc=False           <- 必须设置为 False，表示传入的是像素单位，不是 NDC
        cameras = PerspectiveCameras(
            device=self.device,
            R=R_in,
            T=T_in,
            focal_length=torch.tensor([[fx, fy]], dtype=torch.float32, device=self.device),
            principal_point=torch.tensor([[cx, cy]], dtype=torch.float32, device=self.device),
            image_size=torch.tensor([[H, W]], dtype=torch.float32, device=self.device),
            in_ndc=False 
        )

        # --- 3. 设置光栅化器 ---
        raster_settings = RasterizationSettings(
            image_size=(H, W), 
            blur_radius=0.0, 
            faces_per_pixel=1, # 每个像素只取最近的一个面
        )
        
        rasterizer = MeshRasterizer(
            cameras=cameras, 
            raster_settings=raster_settings
        )

        # --- 4. 执行光栅化 ---
        # fragments 包含:
        # - pix_to_face: 每个像素对应的 Face Index (H, W, 1)
        # - bary_coords: 重心坐标 (H, W, 1, 3)
        fragments = rasterizer(self.pytorch_mesh)
        
        # --- 5. 特征插值 ---
        # 获取 Face 对应的特征
        # self.features: (V, D) -> faces_features: (F, 3, D)
        faces_features = self.features[self.faces] # (Num_Faces, 3, Dim)
        
        # 使用 PyTorch3D 内置函数进行插值
        # 输出: (N, H, W, K, D) -> (1, H, W, 1, D)
        pixel_features = interpolate_face_attributes(
            fragments.pix_to_face, 
            fragments.bary_coords, 
            faces_features
        )
        
        # 整理输出维度 (1, H, W, 1, D) -> (H, W, D)
        feat_map = pixel_features[0, :, :, 0, :] 
        
        # 生成 Mask (Face index != -1 的地方有物体)
        mask = fragments.pix_to_face[0, :, :, 0] >= 0
        
        return feat_map.cpu().numpy(), mask.cpu().numpy()

def compute_pca_image(feature_map, mask):
    """
    将高维特征图通过 PCA 降维到 3 通道 RGB 以便可视化
    """
    H, W, C = feature_map.shape
    valid_feats = feature_map[mask]
    
    if valid_feats.shape[0] < 10:
        return np.zeros((H, W, 3), dtype=np.uint8)

    # PCA 降维到 3 维
    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(valid_feats)
    
    # 归一化到 0-255
    pca_feats_min = pca_feats.min(axis=0)
    pca_feats_max = pca_feats.max(axis=0)
    pca_feats_norm = (pca_feats - pca_feats_min) / (pca_feats_max - pca_feats_min + 1e-6)
    pca_feats_norm = (pca_feats_norm * 255).astype(np.uint8)
    
    vis_img = np.zeros((H, W, 3), dtype=np.uint8)
    vis_img[mask] = pca_feats_norm
    return vis_img

def main():
    parser = argparse.ArgumentParser(description="Render 3D Semantic Mesh to 2D Feature Maps")
    parser.add_argument('--dataset_path', type=str, required=True, help="Path to the dataset root")
    # parser.add_argument('--output_path', type=str, default="render_output", help="Path to save rendered features")
    parser.add_argument('--n_components', type=int, default=None,
                        help="Number of PCA components (required only when --mode=feature)")
    parser.add_argument('--vis', action='store_true', help="Enable PCA visualization extraction")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    N_COMPONENTS = args.n_components
    output_path = os.path.join(args.dataset_path, f"clip/render_clip_dim{N_COMPONENTS}")

    # 1. 路径设置
    # mesh_path = os.path.join(args.dataset_path, "mesh", "fused_mesh_feature_uniform2.ply")
    # feature_path = os.path.join(args.dataset_path, "mesh", "fused_feature_attributes_uniform2.npy")
    
    mesh_path = os.path.join(args.dataset_path, "mesh", f"fused_mesh_feature_dim{N_COMPONENTS}.ply")
    feature_path = os.path.join(args.dataset_path, "mesh", f"fused_feature_attributes_dim{N_COMPONENTS}.npy")

    rgb_dir = os.path.join(args.dataset_path, 'vggt_results/rgb')
    pose_dir = os.path.join(args.dataset_path, 'vggt_results/pose')
    intr_dir = os.path.join(args.dataset_path, 'vggt_results/intrinsic')

    # import ipdb;
    # ipdb.set_trace()
    # 2. 加载数据
    if not os.path.exists(mesh_path) or not os.path.exists(feature_path):
        print(f"Error: Mesh or Features not found in {args.dataset_path}/mesh/")
        return

    # 加载特征
    print("Loading features...")
    vertex_features = np.load(feature_path) # (N, D)
    
    # 初始化渲染器
    renderer = SemanticFeatureRenderer(mesh_path, vertex_features, device=device)

    # 3. 获取文件列表
    # 优先找 png, 没有找 jpg
    rgb_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.png')))
    if not rgb_files:
        rgb_files = natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))
    
    pose_files = natsorted(glob.glob(os.path.join(pose_dir, '*.txt')))
    intr_files = natsorted(glob.glob(os.path.join(intr_dir, '*.txt')))

    # 简单对齐检查
    common_length = min(len(rgb_files), len(pose_files), len(intr_files))
    print(f"Found {common_length} frames to render.")

    # 4. 创建输出目录
    feat_out_dir = os.path.join(output_path, "features")
    vis_out_dir = os.path.join(output_path, "vis")
    os.makedirs(feat_out_dir, exist_ok=True)
    if args.vis:
        os.makedirs(vis_out_dir, exist_ok=True)

    # 5. 渲染循环
    for i in tqdm(range(common_length), desc="Rendering"):
        # 读取文件名作为 ID
        stem = os.path.splitext(os.path.basename(rgb_files[i]))[0]
        
        # 读取参数
        w2c = np.loadtxt(pose_files[i]) # (4, 4)
        K = np.loadtxt(intr_files[i])   # (3, 3)
        
        # 读取图像尺寸 (因为不同图片尺寸可能不同，或者有缩放)
        # 如果为了速度，可以只读第一张，但为了稳健建议每张都读 shape
        # 这里只读 header 不解码像素，速度较快
        img_temp = cv2.imread(rgb_files[i])
        if img_temp is None:
            print(f"Warning: Could not read image {rgb_files[i]}")
            continue
        H, W = img_temp.shape[:2]

        # 执行渲染
        # feat_map: (H, W, D), mask: (H, W)
        feat_map, mask = renderer.render(w2c, K, H, W)

        # 保存特征图 (.npy)
        # 建议使用 float16 节省空间，如果精度允许
        save_path = os.path.join(feat_out_dir, f"{stem}.npy")
        np.save(save_path, feat_map.astype(np.float16))

        # 可视化 (可选)
        if args.vis:
            vis_img = compute_pca_image(feat_map, mask)
            cv2.imwrite(os.path.join(vis_out_dir, f"{stem}_pca.png"), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

    print(f"Done! Results saved to {output_path}")

if __name__ == "__main__":
    main()