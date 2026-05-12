import os
import torch
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True

from utils.general_utils import pytorch_gc
from argparse import ArgumentParser
from PIL import Image
import numpy as np
from tqdm import tqdm, trange
import cv2
from typing import Any, Dict, Generator, List
import matplotlib.pyplot as plt
import time
import json
import warnings
import torch.nn as nn
import torchvision.transforms as T
import torch.nn.functional as F
import maskclip_onnx


# ----------------------
# 辅助函数
# ----------------------
def resize_image(img, longest_edge):
    width, height = img.size
    if width > height:
        ratio = longest_edge / width
    else:
        ratio = longest_edge / height
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    return img.resize((new_width, new_height), Image.BILINEAR)


def is_valid_image(filename):
    ext_test_flag = any(filename.lower().endswith(extension) for extension in ['.png', '.jpg', '.jpeg'])
    is_file_flag = os.path.isfile(filename)
    return ext_test_flag and is_file_flag


def show_anns(anns):
    if len(anns) == 0:
        return
    img = np.ones((anns.shape[1], anns.shape[2], 4))
    img[:, :, 3] = 0
    for ann in range(anns.shape[0]):
        m = anns[ann].bool()
        m = m.cpu().numpy()
        color_mask = np.concatenate([np.random.random(3), [1]])
        img[m] = color_mask
    return img


def batch_iterator(batch_size: int, *args) -> Generator[List[Any], None, None]:
    assert len(args) > 0 and all(
        len(a) == len(args[0]) for a in args
    ), "Batched iteration must have inputs of all the same size."
    n_batches = len(args[0]) // batch_size + int(len(args[0]) % batch_size != 0)
    for b in range(n_batches):
        yield [arg[b * batch_size: (b + 1) * batch_size] for arg in args]


# ----------------------
# MaskCLIP 模型定义
# ----------------------
class MaskCLIPFeaturizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.preprocess = maskclip_onnx.clip.load(
            "ViT-B/16",
            download_root=os.getenv('TORCH_HOME', os.path.join(os.path.expanduser('~'), '.cache', 'torch'))
        )
        self.model.eval()
        self.patch_size = self.model.visual.patch_size

    def forward(self, img):
        b, _, input_size_h, input_size_w = img.shape
        patch_h = input_size_h // self.patch_size
        patch_w = input_size_w // self.patch_size
        features = self.model.get_patch_encodings(img).to(torch.float32)
        return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)


# ----------------------
# 加载所有模型（只调一次）
# ----------------------
def load_all_models(mobilesamv2_encoder_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading MaskCLIP...")
    clip_model = MaskCLIPFeaturizer().cuda().eval()

    print("Loading MobileSAMV2...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="Overwriting.*in registry")
        mobilesamv2, ObjAwareModel, predictor = torch.hub.load(
            "RogerQi/MobileSAMV2", mobilesamv2_encoder_name
        )

    mobilesamv2.to(device=device)
    mobilesamv2.eval()

    return clip_model, mobilesamv2, ObjAwareModel, predictor, device


# ----------------------
# 处理单个数据集
# ----------------------
def process_single_dataset(base_dir, clip_model, mobilesamv2, ObjAwareModel, predictor, device, args):
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    yolo_iou = 0.9
    yolo_conf = 0.4

    raw_transform = T.Compose([
        T.ToTensor(),
        norm
    ])

    image_dir = os.path.join(base_dir, 'vggt_results/rgb')
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"Images directory not found at: {image_dir}")

    train_list_path = os.path.join(base_dir, 'train_list.txt')
    if not os.path.exists(train_list_path):
        raise FileNotFoundError(f"train_list.txt not found at: {train_list_path}")

    with open(train_list_path, 'r') as f:
        train_files = [line.strip() for line in f.readlines() if line.strip()]

    image_paths = []
    for filename in train_files:
        name_prefix = os.path.splitext(filename)[0]
        matched_files = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if os.path.splitext(f)[0] == name_prefix
        ]
        if matched_files:
            image_paths.extend(matched_files)
        else:
            print(f"Warning: Image listed in train_list.txt not found or invalid: {filename}")

    print(f"Found {len(image_paths)} valid images.")

    output_dir = os.path.join(base_dir, 'clip/language_features')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(image_paths)} images in train_list.txt. Saving to {output_dir}")

    t_extract_start = time.time()
    for i in trange(len(image_paths)):
        image_file_path = image_paths[i]
        file_name = os.path.splitext(os.path.basename(image_file_path))[0]

        save_path_s = os.path.join(output_dir, f"{file_name}_s.npy")
        save_path_f = os.path.join(output_dir, f"{file_name}_f.npy")
        save_mask_path = os.path.join(output_dir, f"{file_name}_mask.png")

        image = cv2.imread(image_file_path)
        if max(image.shape[:2]) > args.sam_size:
            if image.shape[0] > image.shape[1]:
                image = cv2.resize(image, (int(args.sam_size * image.shape[1] / image.shape[0]), args.sam_size))
            else:
                image = cv2.resize(image, (args.sam_size, int(args.sam_size * image.shape[0] / image.shape[1])))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        raw_img_H, raw_img_W = image.shape[:2]

        # 1. Object Detection (YOLO)
        obj_results = ObjAwareModel(image, device=device, imgsz=args.sam_size, conf=yolo_conf, iou=yolo_iou, verbose=False)

        # 2. Segmentation (MobileSAM)
        predictor.set_image(image)
        input_boxes1 = obj_results[0].boxes.xyxy
        input_boxes = input_boxes1.cpu().numpy()
        input_boxes = predictor.transform.apply_boxes(input_boxes, predictor.original_size)
        input_boxes = torch.from_numpy(input_boxes).cuda()

        sam_mask = []
        image_embedding = predictor.features
        prompt_embedding_base = mobilesamv2.prompt_encoder.get_dense_pe()

        for (batch_boxes,) in batch_iterator(64, input_boxes):
            with torch.no_grad():
                curr_bs = batch_boxes.shape[0]
                curr_img_embed = image_embedding.repeat(curr_bs, 1, 1, 1)
                curr_prompt_embed = prompt_embedding_base.repeat(curr_bs, 1, 1, 1)

                sparse_embeddings, dense_embeddings = mobilesamv2.prompt_encoder(
                    points=None,
                    boxes=batch_boxes,
                    masks=None,
                )

                low_res_masks, _ = mobilesamv2.mask_decoder(
                    image_embeddings=curr_img_embed,
                    image_pe=curr_prompt_embed,
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                    simple_type=True,
                )
                low_res_masks = predictor.model.postprocess_masks(low_res_masks, predictor.input_size, predictor.original_size)
                sam_mask_pre = (low_res_masks > mobilesamv2.mask_threshold) * 1.0
                sam_mask.append(sam_mask_pre.squeeze(1))

        sam_mask = torch.cat(sam_mask)

        # Visualize SAM mask
        annotation = sam_mask
        areas = torch.sum(annotation, dim=(1, 2))
        sorted_indices = torch.argsort(areas, descending=True)
        show_img = annotation[sorted_indices]
        ann_img = show_anns(show_img)
        Image.fromarray((ann_img * 255).astype(np.uint8)).save(save_mask_path)

        # 3. Feature Extraction (MaskCLIP)
        raw_input_image = raw_transform(Image.fromarray(image))
        with torch.no_grad():
            whole_image_feature = clip_model(raw_input_image[None].cuda())

        dense_feat_map = F.interpolate(whole_image_feature.float(),
                                       size=(raw_img_H, raw_img_W),
                                       mode='bilinear',
                                       align_corners=False)
        dense_feat_map = dense_feat_map.squeeze(0)

        # 4. 生成 _s.npy 和 _f.npy
        seg_map = np.full((raw_img_H, raw_img_W), -1, dtype=np.int16)
        feature_list = []
        num_masks = sam_mask.shape[0]

        for idx in range(num_masks):
            mask_tensor = sam_mask[idx].bool()

            if not mask_tensor.any():
                continue

            masked_feats = dense_feat_map[:, mask_tensor]
            mean_feat = masked_feats.mean(dim=1)
            mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
            feature_list.append(mean_feat.cpu().numpy())

            current_id = len(feature_list) - 1
            mask_numpy = mask_tensor.cpu().numpy()
            seg_map[mask_numpy] = current_id

        # 5. 保存文件
        np.save(save_path_s, seg_map[None, ...])

        if len(feature_list) > 0:
            features_np = np.stack(feature_list)
        else:
            features_np = np.zeros((0, 512), dtype=np.float32)

        np.save(save_path_f, features_np)

    t_extract_end = time.time()
    extract_time = t_extract_end - t_extract_start
    print(f"Features extracting used {extract_time:.2f} s for {os.path.basename(base_dir)}")
    print("Done! Features saved to:", output_dir)

    return {"extract_time": extract_time}


# ----------------------
# 主程序
# ----------------------
def main(args):
    t_total_start = time.time()

    # ========== 只加载一次模型 ==========
    t_load_start = time.time()
    clip_model, mobilesamv2, ObjAwareModel, predictor, device = load_all_models(args.mobilesamv2_encoder_name)
    t_load_end = time.time()
    print(f"✅ All models loaded in {t_load_end - t_load_start:.2f}s")

    # ========== 逐场景处理 ==========
    all_results = {}
    for dpath in args.dataset_path:
        dname = os.path.basename(dpath.rstrip("/"))
        print(f"\n{'=' * 60}")
        print(f"👉 Processing: {dname}")
        print(f"{'=' * 60}")

        result = process_single_dataset(
            dpath, clip_model, mobilesamv2, ObjAwareModel, predictor, device, args
        )
        all_results[dname] = result

        # 写入时间文件，方便 bash 读取
        time_file = os.path.join(dpath, "clip", "extract_time.json")
        os.makedirs(os.path.dirname(time_file), exist_ok=True)
        with open(time_file, "w") as f:
            json.dump(result, f, indent=2)

        torch.cuda.empty_cache()

    t_total_end = time.time()
    print(f"\n{'=' * 60}")
    print(f"📊 CLIP Feature Extraction Summary")
    print(f"{'=' * 60}")
    for name, res in all_results.items():
        print(f"  {name:20s}  extract={res['extract_time']:.2f}s")
    print(f"  {'Grand Total':20s}  {t_total_end - t_total_start:.2f}s")


if __name__ == "__main__":
    parser = ArgumentParser("Compute reference features for feature splatting")
    parser.add_argument("--dataset_path", "-s", required=True, type=str, nargs="+",
                        help="One or more dataset paths")
    parser.add_argument("--sam_size", type=int, default=1024)
    parser.add_argument("--mobilesamv2_encoder_name", type=str, default="mobilesamv2_efficientvit_l2")
    args = parser.parse_args()

    with torch.no_grad():
        main(args)