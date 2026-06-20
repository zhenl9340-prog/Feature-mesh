import os
import torch
import json
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True

from argparse import ArgumentParser
from PIL import Image
import numpy as np
from tqdm import tqdm, trange
import cv2
from typing import Any, Dict, Generator, List, Tuple, Type
import time
import warnings
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import torch.nn.functional as F
from dataclasses import dataclass, field

try:
    import open_clip
except ImportError:
    assert False, "open_clip is not installed, install it with `pip install open-clip-torch`"


# ----------------------
# 辅助函数（保持不变）
# ----------------------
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


def pad_img(img):
    """将图像 pad 成正方形（来自 LangSplat）"""
    h, w, _ = img.shape
    l = max(w, h)
    pad = np.zeros((l, l, 3), dtype=np.uint8)
    if h > w:
        pad[:, (h - w) // 2:(h - w) // 2 + w, :] = img
    else:
        pad[(w - h) // 2:(w - h) // 2 + h, :, :] = img
    return pad


# ----------------------
# OpenCLIP 模型定义（替换 MaskCLIP）
# ----------------------
@dataclass
class OpenCLIPNetworkConfig:
    clip_model_type: str = "ViT-B-16"
    clip_model_pretrained: str = "laion2b_s34b_b88k"
    clip_n_dims: int = 512
    negatives: Tuple[str] = ("object", "things", "stuff", "texture")
    positives: Tuple[str] = ("",)


class OpenCLIPNetwork(nn.Module):
    def __init__(self, config: OpenCLIPNetworkConfig):
        super().__init__()
        self.config = config
        self.process = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((224, 224)),
                torchvision.transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.clip_model_type,
            pretrained=self.config.clip_model_pretrained,
            precision="fp16",
        )
        model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.config.clip_model_type)
        self.model = model.to("cuda")
        self.clip_n_dims = self.config.clip_n_dims

        self.positives = self.config.positives
        self.negatives = self.config.negatives
        with torch.no_grad():
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.positives]).to("cuda")
            self.pos_embeds = model.encode_text(tok_phrases)
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.negatives]).to("cuda")
            self.neg_embeds = model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)
        self.neg_embeds /= self.neg_embeds.norm(dim=-1, keepdim=True)

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.positives]).to("cuda")
            self.pos_embeds = self.model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)

    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)
        output = torch.mm(embed, p.T)
        positive_vals = output[..., positive_id: positive_id + 1]
        negative_vals = output[..., len(self.positives):]
        repeated_pos = positive_vals.repeat(1, len(self.negatives))
        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(10 * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        return torch.gather(softmax, 1,
                            best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[:, 0, :]

    def encode_image(self, input):
        """input: (B, 3, H, W) float tensor in [0,1]"""
        processed_input = self.process(input).half()
        return self.model.encode_image(processed_input)


# ----------------------
# 主程序
# ----------------------
def main(args):
    yolo_iou = 0.9
    yolo_conf = 0.4

    t_load_start = time.time()

    # ===== 加载 OpenCLIP（只加载一次）=====
    print("Loading OpenCLIP...")
    clip_config = OpenCLIPNetworkConfig(
        clip_model_type=args.clip_model_type,
        clip_model_pretrained=args.clip_model_pretrained,
        clip_n_dims=args.clip_n_dims,
    )
    clip_model = OpenCLIPNetwork(clip_config).cuda().eval()
    clip_n_dims = clip_config.clip_n_dims

    # ===== 加载 MobileSAMV2（只加载一次）=====
    print("Loading MobileSAMV2...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="Overwriting.*in registry")
        mobilesamv2, ObjAwareModel, predictor = torch.hub.load(
            "RogerQi/MobileSAMV2", args.mobilesamv2_encoder_name
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mobilesamv2.to(device=device)
    mobilesamv2.eval()

    t_load_end = time.time()
    print(f"Model loading used {t_load_end - t_load_start:.2f} s")

    # 遍历所有传入的场景路径
    for base_dir in args.dataset_paths:
        print(f"\n=========================================")
        print(f"Processing scene: {base_dir}")
        print(f"=========================================")
        
        scene_start_time = time.time()
        
        image_dir = os.path.join(base_dir, 'vggt_results/rgb')
        if not os.path.exists(image_dir):
            print(f"Skipping {base_dir}: Images directory not found at {image_dir}")
            continue

        train_list_path = os.path.join(base_dir, 'train_list.txt')
        if not os.path.exists(train_list_path):
            print(f"Skipping {base_dir}: train_list.txt not found at {train_list_path}")
            continue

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

        print(f"Found {len(image_paths)} valid images in {base_dir}.")

        output_dir = os.path.join(base_dir, 'clip/language_features')
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving to {output_dir}")

        # ======================
        # 循环处理当前场景的图片
        # ======================
        t_extract_start = time.time()
        for i in trange(len(image_paths), desc=f"Extracting {os.path.basename(base_dir)}"):
            image_file_path = image_paths[i]
            file_name = os.path.splitext(os.path.basename(image_file_path))[0]

            save_path_s = os.path.join(output_dir, f"{file_name}_s.npy")
            save_path_f = os.path.join(output_dir, f"{file_name}_f.npy")
            save_mask_path = os.path.join(output_dir, f"{file_name}_mask.png")

            # 读取并调整图片大小
            image = cv2.imread(image_file_path)
            if max(image.shape[:2]) > args.sam_size:
                if image.shape[0] > image.shape[1]:
                    image = cv2.resize(image,
                                       (int(args.sam_size * image.shape[1] / image.shape[0]), args.sam_size))
                else:
                    image = cv2.resize(image,
                                       (args.sam_size, int(args.sam_size * image.shape[0] / image.shape[1])))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            raw_img_H, raw_img_W = image.shape[:2]

            # =============================================
            # 1. Object Detection (YOLO)
            # =============================================
            obj_results = ObjAwareModel(image, device=device, imgsz=args.sam_size,
                                         conf=yolo_conf, iou=yolo_iou, verbose=False)

            # =============================================
            # 2. Segmentation (MobileSAM)
            # =============================================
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
                    low_res_masks = predictor.model.postprocess_masks(
                        low_res_masks, predictor.input_size, predictor.original_size
                    )
                    sam_mask_pre = (low_res_masks > mobilesamv2.mask_threshold) * 1.0
                    sam_mask.append(sam_mask_pre.squeeze(1))

            if len(sam_mask) > 0:
                sam_mask = torch.cat(sam_mask)  # (N, H, W)
            else:
                sam_mask = torch.empty((0, raw_img_H, raw_img_W), device=device)

            # Visualize SAM mask
            if sam_mask.shape[0] > 0:
                annotation = sam_mask
                areas = torch.sum(annotation, dim=(1, 2))
                sorted_indices = torch.argsort(areas, descending=True)
                show_img = annotation[sorted_indices]
                ann_img = show_anns(show_img)
                if ann_img is not None:
                    Image.fromarray((ann_img * 255).astype(np.uint8)).save(save_mask_path)

            # =============================================
            # 3. Feature Extraction
            # =============================================
            num_masks = sam_mask.shape[0]
            seg_map = np.full((raw_img_H, raw_img_W), -1, dtype=np.int16)
            feature_list = []

            # 3a. 为所有 mask 准备 crop
            crop_list = []
            valid_mask_indices = []

            for idx in range(num_masks):
                mask_numpy = sam_mask[idx].bool().cpu().numpy()  # (H, W)
                if not mask_numpy.any():
                    continue

                masked_image = image.copy()
                masked_image[~mask_numpy] = 0

                ys, xs = np.where(mask_numpy)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

                seg_img = masked_image[y1:y2, x1:x2]
                pad_seg_img = cv2.resize(pad_img(seg_img), (224, 224))

                crop_list.append(pad_seg_img)
                valid_mask_indices.append(idx)

            # 3b. 批量送入 OpenCLIP 编码
            if len(crop_list) > 0:
                crops_np = np.stack(crop_list, axis=0)  # (N_valid, 224, 224, 3)
                crops_tensor = (
                    torch.from_numpy(crops_np.astype("float32")).permute(0, 3, 1, 2) / 255.0
                ).to("cuda")

                all_embeds = []
                encode_batch_size = 64
                for b_start in range(0, crops_tensor.shape[0], encode_batch_size):
                    b_end = min(b_start + encode_batch_size, crops_tensor.shape[0])
                    batch = crops_tensor[b_start:b_end]
                    with torch.no_grad():
                        clip_embed = clip_model.encode_image(batch)  # (bs, 512)
                    clip_embed /= clip_embed.norm(dim=-1, keepdim=True)
                    all_embeds.append(clip_embed.detach().cpu().float())

                all_embeds = torch.cat(all_embeds, dim=0)  # (N_valid, 512)

                # 3c. 填充 seg_map 和 feature_list
                for j, idx in enumerate(valid_mask_indices):
                    mask_numpy = sam_mask[idx].bool().cpu().numpy()
                    current_id = len(feature_list)
                    feature_list.append(all_embeds[j].numpy())
                    seg_map[mask_numpy] = current_id

            # =============================================
            # 4. 保存文件
            # =============================================
            np.save(save_path_s, seg_map[None, ...])

            if len(feature_list) > 0:
                features_np = np.stack(feature_list)
            else:
                features_np = np.zeros((0, clip_n_dims), dtype=np.float32)
            np.save(save_path_f, features_np)

        t_extract_end = time.time()
        extract_duration = t_extract_end - t_extract_start
        scene_duration = t_extract_end - scene_start_time
        
        print(f"Features extracting for {base_dir} used {extract_duration:.2f} s")
        
        # 保存时间记录到 JSON 文件
        time_info = {
            "scene": base_dir,
            "num_images": len(image_paths),
            "extract_time_seconds": extract_duration,
            "total_scene_time_seconds": scene_duration,
            "average_time_per_image": extract_duration / len(image_paths) if len(image_paths) > 0 else 0
        }
        
        time_file_path = os.path.join(base_dir, "clip", "extract_time.json")
        with open(time_file_path, 'w') as f:
            json.dump(time_info, f, indent=4)
            
        print(f"Time record saved to: {time_file_path}")

    print("\nAll scenes processed successfully!")


if __name__ == "__main__":
    parser = ArgumentParser("Compute reference features for feature splatting")
    # 修改为 nargs='+'，支持传入多个路径
    parser.add_argument("--dataset_paths", "-s", nargs='+', required=True, type=str,
                        help="List of dataset paths to process")
    parser.add_argument("--sam_size", type=int, default=1024,
                        help="Longest edge for MobileSAMV2 segmentation")
    parser.add_argument("--mobilesamv2_encoder_name", type=str,
                        default="mobilesamv2_efficientvit_l2",
                        help="MobileSAMV2 encoder name")
    # OpenCLIP 相关参数
    parser.add_argument("--clip_model_type", type=str, default="ViT-B-16",
                        help="OpenCLIP model architecture")
    parser.add_argument("--clip_model_pretrained", type=str, default="laion2b_s34b_b88k",
                        help="OpenCLIP pretrained weights")
    parser.add_argument("--clip_n_dims", type=int, default=512,
                        help="CLIP embedding dimension")

    args = parser.parse_args()

    with torch.no_grad():
        main(args)