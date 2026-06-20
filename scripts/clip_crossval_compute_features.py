#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import maskclip_onnx
import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True


VARIANTS = {
    "openclip_crop": {"model": "openclip", "feature_method": "crop"},
    "openclip_dense": {"model": "openclip", "feature_method": "dense_pool"},
    "maskclip_crop": {"model": "maskclip", "feature_method": "crop"},
    "maskclip_dense": {"model": "maskclip", "feature_method": "dense_pool"},
}


def batch_iterator(batch_size: int, *args):
    assert args and all(len(a) == len(args[0]) for a in args)
    n_batches = len(args[0]) // batch_size + int(len(args[0]) % batch_size != 0)
    for b in range(n_batches):
        yield [arg[b * batch_size : (b + 1) * batch_size] for arg in args]


def pad_img(img: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    l = max(w, h)
    pad = np.zeros((l, l, 3), dtype=np.uint8)
    if h > w:
        pad[:, (h - w) // 2 : (h - w) // 2 + w, :] = img
    else:
        pad[(w - h) // 2 : (w - h) // 2 + h, :, :] = img
    return pad


def show_anns(anns: torch.Tensor):
    if len(anns) == 0:
        return None
    img = np.ones((anns.shape[1], anns.shape[2], 4), dtype=np.float32)
    img[:, :, 3] = 0
    for ann in range(anns.shape[0]):
        m = anns[ann].bool().cpu().numpy()
        color_mask = np.concatenate([np.random.random(3), [1]])
        img[m] = color_mask
    return img


def safe_symlink(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def prepare_variant_scene(source_scene: Path, variant_scene: Path) -> None:
    variant_scene.mkdir(parents=True, exist_ok=True)
    (variant_scene / "clip").mkdir(parents=True, exist_ok=True)
    for name in ("vggt_results", "images", "train_list.txt", "test_list.txt"):
        safe_symlink(source_scene / name, variant_scene / name)
    safe_symlink(source_scene / "clip" / "gt_clip", variant_scene / "clip" / "gt_clip")


def list_train_images(scene_path: Path) -> List[Path]:
    image_dir = scene_path / "vggt_results" / "rgb"
    train_list_path = scene_path / "train_list.txt"
    if not image_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {image_dir}")
    if not train_list_path.exists():
        raise FileNotFoundError(f"train_list.txt not found: {train_list_path}")

    with train_list_path.open("r") as f:
        train_files = [line.strip() for line in f if line.strip()]

    by_stem: Dict[str, Path] = {}
    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            by_stem[image_path.stem] = image_path

    image_paths = []
    for filename in train_files:
        stem = Path(filename).stem
        if stem in by_stem:
            image_paths.append(by_stem[stem])
        else:
            print(f"Warning: train image not found in vggt_results/rgb: {filename}")
    return image_paths


def read_resized_rgb(image_file_path: Path, sam_size: int) -> np.ndarray:
    image = cv2.imread(str(image_file_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_file_path}")
    if max(image.shape[:2]) > sam_size:
        if image.shape[0] > image.shape[1]:
            image = cv2.resize(image, (int(sam_size * image.shape[1] / image.shape[0]), sam_size))
        else:
            image = cv2.resize(image, (sam_size, int(sam_size * image.shape[0] / image.shape[1])))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class OpenCLIPAdapter(nn.Module):
    def __init__(self, model_type: str, pretrained: str, device: str):
        super().__init__()
        self.device = device
        self.process = T.Compose(
            [
                T.Resize((224, 224)),
                T.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        model, _, _ = open_clip.create_model_and_transforms(
            model_type,
            pretrained=pretrained,
            precision="fp16",
        )
        self.model = model.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode_crops(self, crops: torch.Tensor, batch_size: int) -> torch.Tensor:
        embeds = []
        for start in range(0, crops.shape[0], batch_size):
            batch = self.process(crops[start : start + batch_size]).half()
            feat = self.model.encode_image(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeds.append(feat.detach().cpu().float())
        return torch.cat(embeds, dim=0) if embeds else torch.empty((0, 512), dtype=torch.float32)

    @torch.no_grad()
    def dense_map(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image.astype("float32")).permute(2, 0, 1)[None] / 255.0
        tensor = self.process(tensor.to(self.device)).half()
        out = self.model.visual.forward_intermediates(
            tensor,
            indices=1,
            normalize_intermediates=True,
            intermediates_only=True,
            output_fmt="NCHW",
        )
        dense = out["image_intermediates"][-1]
        dense = torch.einsum("bchw,cd->bdhw", dense, self.model.visual.proj)
        return dense.float()


class MaskCLIPAdapter(nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self.device = device
        self.model, _ = maskclip_onnx.clip.load(
            "ViT-B/16",
            download_root=os.getenv("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch")),
        )
        self.model = self.model.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.patch_size = self.model.visual.patch_size
        self.norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.norm(tensor)

    @torch.no_grad()
    def encode_crops(self, crops: torch.Tensor, batch_size: int) -> torch.Tensor:
        embeds = []
        for start in range(0, crops.shape[0], batch_size):
            batch = self._normalize(crops[start : start + batch_size])
            feat = self.model.encode_image(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeds.append(feat.detach().cpu().float())
        return torch.cat(embeds, dim=0) if embeds else torch.empty((0, 512), dtype=torch.float32)

    @torch.no_grad()
    def dense_map(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image.astype("float32")).permute(2, 0, 1)[None] / 255.0
        tensor = self._normalize(tensor).to(self.device)
        b, _, input_size_h, input_size_w = tensor.shape
        patch_h = input_size_h // self.patch_size
        patch_w = input_size_w // self.patch_size
        features = self.model.get_patch_encodings(tensor).to(torch.float32)
        return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)


@dataclass
class SamModels:
    mobilesamv2: nn.Module
    obj_model: object
    predictor: object
    device: str


def load_sam_models(encoder_name: str, device: str) -> SamModels:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="Overwriting.*in registry")
        mobilesamv2, obj_model, predictor = torch.hub.load("RogerQi/MobileSAMV2", encoder_name)
    mobilesamv2.to(device=device).eval()
    return SamModels(mobilesamv2=mobilesamv2, obj_model=obj_model, predictor=predictor, device=device)


@torch.no_grad()
def compute_sam_masks(image: np.ndarray, sam: SamModels, sam_size: int) -> torch.Tensor:
    yolo_iou = 0.9
    yolo_conf = 0.4
    device = sam.device
    raw_img_h, raw_img_w = image.shape[:2]

    obj_results = sam.obj_model(image, device=device, imgsz=sam_size, conf=yolo_conf, iou=yolo_iou, verbose=False)
    input_boxes1 = obj_results[0].boxes.xyxy
    if input_boxes1.numel() == 0:
        return torch.empty((0, raw_img_h, raw_img_w), device=device)

    sam.predictor.set_image(image)
    input_boxes = input_boxes1.cpu().numpy()
    input_boxes = sam.predictor.transform.apply_boxes(input_boxes, sam.predictor.original_size)
    input_boxes = torch.from_numpy(input_boxes).to(device)

    sam_masks = []
    image_embedding = sam.predictor.features
    prompt_embedding_base = sam.mobilesamv2.prompt_encoder.get_dense_pe()

    for (batch_boxes,) in batch_iterator(64, input_boxes):
        curr_bs = batch_boxes.shape[0]
        curr_img_embed = image_embedding.repeat(curr_bs, 1, 1, 1)
        curr_prompt_embed = prompt_embedding_base.repeat(curr_bs, 1, 1, 1)
        sparse_embeddings, dense_embeddings = sam.mobilesamv2.prompt_encoder(
            points=None,
            boxes=batch_boxes,
            masks=None,
        )
        low_res_masks, _ = sam.mobilesamv2.mask_decoder(
            image_embeddings=curr_img_embed,
            image_pe=curr_prompt_embed,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
            simple_type=True,
        )
        low_res_masks = sam.predictor.model.postprocess_masks(
            low_res_masks, sam.predictor.input_size, sam.predictor.original_size
        )
        sam_masks.append((low_res_masks > sam.mobilesamv2.mask_threshold).squeeze(1))

    return torch.cat(sam_masks, dim=0) if sam_masks else torch.empty((0, raw_img_h, raw_img_w), device=device)


def build_crops(image: np.ndarray, sam_mask: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
    crops = []
    valid_indices = []
    for idx in range(sam_mask.shape[0]):
        mask_numpy = sam_mask[idx].bool().cpu().numpy()
        if not mask_numpy.any():
            continue
        masked_image = image.copy()
        masked_image[~mask_numpy] = 0
        ys, xs = np.where(mask_numpy)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        seg_img = masked_image[y1:y2, x1:x2]
        crops.append(cv2.resize(pad_img(seg_img), (224, 224)))
        valid_indices.append(idx)

    if not crops:
        return torch.empty((0, 3, 224, 224), dtype=torch.float32), []
    crops_np = np.stack(crops, axis=0)
    crops_tensor = torch.from_numpy(crops_np.astype("float32")).permute(0, 3, 1, 2) / 255.0
    return crops_tensor.cuda(), valid_indices


def pool_dense_features(dense: torch.Tensor, sam_mask: torch.Tensor) -> List[np.ndarray]:
    raw_img_h, raw_img_w = sam_mask.shape[-2:]
    dense = F.interpolate(dense.float(), size=(raw_img_h, raw_img_w), mode="bilinear", align_corners=False).squeeze(0)
    features = []
    for idx in range(sam_mask.shape[0]):
        mask_tensor = sam_mask[idx].bool()
        if not mask_tensor.any():
            continue
        mean_feat = dense[:, mask_tensor].mean(dim=1)
        mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        features.append(mean_feat.detach().cpu().numpy())
    return features


def make_seg_map(sam_mask: torch.Tensor, valid_indices: Sequence[int]) -> np.ndarray:
    raw_img_h, raw_img_w = sam_mask.shape[-2:]
    seg_map = np.full((raw_img_h, raw_img_w), -1, dtype=np.int16)
    for current_id, idx in enumerate(valid_indices):
        seg_map[sam_mask[idx].bool().cpu().numpy()] = current_id
    return seg_map


def save_feature_pack(output_dir: Path, stem: str, seg_map: np.ndarray, features: Sequence[np.ndarray], mask_vis) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{stem}_s.npy", seg_map[None, ...])
    if features:
        features_np = np.stack(features).astype(np.float32)
    else:
        features_np = np.zeros((0, 512), dtype=np.float32)
    np.save(output_dir / f"{stem}_f.npy", features_np)
    if mask_vis is not None:
        Image.fromarray((mask_vis * 255).astype(np.uint8)).save(output_dir / f"{stem}_mask.png")


def write_metadata(output_scene: Path, variant: str, elapsed: float, num_images: int, args: argparse.Namespace) -> None:
    meta = {
        "variant": variant,
        **VARIANTS[variant],
        "num_images": num_images,
        "extract_time": elapsed,
        "extract_time_seconds": elapsed,
        "sam_size": args.sam_size,
        "mobilesamv2_encoder_name": args.mobilesamv2_encoder_name,
        "openclip_model_type": args.openclip_model_type,
        "openclip_model_pretrained": args.openclip_model_pretrained,
    }
    clip_dir = output_scene / "clip"
    clip_dir.mkdir(parents=True, exist_ok=True)
    with (clip_dir / "extract_time.json").open("w") as f:
        json.dump(meta, f, indent=2)


def process_scene(
    source_scene: Path,
    output_base: Path,
    variants: Sequence[str],
    sam: SamModels,
    openclip_adapter: OpenCLIPAdapter | None,
    maskclip_adapter: MaskCLIPAdapter | None,
    args: argparse.Namespace,
) -> None:
    scene_name = source_scene.name
    output_scenes = {variant: output_base / variant / scene_name for variant in variants}
    for output_scene in output_scenes.values():
        prepare_variant_scene(source_scene, output_scene)

    image_paths = list_train_images(source_scene)
    print(f"\nScene {scene_name}: {len(image_paths)} train images")
    start_time_by_variant = {variant: time.time() for variant in variants}

    for image_path in tqdm(image_paths, desc=f"features:{scene_name}"):
        stem = image_path.stem
        image = read_resized_rgb(image_path, args.sam_size)
        sam_mask = compute_sam_masks(image, sam, args.sam_size)

        if sam_mask.shape[0] > 0:
            areas = torch.sum(sam_mask, dim=(1, 2))
            sorted_indices = torch.argsort(areas, descending=True)
            mask_vis = show_anns(sam_mask[sorted_indices])
        else:
            mask_vis = None

        crops_tensor, crop_valid_indices = build_crops(image, sam_mask)
        dense_valid_indices = list(range(sam_mask.shape[0]))

        crop_features: Dict[str, List[np.ndarray]] = {}
        dense_features: Dict[str, List[np.ndarray]] = {}

        if "openclip_crop" in variants and openclip_adapter is not None:
            feats = openclip_adapter.encode_crops(crops_tensor, args.encode_batch_size).numpy()
            crop_features["openclip_crop"] = [feats[i] for i in range(feats.shape[0])]
        if "maskclip_crop" in variants and maskclip_adapter is not None:
            feats = maskclip_adapter.encode_crops(crops_tensor, args.encode_batch_size).numpy()
            crop_features["maskclip_crop"] = [feats[i] for i in range(feats.shape[0])]

        if "openclip_dense" in variants and openclip_adapter is not None:
            dense_features["openclip_dense"] = pool_dense_features(openclip_adapter.dense_map(image), sam_mask)
        if "maskclip_dense" in variants and maskclip_adapter is not None:
            dense_features["maskclip_dense"] = pool_dense_features(maskclip_adapter.dense_map(image), sam_mask)

        for variant in variants:
            output_dir = output_scenes[variant] / "clip" / "language_features"
            if VARIANTS[variant]["feature_method"] == "crop":
                seg_map = make_seg_map(sam_mask, crop_valid_indices)
                features = crop_features[variant]
            else:
                seg_map = make_seg_map(sam_mask, dense_valid_indices)
                features = dense_features[variant]
            save_feature_pack(output_dir, stem, seg_map, features, mask_vis)

        torch.cuda.empty_cache()

    now = time.time()
    for variant, output_scene in output_scenes.items():
        write_metadata(output_scene, variant, now - start_time_by_variant[variant], len(image_paths), args)


def validate_variants(variants: Iterable[str]) -> List[str]:
    invalid = [variant for variant in variants if variant not in VARIANTS]
    if invalid:
        raise ValueError(f"Unknown variants: {invalid}. Valid: {sorted(VARIANTS)}")
    return list(variants)


def main() -> None:
    parser = argparse.ArgumentParser("Compute 2x2 CLIP feature cross-validation inputs")
    parser.add_argument("--source_base", type=Path, required=True)
    parser.add_argument("--output_base", type=Path, required=True)
    parser.add_argument("--dataset_names", nargs="+", default=["figurines", "ramen", "teatime", "waldo_kitchen"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    parser.add_argument("--sam_size", type=int, default=1024)
    parser.add_argument("--mobilesamv2_encoder_name", type=str, default="mobilesamv2_efficientvit_l2")
    parser.add_argument("--openclip_model_type", type=str, default="ViT-B-16")
    parser.add_argument("--openclip_model_pretrained", type=str, default="laion2b_s34b_b88k")
    parser.add_argument("--encode_batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda"])
    args = parser.parse_args()

    variants = validate_variants(args.variants)
    device = args.device
    try:
        torch.empty(1, device=device)
    except Exception as exc:
        raise RuntimeError("This experiment requires a working CUDA device for SAM/CLIP feature extraction.") from exc

    need_openclip = any(VARIANTS[v]["model"] == "openclip" for v in variants)
    need_maskclip = any(VARIANTS[v]["model"] == "maskclip" for v in variants)

    print(f"Output base: {args.output_base}")
    print(f"Variants: {', '.join(variants)}")
    print("Loading SAM/YOLO...")
    sam = load_sam_models(args.mobilesamv2_encoder_name, device)

    openclip_adapter = None
    if need_openclip:
        print("Loading OpenCLIP...")
        openclip_adapter = OpenCLIPAdapter(args.openclip_model_type, args.openclip_model_pretrained, device).eval()

    maskclip_adapter = None
    if need_maskclip:
        print("Loading MaskCLIP...")
        maskclip_adapter = MaskCLIPAdapter(device).eval()

    for dataset_name in args.dataset_names:
        source_scene = args.source_base / dataset_name
        if not source_scene.exists():
            raise FileNotFoundError(f"Source scene not found: {source_scene}")
        process_scene(source_scene, args.output_base, variants, sam, openclip_adapter, maskclip_adapter, args)


if __name__ == "__main__":
    with torch.no_grad():
        main()
