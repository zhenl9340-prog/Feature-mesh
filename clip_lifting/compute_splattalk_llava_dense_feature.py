import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import trange


def add_splattalk_repo_to_path(repo_path: str) -> Path:
    repo = Path(repo_path).expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"SplatTalk LLaVA repo not found: {repo}")
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "scripts"))
    return repo


def list_train_images(dataset_path: str) -> list[str]:
    image_dir = os.path.join(dataset_path, "vggt_results", "rgb")
    train_list_path = os.path.join(dataset_path, "train_list.txt")
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"RGB directory not found: {image_dir}")
    if not os.path.exists(train_list_path):
        raise FileNotFoundError(f"train_list.txt not found: {train_list_path}")

    with open(train_list_path, "r") as f:
        train_files = [line.strip() for line in f if line.strip()]

    image_paths = []
    for filename in train_files:
        stem = os.path.splitext(filename)[0]
        matches = [
            os.path.join(image_dir, name)
            for name in os.listdir(image_dir)
            if os.path.splitext(name)[0] == stem and name.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not matches:
            print(f"Warning: train image not found in vggt_results/rgb: {filename}")
            continue
        image_paths.append(sorted(matches)[0])
    return image_paths


def preprocess_image(image_path: str, image_processor, device: str) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    pixel_values = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    return pixel_values.unsqueeze(0).to(device=device, dtype=torch.float16)


def load_splattalk_model(model_path: str, device_map: str, attn_implementation: str | None):
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model

    model_name = get_model_name_from_path(model_path)
    print(f"Loading SplatTalk/LLaVA model: {model_name}")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path,
        None,
        model_name,
        device_map=device_map,
        attn_implementation=attn_implementation,
    )
    model.eval()
    model.tie_weights()
    return tokenizer, model, image_processor, context_len


def feature_to_grid(feature: torch.Tensor, batch_size: int, source: str) -> torch.Tensor:
    if feature.ndim != 3:
        raise ValueError(f"Expected encoded feature shape [B,N,C], got {tuple(feature.shape)}")
    n_tokens = feature.shape[1]
    side = int(n_tokens**0.5)
    if side * side != n_tokens:
        raise ValueError(f"Cannot reshape {n_tokens} tokens into a square patch grid")
    return feature.reshape(batch_size, side, side, feature.shape[-1]).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def extract_one(model, image_tensor: torch.Tensor, feature_source: str, normalize: bool) -> np.ndarray:
    if feature_source == "projected":
        feature = model.encode_images(image_tensor)
    elif feature_source == "vision":
        feature = model.encode_images_before_projector(image_tensor)
    else:
        raise ValueError(f"Unsupported feature_source: {feature_source}")

    dense = feature_to_grid(feature, image_tensor.shape[0], feature_source).float()
    if normalize:
        dense = F.normalize(dense, p=2, dim=1, eps=1e-6)
    return dense.squeeze(0).cpu().numpy()


def process_dataset(dataset_path: str, model, image_processor, args) -> dict:
    image_paths = list_train_images(dataset_path)
    output_dir = os.path.join(dataset_path, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(image_paths)} train images in {dataset_path}")
    print(f"Saving features to: {output_dir}")

    t_start = time.time()
    for idx in trange(len(image_paths), desc=os.path.basename(dataset_path.rstrip("/"))):
        image_path = image_paths[idx]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(output_dir, f"{stem}_dense.npy")
        if args.skip_existing and os.path.exists(out_path):
            continue

        image_tensor = preprocess_image(image_path, image_processor, args.input_device)
        dense = extract_one(model, image_tensor, args.feature_source, not args.no_normalize)
        if args.save_dtype == "float16":
            dense = dense.astype(np.float16)
        elif args.save_dtype == "float32":
            dense = dense.astype(np.float32)
        else:
            raise ValueError(f"Unsupported save dtype: {args.save_dtype}")
        np.save(out_path, dense)

    elapsed = time.time() - t_start
    metadata = {
        "extract_time": elapsed,
        "model_id": args.model_path,
        "backend": "splattalk",
        "feature_source": args.feature_source,
        "normalize": not args.no_normalize,
        "output_shape": "C,H,W",
        "output_dir": output_dir,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Done. Feature extraction used {elapsed:.2f}s")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Extract SplatTalk/LLaVA projected patch features for VGGT RGB frames.")
    parser.add_argument("--dataset_path", "-s", required=True, nargs="+")
    parser.add_argument("--splattalk_repo", default="/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference")
    parser.add_argument("--model_path", default="lmms-lab/llava-onevision-qwen2-7b-ov")
    parser.add_argument("--output_dir", default="llava_7b/projected_features_patch")
    parser.add_argument("--feature_source", choices=["projected", "vision"], default="projected")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--input_device", default="cuda")
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--no_normalize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    add_splattalk_repo_to_path(args.splattalk_repo)
    _, model, image_processor, context_len = load_splattalk_model(
        args.model_path,
        args.device_map,
        args.attn_implementation,
    )
    print(f"context_len={context_len}")
    for dataset_path in args.dataset_path:
        process_dataset(dataset_path, model, image_processor, args)


if __name__ == "__main__":
    main()
