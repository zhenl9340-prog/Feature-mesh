import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from importlib.util import find_spec
from PIL import Image
from tqdm import trange


def _require_transformers():
    try:
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "This script requires transformers with LLaVA-OneVision support. "
            "Install it with: pip install -U transformers accelerate"
        ) from exc
    return AutoProcessor, LlavaOnevisionForConditionalGeneration


def get_torch_dtype(dtype_name):
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def list_train_images(base_dir):
    image_dir = os.path.join(base_dir, "vggt_results/rgb")
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"Images directory not found at: {image_dir}")

    train_list_path = os.path.join(base_dir, "train_list.txt")
    if not os.path.exists(train_list_path):
        raise FileNotFoundError(f"train_list.txt not found at: {train_list_path}")

    with open(train_list_path, "r") as f:
        train_files = [line.strip() for line in f.readlines() if line.strip()]

    image_paths = []
    for filename in train_files:
        name_prefix = os.path.splitext(filename)[0]
        matched_files = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if os.path.splitext(f)[0] == name_prefix
            and f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if matched_files:
            image_paths.append(sorted(matched_files)[0])
        else:
            print(f"Warning: train image not found: {filename}")

    return image_paths


def tokens_to_feature_grid(tokens):
    """
    Convert ViT tokens [1, N, C] into [1, C, Gh, Gw].
    Supports both CLS-free token sequences and sequences with one leading CLS token.
    """
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise ValueError(f"Expected tokens with shape [1, N, C], got {tuple(tokens.shape)}")

    n_tokens = tokens.shape[1]
    side = int(n_tokens**0.5)
    if side * side == n_tokens:
        patch_tokens = tokens
    else:
        side = int((n_tokens - 1) ** 0.5)
        if side * side != n_tokens - 1:
            raise ValueError(
                "Cannot reshape vision tokens into a square grid. "
                f"Token count is {n_tokens}; tried N and N-1 for CLS removal."
            )
        patch_tokens = tokens[:, 1:, :]

    return patch_tokens.reshape(1, side, side, patch_tokens.shape[-1]).permute(0, 3, 1, 2)


class LlavaOneVisionDenseFeaturizer:
    def __init__(
        self,
        model_id,
        device,
        dtype_name="float16",
        feature_layer=-2,
        feature_source="vision",
        patch_index=0,
        normalize=True,
        upsample=True,
    ):
        AutoProcessor, LlavaOnevisionForConditionalGeneration = _require_transformers()

        self.device = device
        self.dtype = get_torch_dtype(dtype_name)
        self.feature_layer = feature_layer
        self.feature_source = feature_source
        self.patch_index = patch_index
        self.normalize = normalize
        self.upsample = upsample

        print(f"Loading LLaVA-OneVision: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id)
        load_kwargs = {"torch_dtype": self.dtype}
        if find_spec("accelerate") is not None:
            load_kwargs["low_cpu_mem_usage"] = True
        else:
            print("accelerate is not installed; loading without low_cpu_mem_usage=True")

        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id,
            **load_kwargs,
        ).to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        if not hasattr(self.model, "vision_tower"):
            raise AttributeError("Loaded model does not expose model.vision_tower")
        if self.feature_source == "projected" and not hasattr(self.model, "multi_modal_projector"):
            raise AttributeError("Loaded model does not expose model.multi_modal_projector")

    def _prepare_pixel_values(self, image):
        image_inputs = self.processor.image_processor(images=image, return_tensors="pt")
        pixel_values = image_inputs["pixel_values"]

        # LLaVA-OneVision processors may return anyres patches as [B, P, C, H, W].
        # For a dense image-aligned feature map, we use one full-image patch by default.
        if pixel_values.ndim == 5:
            if self.patch_index >= pixel_values.shape[1]:
                raise ValueError(
                    f"--patch_index={self.patch_index} is out of range for "
                    f"{pixel_values.shape[1]} image patches"
                )
            pixel_values = pixel_values[:, self.patch_index]
        elif pixel_values.ndim != 4:
            raise ValueError(f"Unsupported pixel_values shape: {tuple(pixel_values.shape)}")

        return pixel_values.to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def __call__(self, image):
        raw_w, raw_h = image.size
        pixel_values = self._prepare_pixel_values(image)

        vision_outputs = self.model.vision_tower(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        tokens = vision_outputs.hidden_states[self.feature_layer]

        if self.feature_source == "projected":
            tokens = self.model.multi_modal_projector(tokens)

        dense = tokens_to_feature_grid(tokens.float())
        if self.upsample:
            dense = F.interpolate(dense, size=(raw_h, raw_w), mode="bilinear", align_corners=False)
        dense = dense.squeeze(0)

        if self.normalize:
            dense = F.normalize(dense, p=2, dim=0, eps=1e-6)

        return dense.cpu().numpy()


def process_single_dataset(base_dir, featurizer, args):
    image_paths = list_train_images(base_dir)
    print(f"Found {len(image_paths)} train images in {base_dir}")

    output_dir = os.path.join(base_dir, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving LLaVA dense features to: {output_dir}")

    t_start = time.time()
    for i in trange(len(image_paths), desc=os.path.basename(base_dir.rstrip("/"))):
        image_path = image_paths[i]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        save_path = os.path.join(output_dir, f"{stem}_dense.npy")

        if args.skip_existing and os.path.exists(save_path):
            continue

        image = Image.open(image_path).convert("RGB")
        dense_feature = featurizer(image)

        if args.save_dtype == "float16":
            dense_feature = dense_feature.astype(np.float16)
        elif args.save_dtype == "float32":
            dense_feature = dense_feature.astype(np.float32)
        else:
            raise ValueError(f"Unsupported save dtype: {args.save_dtype}")

        np.save(save_path, dense_feature)

    elapsed = time.time() - t_start
    result = {
        "extract_time": elapsed,
        "model_id": args.model_id,
        "feature_layer": args.feature_layer,
        "feature_source": args.feature_source,
        "patch_index": args.patch_index,
        "upsample": not args.no_upsample,
        "output_shape": "C,H,W",
        "output_dir": output_dir,
    }

    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Done. LLaVA dense feature extraction used {elapsed:.2f}s")
    return result


def main(args):
    if args.dtype == "float16" and not torch.cuda.is_available():
        warnings.warn("float16 on CPU is usually unsupported/slow; use --dtype float32 on CPU.")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    featurizer = LlavaOneVisionDenseFeaturizer(
        model_id=args.model_id,
        device=device,
        dtype_name=args.dtype,
        feature_layer=args.feature_layer,
        feature_source=args.feature_source,
        patch_index=args.patch_index,
        normalize=not args.no_normalize,
        upsample=not args.no_upsample,
    )

    all_results = {}
    for dpath in args.dataset_path:
        scene_name = os.path.basename(dpath.rstrip("/"))
        print(f"\n{'=' * 60}\nProcessing: {scene_name}\n{'=' * 60}")
        all_results[scene_name] = process_single_dataset(dpath, featurizer, args)
        if device == "cuda":
            torch.cuda.empty_cache()

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Compute per-pixel dense LLaVA-OneVision features for train images"
    )
    parser.add_argument("--dataset_path", "-s", required=True, type=str, nargs="+")
    parser.add_argument(
        "--model_id",
        type=str,
        default="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        help="Hugging Face LLaVA-OneVision checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="llava/dense_features",
        help="Output directory relative to each dataset root.",
    )
    parser.add_argument(
        "--feature_layer",
        type=int,
        default=-2,
        help="Vision tower hidden-state layer to export.",
    )
    parser.add_argument(
        "--feature_source",
        choices=["vision", "projected"],
        default="vision",
        help="Use raw vision-tower tokens or tokens after the multimodal projector.",
    )
    parser.add_argument(
        "--patch_index",
        type=int,
        default=0,
        help="Patch index to use when the processor returns anyres patches [B,P,C,H,W].",
    )
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument(
        "--no_upsample",
        action="store_true",
        help="Save the native ViT patch grid instead of resizing features to image resolution.",
    )

    with torch.no_grad():
        main(parser.parse_args())
