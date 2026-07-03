#!/usr/bin/env bash
# ==========================================================================
# Reconstruct lerf_ovs scenes with LLaVA features (C-route pipeline)
#
# Usage:
#   SCENE_NAME=figurines bash llm_inference/run_lerf_ovs_llava_reconstruct.sh
#
# To run all four scenes:
#   for s in figurines ramen teatime waldo_kitchen; do
#     SCENE_NAME=$s bash llm_inference/run_lerf_ovs_llava_reconstruct.sh
#   done
# ==========================================================================
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
LERF_OVS_SRC="${LERF_OVS_SRC:-/home/rszhu/Lingzhen/gaussian-splatting/data/lerf_ovs}"
SCENE_NAME="${SCENE_NAME:-figurines}"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
MODEL_PATH="${MODEL_PATH:-/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd}"
MODEL_NAME="${MODEL_NAME:-llava-onevision-qwen2-7b-ov}"
NUM_FRAMES="${NUM_FRAMES:-100}"
PCA_DIM="${PCA_DIM:-48}"

DATASET_PATH="$ROOT/data/lerf_ovs_fastvggt/$SCENE_NAME"
SCENE_SRC="$LERF_OVS_SRC/$SCENE_NAME"

cd "$ROOT"

# ================================================================
# [1/5] Prepare data: symlink images and create train_list.txt
# ================================================================
echo "[1/5] Preparing lerf_ovs data: $SCENE_NAME (up to $NUM_FRAMES frames)"
python - "$SCENE_SRC" "$DATASET_PATH" "$NUM_FRAMES" <<'PY'
import os
import sys
from pathlib import Path

scene_src = Path(sys.argv[1])
dataset = Path(sys.argv[2])
num_frames = int(sys.argv[3])

image_src = scene_src / "images"
if not image_src.is_dir():
    raise FileNotFoundError(f"Source image directory not found: {image_src}")

image_dir = dataset / "images"
image_dir.mkdir(parents=True, exist_ok=True)

imgs = sorted(
    [p for p in image_src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
    key=lambda p: p.name,
)
print(f"Found {len(imgs)} images in {image_src}")

if len(imgs) > num_frames:
    indices = [int(i * (len(imgs) - 1) / (num_frames - 1)) for i in range(num_frames)]
    imgs = [imgs[i] for i in sorted(set(indices))]
    print(f"Sampled {len(imgs)} evenly-spaced frames")

for src in imgs:
    dst = image_dir / src.name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)

with open(dataset / "train_list.txt", "w") as f:
    for src in imgs:
        f.write(src.name + "\n")

print(f"Prepared {len(imgs)} images in {dataset}")
PY

# ================================================================
# [2/5] FastVGGT inference (100 frames)
# ================================================================
echo "[2/5] FastVGGT inference: $SCENE_NAME"
conda run --no-capture-output -n semantic-mesh python run_inference_fastvggt.py \
  --dataset_path "$DATASET_PATH" \
  --image_source all \
  --output_root ""

# ================================================================
# [3/5] LLaVA feature extraction (normalized directions + L2 norms)
# ================================================================
echo "[3/5] LLaVA feature extraction: $SCENE_NAME"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 conda run --no-capture-output -n llava \
  python llm_inference/compute_splattalk_llava_dense_feature.py \
  --dataset_path "$DATASET_PATH" \
  --model_path "$MODEL_PATH" \
  --model_name_override "$MODEL_NAME" \
  --output_dir llava_7b_norm/projected_features_patch \
  --norm_output_dir llava_7b_norm/projected_feature_norms \
  --feature_source projected \
  --save_dtype float16 \
  --norm_save_dtype float16 \
  --skip_existing

# ================================================================
# [4/5] PCA compress direction features
# ================================================================
echo "[4/5] PCA compression: $SCENE_NAME (dim=$PCA_DIM)"
conda run --no-capture-output -n semantic-mesh python llm_inference/pca_encoder_dense_feature.py \
  --dataset_path "$DATASET_PATH" \
  --feature_dir llava_7b_norm/projected_features_patch \
  --output_dir "llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
  --model_path "llava_norm/pca_projected_patch_model_dim${PCA_DIM}.pkl" \
  --n_components "$PCA_DIM" \
  --fit_mode sampled \
  --max_samples 200000 \
  --batch_size 200000 \
  --save_dtype float16 \
  --skip_existing

# ================================================================
# [5/5] TSDF fusion (direction features + norm scalar)
# ================================================================
echo "[5/5] TSDF mesh fusion: $SCENE_NAME"

conda run --no-capture-output -n semantic-mesh python extract_mesh_mode.py \
  --dataset_path "$DATASET_PATH" \
  --mode feature \
  --n_components "$PCA_DIM" \
  --feature_dir "llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
  --feature_name llava_projected_patch_norm

conda run --no-capture-output -n semantic-mesh python extract_mesh_mode.py \
  --dataset_path "$DATASET_PATH" \
  --mode feature \
  --n_components 1 \
  --feature_dir llava_7b_norm/projected_feature_norms \
  --feature_name llava_projected_patch_feature_norm

echo ""
echo "============================================================"
echo "Reconstruction complete: $SCENE_NAME"
echo "  Mesh:     $DATASET_PATH/mesh/fused_llava_projected_patch_norm_feature_attributes_dim${PCA_DIM}.npy"
echo "  Norms:    $DATASET_PATH/mesh/fused_llava_projected_patch_feature_norm_feature_attributes_dim1.npy"
echo "  PCA:      $DATASET_PATH/llava_norm/pca_projected_patch_model_dim${PCA_DIM}.pkl"
echo ""
echo "Run VQA with:"
echo "  SCENE_NAME=$SCENE_NAME bash llm_inference/run_lerf_ovs_vqa.sh"
echo "============================================================"
