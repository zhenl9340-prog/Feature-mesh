#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
SCANQA_ROOT="/home/rszhu/Lingzhen/SplatTalk/datasets/scannet/scanqa"
DATA_ROOT="$ROOT/data/scannet_vggt20"
NUM_FRAMES=20

SCENES=(scene0064_00 scene0246_00 scene0314_00 scene0334_00)

cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"
eval "$(conda shell.bash hook)"
conda activate semantic-mesh

echo "=================================================================="
echo "Rebuild RGB meshes for ${#SCENES[@]} scenes"
echo "=================================================================="

# Step 1: Re-create image symlinks
echo ""
echo "[Step 1] Re-create image symlinks (FPS sampling, ${NUM_FRAMES} frames)"
ALL_DATASET_PATHS=()
for scene in "${SCENES[@]}"; do
  DATASET_PATH="$DATA_ROOT/$scene"
  SCENE_SRC="$SCANQA_ROOT/$scene"
  echo "  Preparing $scene ..."
  python llm_inference/prepare_scannet_vggt_subset.py \
    --scene_dir "$SCENE_SRC" \
    --output_dir "$DATASET_PATH" \
    --num_frames "$NUM_FRAMES" \
    --materialize symlink \
    --overwrite
  ALL_DATASET_PATHS+=("$DATASET_PATH")
done
echo "Step 1 done."

# Step 2: VGGT inference (model loaded once for all scenes)
echo ""
echo "[Step 2] VGGT inference for ${#SCENES[@]} scenes"
python run_inference.py --dataset_path "${ALL_DATASET_PATHS[@]}"
echo "Step 2 done."

# Step 3: Extract RGB mesh per scene
echo ""
echo "[Step 3] Extract RGB mesh per scene"
for scene in "${SCENES[@]}"; do
  dp="$DATA_ROOT/$scene"
  echo "  Extracting RGB mesh for $scene ..."
  python extract_mesh_mode.py \
    --dataset_path "$dp" \
    --mode rgb
  echo "  Done: $scene"
done
echo "Step 3 done."

# Step 4: Clean up intermediate files (vggt_results + images symlinks)
echo ""
echo "[Step 4] Cleanup intermediate files"
for scene in "${SCENES[@]}"; do
  dp="$DATA_ROOT/$scene"
  rm -rf "$dp/vggt_results" "$dp/images"
  echo "  Cleaned $scene"
done
echo "Step 4 done."

echo ""
echo "=================================================================="
echo "All done! RGB meshes saved to:"
for scene in "${SCENES[@]}"; do
  echo "  $DATA_ROOT/$scene/mesh/fused_mesh_rgb.ply"
done
echo "=================================================================="
