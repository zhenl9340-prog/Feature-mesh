#!/usr/bin/env bash
# ==========================================================================
# Run VQA on a reconstructed lerf_ovs scene
#
# Usage:
#   SCENE_NAME=figurines bash llm_inference/run_lerf_ovs_vqa.sh
#
# Custom questions:
#   SCENE_NAME=figurines QUESTION_JSON=my_questions.json bash llm_inference/run_lerf_ovs_vqa.sh
#
# Question JSON format (list of dicts):
#   [{"question": "What objects are on the table?"}, ...]
# ==========================================================================
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
SCENE_NAME="${SCENE_NAME:-figurines}"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
MODEL_PATH="${MODEL_PATH:-/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd}"
MODEL_NAME="${MODEL_NAME:-llava-onevision-qwen2-7b-ov}"
PCA_DIM="${PCA_DIM:-48}"
NUM_BLOCKS="${NUM_BLOCKS:-20}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-10000}"
ENTROPY_BATCH_SIZE="${ENTROPY_BATCH_SIZE:-10000}"

DATASET_PATH="$ROOT/data/lerf_ovs_fastvggt/$SCENE_NAME"
QUESTION_JSON="${QUESTION_JSON:-$ROOT/llm_inference/lerf_ovs_questions/${SCENE_NAME}.json}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/lerf_ovs_vqa_${SCENE_NAME}}"

cd "$ROOT"

# Validate inputs
if [ ! -d "$DATASET_PATH/mesh" ]; then
    echo "Error: Mesh directory not found at $DATASET_PATH/mesh"
    echo "Run reconstruction first: SCENE_NAME=$SCENE_NAME bash llm_inference/run_lerf_ovs_llava_reconstruct.sh"
    exit 1
fi
if [ ! -f "$QUESTION_JSON" ]; then
    echo "Error: Question JSON not found at $QUESTION_JSON"
    echo "Create a JSON file with format: [{\"question\": \"...\"}, ...]"
    exit 1
fi

echo "============================================================"
echo "lerf_ovs VQA: $SCENE_NAME"
echo "  Questions: $QUESTION_JSON"
echo "  Output:    $OUT_ROOT/vqa/"
echo "============================================================"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 conda run --no-capture-output -n llava \
  python llm_inference/mesh_feature_vqa.py \
  --mesh_feature_path "$DATASET_PATH/mesh/fused_llava_projected_patch_norm_feature_attributes_dim${PCA_DIM}.npy" \
  --mesh_feature_norm_path "$DATASET_PATH/mesh/fused_llava_projected_patch_feature_norm_feature_attributes_dim1.npy" \
  --pca_model_path "$DATASET_PATH/llava_norm/pca_projected_patch_model_dim${PCA_DIM}.pkl" \
  --llava_repo "$LLAVA_REPO" \
  --model_base "$MODEL_PATH" \
  --model_name_override "$MODEL_NAME" \
  --backend splattalk \
  --question_json "$QUESTION_JSON" \
  --mode scanqa \
  --output_dir "$OUT_ROOT/vqa" \
  --num_blocks "$NUM_BLOCKS" \
  --feature_space projected \
  --decode_batch_size "$DECODE_BATCH_SIZE" \
  --entropy_batch_size "$ENTROPY_BATCH_SIZE" \
  --max_new_tokens 128 \
  --input_device cuda

echo ""
echo "============================================================"
echo "VQA complete: $SCENE_NAME"
echo "  Results saved to: $OUT_ROOT/vqa/results.json"
echo "============================================================"
