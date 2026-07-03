#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
LLAVA_NEXT_ROOT="/home/rszhu/Lingzhen/LLaVA-NeXT"
LLAVA_REPO="/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference"
SCANQA_ROOT="/home/rszhu/Lingzhen/SplatTalk/datasets/scannet/scanqa"
QUESTION_JSON="$LLAVA_REPO/data/scanqa_annotations/ScanQA_v1.0_val.json"
MODEL_PATH="/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd"
MODEL_NAME="llava-onevision-qwen2-7b-ov"
DATA_ROOT="$ROOT/data/scannet_vggt20"
FULL_OUT="${FULL_OUT:-$ROOT/outputs/full_scanqa_llava_ov_direct_20view}"
SCENE_LIMIT="${SCENE_LIMIT:-0}"
SCENE_OFFSET="${SCENE_OFFSET:-0}"

cd "$ROOT"
export LLAVA_NEXT_ROOT
export PYTHONPATH="${PYTHONPATH:-}:$LLAVA_NEXT_ROOT"

eval "$(conda shell.bash hook)"
conda activate llava

echo "=================================================================="
echo "LLaVA-OV Direct 20-image VQA Baseline"
echo "Output: $FULL_OUT"
echo "=================================================================="

# Phase 1: VQA inference
echo ""
echo "[Phase 1] VQA inference (model loaded once, all scenes)"
t_start=$(date +%s)

python llm_inference/llava_ov_direct_vqa.py \
  --model_path "$MODEL_PATH" \
  --model_name_override "$MODEL_NAME" \
  --question_json "$QUESTION_JSON" \
  --data_root "$DATA_ROOT" \
  --scanqa_root "$SCANQA_ROOT" \
  --output_dir "$FULL_OUT" \
  --scene_limit "$SCENE_LIMIT" \
  --scene_offset "$SCENE_OFFSET" \
  --max_new_tokens 64 \
  --num_images "${NUM_IMAGES:-0}"

t_end=$(date +%s)
echo "VQA inference done in $((t_end - t_start))s"

# Phase 2: Evaluation
echo ""
echo "[Phase 2] Evaluation"

python llm_inference/evaluate_scanqa_em.py \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_em_eval_results.json"

python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_eval_results.json"

echo ""
echo "=================================================================="
echo "Done. Results: $FULL_OUT"
echo "=================================================================="
