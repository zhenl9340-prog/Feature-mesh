#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
SCENE_ID="${SCENE_ID:-scene0050_00}"
SCANQA_ROOT="${SCANQA_ROOT:-/home/rszhu/Lingzhen/SplatTalk/datasets/scannet/scanqa}"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
QUESTION_JSON="${QUESTION_JSON:-$LLAVA_REPO/data/scanqa_annotations/ScanQA_v1.0_val.json}"
MODEL_PATH="${MODEL_PATH:-/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd}"
MODEL_NAME="${MODEL_NAME:-llava-onevision-qwen2-7b-ov}"
NUM_FRAMES="${NUM_FRAMES:-20}"
NUM_BLOCKS="${NUM_BLOCKS:-20}"
PCA_DIM="${PCA_DIM:-48}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-10000}"
ENTROPY_BATCH_SIZE="${ENTROPY_BATCH_SIZE:-10000}"

DATA_ROOT="$ROOT/data/scannet_vggt20"
DATASET_PATH="$DATA_ROOT/$SCENE_ID"
SCENE_SRC="$SCANQA_ROOT/$SCENE_ID"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/scanqa_mesh_vggt20_${SCENE_ID}_norm_pca${PCA_DIM}_restore_norm}"

cd "$ROOT"

echo "[1/7] Prepare ScanQA image subset: $SCENE_ID (${NUM_FRAMES} frames, FPS sampling)"
conda run --no-capture-output -n semantic-mesh python llm_inference/prepare_scannet_vggt_subset.py \
  --scene_dir "$SCENE_SRC" \
  --output_dir "$DATASET_PATH" \
  --num_frames "$NUM_FRAMES" \
  --materialize symlink \
  --overwrite

echo "[2/7] VGGT inference (original, ~20 frames)"
conda run --no-capture-output -n semantic-mesh python run_inference.py \
  --dataset_path "$DATASET_PATH"

echo "[3/7] Extract L2-normalized projected directions and original norm maps in one pass"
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

echo "[4/7] PCA-compress normalized direction features"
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

echo "[5/7] Mesh-fuse PCA direction features and original norm scalar"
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

echo "[6/7] VQA with inverse PCA and restored original feature magnitudes"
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
  --scene_id "$SCENE_ID" \
  --mode scanqa \
  --output_dir "$OUT_ROOT/vqa" \
  --num_blocks "$NUM_BLOCKS" \
  --feature_space projected \
  --decode_batch_size "$DECODE_BATCH_SIZE" \
  --entropy_batch_size "$ENTROPY_BATCH_SIZE" \
  --max_new_tokens 64 \
  --input_device cuda

echo "[7/7] Build official-eval files and run metrics"
python - "$OUT_ROOT" "$SCENE_ID" <<'PY'
import json
import sys
from pathlib import Path

out_root = Path(sys.argv[1])
scene_id = sys.argv[2]
vqa = out_root / "vqa"
eval_dir = out_root / "vqa_official_eval"
eval_dir.mkdir(parents=True, exist_ok=True)

pred_path = vqa / f"{scene_id}.json"
gt_path = vqa / f"{scene_id}_gt.json"
pred = json.load(open(pred_path))
gt = json.load(open(gt_path))
json.dump(pred, open(vqa / f"{scene_id}_string_ids.json", "w"), indent=2, ensure_ascii=False)
json.dump(gt, open(vqa / f"{scene_id}_gt_string_ids.json", "w"), indent=2, ensure_ascii=False)
for idx, row in enumerate(pred):
    row["question_id"] = idx
for idx, row in enumerate(gt):
    row["question_id"] = idx
json.dump(pred, open(pred_path, "w"), indent=2, ensure_ascii=False)
json.dump(gt, open(gt_path, "w"), indent=2, ensure_ascii=False)
json.dump(pred, open(eval_dir / f"{scene_id}.json", "w"), indent=2, ensure_ascii=False)
json.dump(gt, open(eval_dir / f"{scene_id}_gt.json", "w"), indent=2, ensure_ascii=False)
print(f"Prepared official eval dir: {eval_dir}")
PY

conda run --no-capture-output -n llava python llm_inference/evaluate_scanqa_em.py \
  --pred_dir "$OUT_ROOT/vqa_official_eval" \
  --output_path "$OUT_ROOT/vqa/scanqa_em_eval_results.json"

conda run --no-capture-output -n llava python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
  --pred_dir "$OUT_ROOT/vqa_official_eval" \
  --output_path "$OUT_ROOT/vqa/scanqa_eval_results.json"

echo "Done: $OUT_ROOT"
