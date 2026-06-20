#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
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
EXCLUDE_SCENES="${EXCLUDE_SCENES:-scene0000_00}"
SCENE_LIMIT="${SCENE_LIMIT:-0}"
SCENE_OFFSET="${SCENE_OFFSET:-0}"
CLEANUP_SCENE_DATA="${CLEANUP_SCENE_DATA:-0}"

DATA_ROOT="$ROOT/data/scannet_vggt20"
FULL_OUT="${FULL_OUT:-$ROOT/outputs/full_scanqa_mesh_vggt20_c_norm_pca${PCA_DIM}_restore_norm_nb${NUM_BLOCKS}}"

cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"

# Activate semantic-mesh env for the entire script
eval "$(conda shell.bash hook)"
conda activate semantic-mesh

# ============================================================
# Build scene list
# ============================================================
SCENE_LIST="$FULL_OUT/scene_list.txt"
mkdir -p "$FULL_OUT/vqa" "$FULL_OUT/vqa_official_eval"

python - "$QUESTION_JSON" "$SCENE_LIST" "$EXCLUDE_SCENES" <<'PY'
import json, re, sys
from pathlib import Path
question_json, scene_list, exclude_str = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
exclude = {s.strip() for s in exclude_str.split(",") if s.strip()}
rows = json.load(open(question_json))
scenes, seen = [], set()
for row in rows:
    scene = row.get("scene_id") or row.get("scene") or ""
    if not scene:
        m = re.search(r"(scene\d{4}_\d{2})", str(row.get("question_id", "")))
        scene = m.group(1) if m else ""
    if scene and scene not in exclude and scene not in seen:
        seen.add(scene); scenes.append(scene)
scene_list.parent.mkdir(parents=True, exist_ok=True)
scene_list.write_text("\n".join(scenes) + "\n")
print(f"Wrote {len(scenes)} scenes (excluded: {sorted(exclude)})")
PY

mapfile -t SCENES < "$SCENE_LIST"
TOTAL=${#SCENES[@]}
END=$TOTAL
if [[ "$SCENE_LIMIT" != "0" ]]; then
  END=$((SCENE_OFFSET + SCENE_LIMIT))
  (( END > TOTAL )) && END=$TOTAL
fi
SCENES=("${SCENES[@]:$SCENE_OFFSET:$((END - SCENE_OFFSET))}")
N=${#SCENES[@]}

echo "=================================================================="
echo "VGGT-${NUM_FRAMES} VQA Pipeline (phased, model-loaded-once)"
echo "Scenes: $N (offset=$SCENE_OFFSET, limit=$SCENE_LIMIT)"
echo "=================================================================="

# ============================================================
# Phase 1: Prepare all scene data (FPS frame selection)
# ============================================================
echo ""
echo "[Phase 1/$N scenes] Prepare image subsets (FPS sampling)"
ALL_DATASET_PATHS=()
for scene in "${SCENES[@]}"; do
  DATASET_PATH="$DATA_ROOT/$scene"
  SCENE_SRC="$SCANQA_ROOT/$scene"
  python llm_inference/prepare_scannet_vggt_subset.py \
    --scene_dir "$SCENE_SRC" \
    --output_dir "$DATASET_PATH" \
    --num_frames "$NUM_FRAMES" \
    --materialize symlink \
    --overwrite
  ALL_DATASET_PATHS+=("$DATASET_PATH")
done
echo "Prepared ${#ALL_DATASET_PATHS[@]} datasets"

# ============================================================
# Phase 2: VGGT inference — all scenes, model loaded once
# ============================================================
echo ""
echo "[Phase 2] VGGT inference for all $N scenes (model loaded once)"
t_start=$(date +%s)
python run_inference.py --dataset_path "${ALL_DATASET_PATHS[@]}"
t_end=$(date +%s)
echo "VGGT inference done in $((t_end - t_start))s"

# ============================================================
# Phase 3: LLaVA feature extraction — all scenes, model loaded once
# ============================================================
echo ""
echo "[Phase 3] LLaVA feature extraction for all $N scenes (model loaded once)"
t_start=$(date +%s)
python llm_inference/compute_splattalk_llava_dense_feature.py \
  --dataset_path "${ALL_DATASET_PATHS[@]}" \
  --splattalk_repo "$LLAVA_REPO" \
  --model_path "$MODEL_PATH" \
  --model_name_override "$MODEL_NAME" \
  --output_dir llava_7b_norm/projected_features_patch \
  --norm_output_dir llava_7b_norm/projected_feature_norms \
  --feature_source projected \
  --save_dtype float16 \
  --norm_save_dtype float16 \
  --attn_implementation sdpa \
  --skip_existing
t_end=$(date +%s)
echo "LLaVA feature extraction done in $((t_end - t_start))s"

# ============================================================
# Phase 4: Per-scene PCA + mesh fusion (no GPU model needed, fast)
# ============================================================
echo ""
echo "[Phase 4] PCA + Mesh fusion per scene"
for i in "${!SCENES[@]}"; do
  scene="${SCENES[$i]}"
  DATASET_PATH="$DATA_ROOT/$scene"
  echo "  [$((i+1))/$N] $scene: PCA compress"
  python llm_inference/pca_encoder_dense_feature.py \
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

  echo "  [$((i+1))/$N] $scene: Mesh fuse (direction + norm)"
  python extract_mesh_mode.py \
    --dataset_path "$DATASET_PATH" \
    --mode feature \
    --n_components "$PCA_DIM" \
    --feature_dir "llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
    --feature_name llava_projected_patch_norm

  python extract_mesh_mode.py \
    --dataset_path "$DATASET_PATH" \
    --mode feature \
    --n_components 1 \
    --feature_dir llava_7b_norm/projected_feature_norms \
    --feature_name llava_projected_patch_feature_norm
done
echo "Phase 4 done"

# ============================================================
# Phase 5: VQA inference — all scenes, model loaded once (batch)
# ============================================================
echo ""
echo "[Phase 5] VQA inference for all $N scenes (model loaded once, batch)"
t_start=$(date +%s)

BATCH_JSON="$FULL_OUT/vqa_batch_config.json"
python - "$DATA_ROOT" "$FULL_OUT" "$PCA_DIM" "${SCENES[@]}" <<'PY'
import json, sys
data_root, full_out, pca_dim = sys.argv[1], sys.argv[2], sys.argv[3]
scenes = sys.argv[4:]
batch = []
for scene in scenes:
    dp = f"{data_root}/{scene}"
    batch.append({
        "scene_id": scene,
        "mesh_feature_path": f"{dp}/mesh/fused_llava_projected_patch_norm_feature_attributes_dim{pca_dim}.npy",
        "mesh_feature_norm_path": f"{dp}/mesh/fused_llava_projected_patch_feature_norm_feature_attributes_dim1.npy",
        "pca_model_path": f"{dp}/llava_norm/pca_projected_patch_model_dim{pca_dim}.pkl",
        "output_dir": f"{full_out}/per_scene/{scene}/vqa",
    })
out = f"{full_out}/vqa_batch_config.json"
json.dump(batch, open(out, "w"), indent=2)
print(f"Wrote {len(batch)} scene configs to {out}")
PY

python llm_inference/mesh_feature_vqa.py \
  --mesh_feature_path dummy \
  --llava_repo "$LLAVA_REPO" \
  --model_base "$MODEL_PATH" \
  --model_name_override "$MODEL_NAME" \
  --backend splattalk \
  --attn_implementation sdpa \
  --question_json "$QUESTION_JSON" \
  --mode scanqa \
  --num_blocks "$NUM_BLOCKS" \
  --feature_space projected \
  --decode_batch_size "$DECODE_BATCH_SIZE" \
  --entropy_batch_size "$ENTROPY_BATCH_SIZE" \
  --max_new_tokens 64 \
  --input_device cuda \
  --batch_scenes_json "$BATCH_JSON"

t_end=$(date +%s)
echo "VQA inference done in $((t_end - t_start))s"

# ============================================================
# Phase 6: Build eval files + run metrics
# ============================================================
echo ""
echo "[Phase 6] Build eval files and run metrics"
for scene in "${SCENES[@]}"; do
  OUT_ROOT="$FULL_OUT/per_scene/$scene"

  python - "$OUT_ROOT" "$scene" <<'PY'
import json, sys
from pathlib import Path
out_root, scene_id = Path(sys.argv[1]), sys.argv[2]
vqa = out_root / "vqa"
eval_dir = out_root / "vqa_official_eval"
eval_dir.mkdir(parents=True, exist_ok=True)
pred = json.load(open(vqa / f"{scene_id}.json"))
gt = json.load(open(vqa / f"{scene_id}_gt.json"))
for idx, row in enumerate(pred): row["question_id"] = idx
for idx, row in enumerate(gt): row["question_id"] = idx
json.dump(pred, open(vqa / f"{scene_id}.json", "w"), indent=2, ensure_ascii=False)
json.dump(gt, open(vqa / f"{scene_id}_gt.json", "w"), indent=2, ensure_ascii=False)
json.dump(pred, open(eval_dir / f"{scene_id}.json", "w"), indent=2, ensure_ascii=False)
json.dump(gt, open(eval_dir / f"{scene_id}_gt.json", "w"), indent=2, ensure_ascii=False)
PY

  cp "$OUT_ROOT/vqa/$scene.json" "$FULL_OUT/vqa/$scene.json"
  cp "$OUT_ROOT/vqa/${scene}_gt.json" "$FULL_OUT/vqa/${scene}_gt.json"
  cp "$OUT_ROOT/vqa_official_eval/$scene.json" "$FULL_OUT/vqa_official_eval/$scene.json"
  cp "$OUT_ROOT/vqa_official_eval/${scene}_gt.json" "$FULL_OUT/vqa_official_eval/${scene}_gt.json"
done

# Per-scene eval
for scene in "${SCENES[@]}"; do
  OUT_ROOT="$FULL_OUT/per_scene/$scene"
  python llm_inference/evaluate_scanqa_em.py \
    --pred_dir "$OUT_ROOT/vqa_official_eval" \
    --output_path "$OUT_ROOT/vqa/scanqa_em_eval_results.json"
  python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
    --pred_dir "$OUT_ROOT/vqa_official_eval" \
    --output_path "$OUT_ROOT/vqa/scanqa_eval_results.json"
  cp "$OUT_ROOT/vqa/scanqa_eval_results.json" "$FULL_OUT/vqa/${scene}_scanqa_eval_results.json"
  cp "$OUT_ROOT/vqa/scanqa_em_eval_results.json" "$FULL_OUT/vqa/${scene}_scanqa_em_eval_results.json"
done

# Full aggregated eval
echo ""
echo "[Phase 6] Full aggregated evaluation"
python llm_inference/evaluate_scanqa_em.py \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_em_eval_results.json"

python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_eval_results.json"

# ============================================================
# Cleanup
# ============================================================
if [[ "$CLEANUP_SCENE_DATA" == "1" ]]; then
  echo "[cleanup] Removing intermediate scene data"
  rm -rf "$DATA_ROOT"
fi

echo ""
echo "=================================================================="
echo "Done. Results: $FULL_OUT"
echo "=================================================================="
