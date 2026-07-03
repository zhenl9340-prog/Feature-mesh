#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
SCANQA_ROOT="${SCANQA_ROOT:-/home/rszhu/Lingzhen/SplatTalk/datasets/scannet/scanqa}"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
QUESTION_JSON="${QUESTION_JSON:-$LLAVA_REPO/data/scanqa_annotations/ScanQA_v1.0_val.json}"
MODEL_PATH="${MODEL_PATH:-/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd}"
MODEL_NAME="${MODEL_NAME:-llava-onevision-qwen2-7b-ov}"
NUM_FRAMES="${NUM_FRAMES:-20}"
PCA_DIM="${PCA_DIM:-48}"
EXCLUDE_SCENES="${EXCLUDE_SCENES:-scene0000_00}"
SCENE_LIMIT="${SCENE_LIMIT:-0}"
SCENE_OFFSET="${SCENE_OFFSET:-0}"

DATA_ROOT="$ROOT/data/scannet_vggt20"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/full_scanqa_mesh_vggt20_c_norm_pca${PCA_DIM}_restore_norm_nb20}"

cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"
eval "$(conda shell.bash hook)"
conda activate semantic-mesh

# ============================================================
# Build scene list
# ============================================================
SCENE_LIST="$OUT_ROOT/scene_list.txt"
mkdir -p "$OUT_ROOT"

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

REPORT_FILE="$OUT_ROOT/reconstruct_report.txt"

echo "=================================================================="
echo "VGGT-${NUM_FRAMES} Mesh Reconstruction (Phase A)"
echo "Scenes: $N | PCA: $PCA_DIM | Output: $OUT_ROOT"
echo "=================================================================="

get_now() { date +%s.%N; }
calc_dur() { awk -v s="$1" -v e="$2" 'BEGIN {printf "%.3f", e - s}'; }

# ============================================================
# Step 1: Prepare all scene data (FPS frame selection)
# ============================================================
echo ""
echo "[Step 1/$N] Prepare image subsets (FPS sampling, ${NUM_FRAMES} frames)"
t1_start=$(get_now)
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
t1_end=$(get_now)
dur_prepare=$(calc_dur "$t1_start" "$t1_end")
echo "Step 1 done: prepared $N datasets in ${dur_prepare}s"

# ============================================================
# Step 2: VGGT inference — all scenes, model loaded once
# ============================================================
echo ""
echo "[Step 2] VGGT inference for all $N scenes (model loaded once)"
t2_start=$(get_now)
python run_inference.py --dataset_path "${ALL_DATASET_PATHS[@]}"
t2_end=$(get_now)
dur_vggt=$(calc_dur "$t2_start" "$t2_end")
echo "Step 2 done: VGGT inference in ${dur_vggt}s"

# Read per-scene inference times
declare -A INF_TIMES
for scene in "${SCENES[@]}"; do
  json_file="$DATA_ROOT/$scene/vggt_results/inference_time.json"
  if [ -f "$json_file" ]; then
    INF_TIMES[$scene]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['inference_time']:.3f}\")")
  else
    INF_TIMES[$scene]="N/A"
  fi
done

# ============================================================
# Step 3: LLaVA feature extraction — all scenes, model loaded once
# ============================================================
echo ""
echo "[Step 3] LLaVA feature extraction for all $N scenes (model loaded once)"
t3_start=$(get_now)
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
t3_end=$(get_now)
dur_llava_feat=$(calc_dur "$t3_start" "$t3_end")
echo "Step 3 done: LLaVA feature extraction in ${dur_llava_feat}s"

# Read per-scene extract times
declare -A FEAT_TIMES
for scene in "${SCENES[@]}"; do
  json_file="$DATA_ROOT/$scene/llava_7b_norm/projected_features_patch/metadata.json"
  if [ -f "$json_file" ]; then
    FEAT_TIMES[$scene]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['extract_time']:.3f}\")")
  else
    FEAT_TIMES[$scene]="N/A"
  fi
done

# ============================================================
# Step 4: Per-scene PCA + Mesh fusion
# ============================================================
echo ""
echo "[Step 4] PCA compress + Mesh fusion per scene"
declare -A PCA_TIMES
declare -A MESH_DIR_TIMES
declare -A MESH_NORM_TIMES

for i in "${!SCENES[@]}"; do
  scene="${SCENES[$i]}"
  dp="$DATA_ROOT/$scene"
  echo "  [$((i+1))/$N] $scene"

  # PCA
  t_pca_start=$(get_now)
  python llm_inference/pca_encoder_dense_feature.py \
    --dataset_path "$dp" \
    --feature_dir llava_7b_norm/projected_features_patch \
    --output_dir "llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
    --model_path "llava_norm/pca_projected_patch_model_dim${PCA_DIM}.pkl" \
    --n_components "$PCA_DIM" \
    --fit_mode sampled --max_samples 200000 --batch_size 200000 \
    --save_dtype float16 --skip_existing
  t_pca_end=$(get_now)
  PCA_TIMES[$scene]=$(calc_dur "$t_pca_start" "$t_pca_end")

  # Mesh fuse direction
  t_md_start=$(get_now)
  python extract_mesh_mode.py \
    --dataset_path "$dp" --mode feature --n_components "$PCA_DIM" \
    --feature_dir "llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
    --feature_name llava_projected_patch_norm
  t_md_end=$(get_now)
  MESH_DIR_TIMES[$scene]=$(calc_dur "$t_md_start" "$t_md_end")

  # Mesh fuse norm
  t_mn_start=$(get_now)
  python extract_mesh_mode.py \
    --dataset_path "$dp" --mode feature --n_components 1 \
    --feature_dir llava_7b_norm/projected_feature_norms \
    --feature_name llava_projected_patch_feature_norm
  t_mn_end=$(get_now)
  MESH_NORM_TIMES[$scene]=$(calc_dur "$t_mn_start" "$t_mn_end")

  # Cleanup: keep only what VQA needs
  rm -rf "$dp/vggt_results" "$dp/llava_7b_norm" \
         "$dp/llava_norm/pca_projected_patch_features_dim${PCA_DIM}" \
         "$dp/images"
  # Keep: mesh/*.npy, llava_norm/pca_*_model_*.pkl

  echo "    done (PCA=${PCA_TIMES[$scene]}s Mesh_dir=${MESH_DIR_TIMES[$scene]}s Mesh_norm=${MESH_NORM_TIMES[$scene]}s)"
done
echo "Step 4 done"

# ============================================================
# Report
# ============================================================
{
  echo ""
  echo "##################################################################"
  echo "VGGT-${NUM_FRAMES} MESH RECONSTRUCTION REPORT"
  echo "##################################################################"
  echo ""
  echo "Config: NUM_FRAMES=$NUM_FRAMES, PCA_DIM=$PCA_DIM, SCENES=$N"
  echo ""
  echo "Batch timing:"
  echo "  Step 1 (Prepare data):        ${dur_prepare}s"
  echo "  Step 2 (VGGT inference):      ${dur_vggt}s"
  echo "  Step 3 (LLaVA features):      ${dur_llava_feat}s"
  echo ""
  echo "Per-scene timing (seconds):"
  echo "--------------------------------------------------------------------------------------------------------------"
  printf "%-18s | %10s | %10s | %10s | %10s | %10s | %10s\n" \
    "Scene" "Inference" "LLaVA Feat" "PCA" "Mesh Dir" "Mesh Norm" "TOTAL"
  echo "--------------------------------------------------------------------------------------------------------------"

  sum_inf=0; sum_feat=0; sum_pca=0; sum_md=0; sum_mn=0; sum_tot=0
  valid=0

  for scene in "${SCENES[@]}"; do
    t_inf="${INF_TIMES[$scene]}"
    t_feat="${FEAT_TIMES[$scene]}"
    t_pca="${PCA_TIMES[$scene]}"
    t_md="${MESH_DIR_TIMES[$scene]}"
    t_mn="${MESH_NORM_TIMES[$scene]}"

    if [[ "$t_inf" != "N/A" && "$t_feat" != "N/A" ]]; then
      t_tot=$(awk "BEGIN {printf \"%.3f\", $t_inf + $t_feat + $t_pca + $t_md + $t_mn}")
      sum_inf=$(awk "BEGIN {print $sum_inf + $t_inf}")
      sum_feat=$(awk "BEGIN {print $sum_feat + $t_feat}")
      sum_pca=$(awk "BEGIN {print $sum_pca + $t_pca}")
      sum_md=$(awk "BEGIN {print $sum_md + $t_md}")
      sum_mn=$(awk "BEGIN {print $sum_mn + $t_mn}")
      sum_tot=$(awk "BEGIN {print $sum_tot + $t_tot}")
      valid=$((valid + 1))
    else
      t_tot="N/A"
    fi

    printf "%-18s | %10s | %10s | %10s | %10s | %10s | %10s\n" \
      "$scene" "$t_inf" "$t_feat" "$t_pca" "$t_md" "$t_mn" "$t_tot"
  done

  echo "--------------------------------------------------------------------------------------------------------------"
  if [ "$valid" -gt 0 ]; then
    avg_inf=$(awk "BEGIN {printf \"%.3f\", $sum_inf / $valid}")
    avg_feat=$(awk "BEGIN {printf \"%.3f\", $sum_feat / $valid}")
    avg_pca=$(awk "BEGIN {printf \"%.3f\", $sum_pca / $valid}")
    avg_md=$(awk "BEGIN {printf \"%.3f\", $sum_md / $valid}")
    avg_mn=$(awk "BEGIN {printf \"%.3f\", $sum_mn / $valid}")
    avg_tot=$(awk "BEGIN {printf \"%.3f\", $sum_tot / $valid}")
    printf "%-18s | %10s | %10s | %10s | %10s | %10s | %10s\n" \
      "AVERAGE" "$avg_inf" "$avg_feat" "$avg_pca" "$avg_md" "$avg_mn" "$avg_tot"
    printf "%-18s | %10s | %10s | %10s | %10s | %10s | %10s\n" \
      "SUM" "$(awk "BEGIN{printf \"%.3f\",$sum_inf}")" \
      "$(awk "BEGIN{printf \"%.3f\",$sum_feat}")" \
      "$(awk "BEGIN{printf \"%.3f\",$sum_pca}")" \
      "$(awk "BEGIN{printf \"%.3f\",$sum_md}")" \
      "$(awk "BEGIN{printf \"%.3f\",$sum_mn}")" \
      "$(awk "BEGIN{printf \"%.3f\",$sum_tot}")"
  fi
  echo "--------------------------------------------------------------------------------------------------------------"
  echo ""
  echo "Disk usage after cleanup:"
  du -sh "$DATA_ROOT" 2>/dev/null || echo "  N/A"
  echo ""
  echo "Retained files per scene:"
  echo "  mesh/fused_llava_projected_patch_norm_feature_attributes_dim${PCA_DIM}.npy"
  echo "  mesh/fused_llava_projected_patch_feature_norm_feature_attributes_dim1.npy"
  echo "  llava_norm/pca_projected_patch_model_dim${PCA_DIM}.pkl"
  echo "  mesh/fused_mesh_feature_dim${PCA_DIM}.ply (geometry)"
  echo "  mesh/fused_mesh_feature_dim1.ply (geometry)"
} | tee "$REPORT_FILE"

echo ""
echo "Report saved to: $REPORT_FILE"
echo "Phase A complete. Run VQA pipeline (Phase B) when ready."
