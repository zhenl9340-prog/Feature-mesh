#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
QUESTION_JSON="${QUESTION_JSON:-$LLAVA_REPO/data/scanqa_annotations/ScanQA_v1.0_val.json}"
MODEL_PATH="${MODEL_PATH:-/home/rszhu/.cache/huggingface/hub/models--lmms-lab--llava-onevision-qwen2-7b-ov/snapshots/0b07bf7565e244cf4f39982249eafe8cd799d6dd}"
MODEL_NAME="${MODEL_NAME:-llava-onevision-qwen2-7b-ov}"
NUM_BLOCKS="${NUM_BLOCKS:-20}"
PCA_DIM="${PCA_DIM:-48}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-10000}"
ENTROPY_BATCH_SIZE="${ENTROPY_BATCH_SIZE:-10000}"

DATA_ROOT="$ROOT/data/scannet_vggt20"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/full_scanqa_mesh_vggt20_c_norm_pca${PCA_DIM}_restore_norm_nb${NUM_BLOCKS}}"
SCENE_LIST="$OUT_ROOT/scene_list.txt"

cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"
eval "$(conda shell.bash hook)"
conda activate semantic-mesh

if [ ! -f "$SCENE_LIST" ]; then
  echo "ERROR: scene_list.txt not found at $SCENE_LIST"
  echo "Run Phase A (run_vggt20_reconstruct_all.sh) first."
  exit 1
fi

mapfile -t SCENES < "$SCENE_LIST"
N=${#SCENES[@]}

REPORT_FILE="$OUT_ROOT/vqa_report.txt"

echo "=================================================================="
echo "VGGT-20 VQA Inference + Evaluation (Phase B)"
echo "Scenes: $N | Output: $OUT_ROOT"
echo "=================================================================="

get_now() { date +%s.%N; }
calc_dur() { awk -v s="$1" -v e="$2" 'BEGIN {printf "%.3f", e - s}'; }

# ============================================================
# Step 1: VQA inference — all scenes, model loaded once (batch)
# ============================================================
echo ""
echo "[Step 1] VQA inference for all $N scenes (model loaded once, batch)"

BATCH_JSON="$OUT_ROOT/vqa_batch_config.json"
python - "$DATA_ROOT" "$OUT_ROOT" "$PCA_DIM" "${SCENES[@]}" <<'PY'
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

t_vqa_start=$(get_now)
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
t_vqa_end=$(get_now)
dur_vqa=$(calc_dur "$t_vqa_start" "$t_vqa_end")
echo "Step 1 done: VQA inference in ${dur_vqa}s"

# ============================================================
# Step 2: Build eval files + run per-scene & aggregated metrics
# ============================================================
echo ""
echo "[Step 2] Build eval files and run metrics"
t_eval_start=$(get_now)

mkdir -p "$OUT_ROOT/vqa" "$OUT_ROOT/vqa_official_eval"

for scene in "${SCENES[@]}"; do
  PER_SCENE="$OUT_ROOT/per_scene/$scene"
  python - "$PER_SCENE" "$scene" <<'PY'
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
  cp "$PER_SCENE/vqa/$scene.json" "$OUT_ROOT/vqa/$scene.json"
  cp "$PER_SCENE/vqa/${scene}_gt.json" "$OUT_ROOT/vqa/${scene}_gt.json"
  cp "$PER_SCENE/vqa_official_eval/$scene.json" "$OUT_ROOT/vqa_official_eval/$scene.json"
  cp "$PER_SCENE/vqa_official_eval/${scene}_gt.json" "$OUT_ROOT/vqa_official_eval/${scene}_gt.json"
done

# Per-scene eval
echo "  Running per-scene EM evaluation..."
declare -A EM1_SCORES
declare -A EM1R_SCORES
for scene in "${SCENES[@]}"; do
  PER_SCENE="$OUT_ROOT/per_scene/$scene"
  python llm_inference/evaluate_scanqa_em.py \
    --pred_dir "$PER_SCENE/vqa_official_eval" \
    --output_path "$PER_SCENE/vqa/scanqa_em_eval_results.json"

  EM1_SCORES[$scene]=$(python3 -c "import json; d=json.load(open('$PER_SCENE/vqa/scanqa_em_eval_results.json')); print(f\"{d['summary']['[scanqa] EM1']:.4f}\")")
  EM1R_SCORES[$scene]=$(python3 -c "import json; d=json.load(open('$PER_SCENE/vqa/scanqa_em_eval_results.json')); print(f\"{d['summary']['[scanqa] EM1_refined']:.4f}\")")
done

# Full aggregated eval
echo "  Running aggregated evaluation..."
python llm_inference/evaluate_scanqa_em.py \
  --pred_dir "$OUT_ROOT/vqa_official_eval" \
  --output_path "$OUT_ROOT/vqa/scanqa_em_eval_results.json"

python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
  --pred_dir "$OUT_ROOT/vqa_official_eval" \
  --output_path "$OUT_ROOT/vqa/scanqa_eval_results.json"

t_eval_end=$(get_now)
dur_eval=$(calc_dur "$t_eval_start" "$t_eval_end")
echo "Step 2 done: Evaluation in ${dur_eval}s"

# ============================================================
# Report
# ============================================================
{
  echo ""
  echo "##################################################################"
  echo "VGGT-20 VQA REPORT (Phase B)"
  echo "##################################################################"
  echo ""
  echo "Timing:"
  echo "  VQA inference (all $N scenes, model loaded once): ${dur_vqa}s"
  echo "  Evaluation:                                       ${dur_eval}s"
  echo ""
  echo "Per-scene EM1 / EM1_refined:"
  echo "----------------------------------------------"
  printf "%-18s | %8s | %10s\n" "Scene" "EM1" "EM1_refined"
  echo "----------------------------------------------"
  sum_em1=0; sum_emr=0
  for scene in "${SCENES[@]}"; do
    em1="${EM1_SCORES[$scene]}"
    emr="${EM1R_SCORES[$scene]}"
    printf "%-18s | %8s | %10s\n" "$scene" "$em1" "$emr"
    sum_em1=$(awk "BEGIN {print $sum_em1 + $em1}")
    sum_emr=$(awk "BEGIN {print $sum_emr + $emr}")
  done
  echo "----------------------------------------------"
  avg_em1=$(awk "BEGIN {printf \"%.4f\", $sum_em1 / $N}")
  avg_emr=$(awk "BEGIN {printf \"%.4f\", $sum_emr / $N}")
  printf "%-18s | %8s | %10s\n" "AVERAGE" "$avg_em1" "$avg_emr"
  echo "----------------------------------------------"

  echo ""
  echo "Aggregated metrics (official evaluator):"
  python3 -c "
import json
d = json.load(open('$OUT_ROOT/vqa/scanqa_eval_results.json'))
for k, v in d.get('summary', {}).items():
    print(f'  {k}: {v:.4f}')
"
} | tee "$REPORT_FILE"

echo ""
echo "Report saved to: $REPORT_FILE"
echo "Phase B complete."
