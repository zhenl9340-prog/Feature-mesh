#!/bin/bash
#
# FastVGGT + CLIP Lifting: full reconstruction + evaluation pipeline.
# Test frames participate in VGGT inference (for pose estimation) but are
# excluded from mesh construction. After mesh is built, features are rendered
# at ALL viewpoints (including test), and evaluated against GT labels.
#
# Usage:
#   bash clip_lifting/run_fastvggt_clip_eval.sh
#   MAX_FRAMES=120 bash clip_lifting/run_fastvggt_clip_eval.sh

# ========== Setup ==========
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_ROOT}"
cd "$PROJECT_ROOT"

DATA_SOURCE_DIR="/home/rszhu/Lingzhen/vggt/data/lerf_ovs"
OUTPUT_DIR="$PROJECT_ROOT/data/lerf_ovs_fastvggt"
DATASET_NAMES=("figurines" "ramen" "teatime" "waldo_kitchen")

n_components=48
MAX_FRAMES="${MAX_FRAMES:-100}"

# ========== Smooth hyperparameters per scene ==========
declare -A SMOOTH_PARAMS
SMOOTH_PARAMS["figurines"]="0.7,4,0.1"
SMOOTH_PARAMS["ramen"]="0,0,0"
SMOOTH_PARAMS["teatime"]="0.35,3,0.1"
SMOOTH_PARAMS["waldo_kitchen"]="0.4,5,0.1"

# ========== Eval mask thresholds per scene ==========
declare -A CLIP_MASK_THRESH
CLIP_MASK_THRESH["figurines"]="${MASK_THRESH_FIGURINES:-0.5}"
CLIP_MASK_THRESH["ramen"]="${MASK_THRESH_RAMEN:-0.6}"
CLIP_MASK_THRESH["teatime"]="${MASK_THRESH_TEATIME:-0.5}"
CLIP_MASK_THRESH["waldo_kitchen"]="${MASK_THRESH_WALDO_KITCHEN:-0.5}"
DEFAULT_CLIP_MASK_THRESH="${DEFAULT_CLIP_MASK_THRESH:-0.5}"

# ========== Report setup ==========
REPORT_DIR="${OUTPUT_DIR}/reports_fastvggt_pca${n_components}"
mkdir -p "$REPORT_DIR"
REPORT_FILE="${REPORT_DIR}/full_eval_report.txt"

set -e

get_now() { date +%s.%N; }
calc_duration() { awk -v s="$1" -v e="$2" 'BEGIN {printf "%.3f", e - s}'; }

echo "=================================================================="
echo "[FastVGGT CLIP Reconstruct + Eval]"
echo "  Source:     $DATA_SOURCE_DIR"
echo "  Output:     $OUTPUT_DIR"
echo "  Max frames: $MAX_FRAMES (test frames always included)"
echo "=================================================================="

# ==================================================================
# [0] Prepare output directories
# ==================================================================
echo ""
echo "[0/8] Preparing output directories..."

for scene in "${DATASET_NAMES[@]}"; do
    scene_out="$OUTPUT_DIR/$scene"
    mkdir -p "$scene_out"

    cp "$DATA_SOURCE_DIR/$scene/test_list.txt" "$scene_out/" 2>/dev/null || true

    # Symlink label and gt_clip for evaluation
    if [ -d "$DATA_SOURCE_DIR/$scene/label" ] && [ ! -e "$scene_out/label" ]; then
        ln -s "$DATA_SOURCE_DIR/$scene/label" "$scene_out/label"
    fi
    if [ -d "$DATA_SOURCE_DIR/$scene/clip/gt_clip" ]; then
        mkdir -p "$scene_out/clip"
        if [ ! -e "$scene_out/clip/gt_clip" ]; then
            ln -s "$DATA_SOURCE_DIR/$scene/clip/gt_clip" "$scene_out/clip/gt_clip"
        fi
    fi
done

# Build path arrays
ALL_SOURCE_PATHS=()
ALL_OUTPUT_PATHS=()
for scene in "${DATASET_NAMES[@]}"; do
    ALL_SOURCE_PATHS+=("$DATA_SOURCE_DIR/$scene")
    ALL_OUTPUT_PATHS+=("$OUTPUT_DIR/$scene")
done

# ==================================================================
# [1/8] FastVGGT Inference (with test frames for pose estimation)
# ==================================================================
echo ""
echo "[1/8] Running FastVGGT inference (prioritize_test, max_frames=$MAX_FRAMES)..."
start_inf_all=$(get_now)
python run_inference_fastvggt.py \
    --dataset_path "${ALL_SOURCE_PATHS[@]}" \
    --image_source prioritize_test \
    --output_root "$OUTPUT_DIR" \
    --max_frames "$MAX_FRAMES"
end_inf_all=$(get_now)
dur_inf_all=$(calc_duration "$start_inf_all" "$end_inf_all")
echo "FastVGGT inference done in ${dur_inf_all}s"

# Generate train_list.txt: all processed frames MINUS test frames
echo "Generating train_list.txt (non-test frames only)..."
for scene in "${DATASET_NAMES[@]}"; do
    python3 -c "
import os, sys
rgb_dir = sys.argv[1]
test_file = sys.argv[2]
out_file = sys.argv[3]
test_stems = set()
if os.path.exists(test_file):
    with open(test_file) as f:
        for line in f:
            s = line.strip()
            if s:
                test_stems.add(os.path.splitext(s)[0])
all_frames = sorted(os.listdir(rgb_dir))
train_frames = [n for n in all_frames if os.path.splitext(n)[0] not in test_stems]
with open(out_file, 'w') as f:
    f.writelines(n + '\n' for n in train_frames)
print(f'  {os.path.basename(os.path.dirname(os.path.dirname(rgb_dir)))}: {len(train_frames)} train + {len(all_frames)-len(train_frames)} test = {len(all_frames)} total in vggt_results')
" "$OUTPUT_DIR/$scene/vggt_results/rgb" \
  "$DATA_SOURCE_DIR/$scene/test_list.txt" \
  "$OUTPUT_DIR/$scene/train_list.txt"
done

# Read per-scene inference times
declare -A INF_TIMES
for scene in "${DATASET_NAMES[@]}"; do
    json_file="$OUTPUT_DIR/$scene/vggt_results/inference_time.json"
    if [ -f "$json_file" ]; then
        INF_TIMES[$scene]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['inference_time']:.3f}\")")
    else
        INF_TIMES[$scene]="N/A"
    fi
done

# ==================================================================
# [2/8] CLIP Feature Extraction (non-test frames only, via train_list.txt)
# ==================================================================
echo ""
echo "[2/8] Extracting CLIP features..."
start_clip_all=$(get_now)
python clip_lifting/compute_obj_feature.py --dataset_path "${ALL_OUTPUT_PATHS[@]}"
end_clip_all=$(get_now)
dur_clip_all=$(calc_duration "$start_clip_all" "$end_clip_all")
echo "CLIP feature extraction done in ${dur_clip_all}s"

declare -A CLIP_TIMES
for scene in "${DATASET_NAMES[@]}"; do
    json_file="$OUTPUT_DIR/$scene/clip/extract_time.json"
    if [ -f "$json_file" ]; then
        CLIP_TIMES[$scene]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['extract_time']:.3f}\")")
    else
        CLIP_TIMES[$scene]="N/A"
    fi
done

# ==================================================================
# [3/8] ~ [6/8] Per-scene: PCA + Projection + Mesh + Smooth
# ==================================================================
declare -A ENCODE_TIMES PROJECT_TIMES MESH_TIMES SMOOTH_TIMES

for scene in "${DATASET_NAMES[@]}"; do
    dataset_path="$OUTPUT_DIR/$scene"
    echo ""
    echo "=== $scene: steps 3-6 ==="

    start_step=$(get_now)
    python clip_lifting/pca_encoder_obj.py --dataset_path "$dataset_path" --n_components "$n_components"
    ENCODE_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    start_step=$(get_now)
    python clip_lifting/feature_projection.py --dataset_path "$dataset_path" --pca_flag --n_components "$n_components"
    PROJECT_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    start_step=$(get_now)
    python extract_mesh_mode.py --dataset_path "$dataset_path" --mode feature --n_components "$n_components"
    MESH_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    smooth_cfg="${SMOOTH_PARAMS[$scene]}"
    start_step=$(get_now)
    if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
        SMOOTH_TIMES[$scene]="0.000"
    else
        IFS=',' read -r s_lam s_iter s_sigma <<< "$smooth_cfg"
        python clip_lifting/smooth_mesh_feature.py \
            --dataset_path "$dataset_path" \
            --n_components "$n_components" \
            --mode bilateral \
            --lam "$s_lam" --iterations "$s_iter" --sigma "$s_sigma" \
            --suffix "_uniform"
    fi
    SMOOTH_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")
    echo "  $scene: reconstruct done"
done

# ==================================================================
# [7/8] Render CLIP features at ALL viewpoints (including test)
# ==================================================================
echo ""
echo "[7/8] Rendering CLIP features..."
declare -A RENDER_TIMES

for scene in "${DATASET_NAMES[@]}"; do
    dataset_path="$OUTPUT_DIR/$scene"
    echo "  Rendering $scene..."
    start_step=$(get_now)
    python clip_lifting/render_clip_feature.py \
        --dataset_path "$dataset_path" \
        --n_components "$n_components" \
        --vis
    RENDER_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")
done

# ==================================================================
# [8/8] Evaluate against GT labels
# ==================================================================
echo ""
echo "[8/8] Evaluating..."
declare -A EVAL_TIMES IOU_LOGS

for scene in "${DATASET_NAMES[@]}"; do
    dataset_path="$OUTPUT_DIR/$scene"
    mask_thresh="${CLIP_MASK_THRESH[$scene]:-$DEFAULT_CLIP_MASK_THRESH}"
    echo "  Evaluating $scene (mask_thresh=$mask_thresh)..."

    start_step=$(get_now)
    eval_output=$(python eval/evaluate_clip_feature.py \
        --dataset_name "$scene" \
        --feat_dir "$OUTPUT_DIR/$scene/clip/render_clip_dim${n_components}/features" \
        --output_dir "$OUTPUT_DIR/eval_result_fastvggt" \
        --label_folder "$OUTPUT_DIR/$scene/clip/gt_clip" \
        --pca_model_path "$OUTPUT_DIR/$scene/clip/pca_model_dim${n_components}.pkl" \
        --mask_thresh "$mask_thresh" \
        --rgb_dir "$OUTPUT_DIR/$scene/vggt_results/rgb" \
        --heatmap_alpha 0.5)
    echo "$eval_output"
    EVAL_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    miou_val=$(echo "$eval_output" | grep "Overall mIoU:" | awk '{print $NF}')
    IOU_LOGS[$scene]="${miou_val:-N/A}"
done

# ==================================================================
# Compute overall mIoU
# ==================================================================
total_miou=0; valid_count=0
for scene in "${DATASET_NAMES[@]}"; do
    val="${IOU_LOGS[$scene]}"
    if [[ "$val" != "N/A" && "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        total_miou=$(awk "BEGIN {print $total_miou + $val}")
        valid_count=$((valid_count + 1))
    fi
done
if [ $valid_count -gt 0 ]; then
    avg_miou=$(awk "BEGIN {printf \"%.4f\", $total_miou / $valid_count}")
else
    avg_miou="N/A"
fi

# ==================================================================
# Report
# ==================================================================
{
    echo ""
    echo "##################################################################"
    echo "FASTVGGT CLIP RECONSTRUCT + EVAL REPORT (PCA n_components=$n_components)"
    echo "##################################################################"
    echo ""
    echo "Max frames:   $MAX_FRAMES (prioritize_test)"
    echo ""

    echo "Table 1: Reconstruction Time (seconds)"
    echo "---------------------------------------------------------------------------------------------------------------------------"
    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "Dataset" "Inference" "CLIP" "PCA" "Project" "Mesh" "Smooth" "Render" "Eval"
    echo "---------------------------------------------------------------------------------------------------------------------------"

    for scene in "${DATASET_NAMES[@]}"; do
        printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
            "$scene" \
            "${INF_TIMES[$scene]}" "${CLIP_TIMES[$scene]}" \
            "${ENCODE_TIMES[$scene]}" "${PROJECT_TIMES[$scene]}" \
            "${MESH_TIMES[$scene]}" "${SMOOTH_TIMES[$scene]}" \
            "${RENDER_TIMES[$scene]}" "${EVAL_TIMES[$scene]}"
    done
    echo "---------------------------------------------------------------------------------------------------------------------------"

    echo ""
    echo "Table 2: Semantic Segmentation mIoU"
    echo "----------------------------------------"
    printf "%-20s | %-10s\n" "Dataset" "mIoU"
    echo "----------------------------------------"
    for scene in "${DATASET_NAMES[@]}"; do
        printf "%-20s | %-10s\n" "$scene" "${IOU_LOGS[$scene]}"
    done
    echo "----------------------------------------"
    printf "%-20s | %-10s\n" "OVERALL AVERAGE" "$avg_miou"
    echo "----------------------------------------"
} | tee "$REPORT_FILE"

echo ""
echo "Done. Report saved to: $REPORT_FILE"
