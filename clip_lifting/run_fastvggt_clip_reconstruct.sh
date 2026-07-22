#!/bin/bash
#
# FastVGGT + CLIP Lifting full reconstruction pipeline for lerf_ovs dataset.
# Uses all frames EXCEPT test frames for 3D reconstruction.
#
# Data source:  /home/rszhu/Lingzhen/vggt/data/lerf_ovs/{figurines,ramen,teatime,waldo_kitchen}
# Output:       $PROJECT_ROOT/data/lerf_ovs_fastvggt/<scene>/
#
# Pipeline steps:
#   [0/6] Prepare output directories + generate train_list.txt (all - test)
#   [1/6] FastVGGT inference (depth + pose estimation)
#   [2/6] CLIP feature extraction (MaskCLIP + MobileSAMv2)
#   [3/6] PCA encoding
#   [4/6] Feature projection to dense feature maps
#   [5/6] Mesh extraction (TSDF fusion)
#   [6/6] Mesh feature smoothing

# ========== Setup ==========
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_ROOT}"
cd "$PROJECT_ROOT"

DATA_SOURCE_DIR="/home/rszhu/Lingzhen/vggt/data/lerf_ovs"
OUTPUT_DIR="$PROJECT_ROOT/data/lerf_ovs_fastvggt"
DATASET_NAMES=("figurines" "ramen" "teatime" "waldo_kitchen")

n_components=48

# Max frames per scene for FastVGGT inference (uniform subsampling).
# Set to "" or 0 to use all frames. RTX 4090 (24GB) can handle ~40 frames.
MAX_FRAMES="${MAX_FRAMES:-40}"

# ========== Smooth hyperparameters per scene ==========
declare -A SMOOTH_PARAMS
SMOOTH_PARAMS["figurines"]="0.7,4,0.1"
SMOOTH_PARAMS["ramen"]="0,0,0"
SMOOTH_PARAMS["teatime"]="0.35,3,0.1"
SMOOTH_PARAMS["waldo_kitchen"]="0.4,5,0.1"

# ========== Report setup ==========
REPORT_DIR="${OUTPUT_DIR}/reports_fastvggt_pca${n_components}"
mkdir -p "$REPORT_DIR"
REPORT_FILE="${REPORT_DIR}/reconstruct_report.txt"

echo "Report will be saved to: $REPORT_FILE"

set -e

# ========== Helper functions ==========
get_now() { date +%s.%N; }
calc_duration() { awk -v s="$1" -v e="$2" 'BEGIN {printf "%.3f", e - s}'; }

echo "=================================================================="
echo "[FastVGGT CLIP Reconstruct] Batch Processing for ${#DATASET_NAMES[@]} scenes"
echo "  Source:     $DATA_SOURCE_DIR"
echo "  Output:     $OUTPUT_DIR"
echo "  Max frames: ${MAX_FRAMES:-all}"
echo "=================================================================="

# ==================================================================
# [0/6] Prepare output directories and generate train_list.txt
# ==================================================================
echo ""
echo "[0/6] Preparing output directories and generating train lists..."

for scene in "${DATASET_NAMES[@]}"; do
    scene_out="$OUTPUT_DIR/$scene"
    mkdir -p "$scene_out"

    # Copy test_list.txt for potential later evaluation
    cp "$DATA_SOURCE_DIR/$scene/test_list.txt" "$scene_out/" 2>/dev/null || true

    # Symlink label directory for evaluation
    if [ -d "$DATA_SOURCE_DIR/$scene/label" ] && [ ! -e "$scene_out/label" ]; then
        ln -s "$DATA_SOURCE_DIR/$scene/label" "$scene_out/label"
    fi

    # Generate train_list.txt: all images minus test images
    python3 -c "
import os, sys
src_dir, test_file, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
test_stems = set()
if os.path.exists(test_file):
    with open(test_file) as f:
        for line in f:
            s = line.strip()
            if s:
                test_stems.add(os.path.splitext(s)[0])
img_dir = os.path.join(src_dir, 'images')
exts = {'.jpg', '.jpeg', '.png'}
all_imgs = sorted(n for n in os.listdir(img_dir) if os.path.splitext(n)[1].lower() in exts)
train_imgs = [n for n in all_imgs if os.path.splitext(n)[0] not in test_stems]
with open(out_file, 'w') as f:
    f.writelines(n + '\n' for n in train_imgs)
print(f'  {os.path.basename(src_dir)}: {len(train_imgs)} train images ({len(all_imgs)} total - {len(test_stems)} test)')
" "$DATA_SOURCE_DIR/$scene" "$DATA_SOURCE_DIR/$scene/test_list.txt" "$scene_out/train_list.txt"
done

# Build path arrays
ALL_SOURCE_PATHS=()
ALL_OUTPUT_PATHS=()
for scene in "${DATASET_NAMES[@]}"; do
    ALL_SOURCE_PATHS+=("$DATA_SOURCE_DIR/$scene")
    ALL_OUTPUT_PATHS+=("$OUTPUT_DIR/$scene")
done

# ==================================================================
# [1/6] FastVGGT Inference
# ==================================================================
echo ""
echo "[1/6] Running FastVGGT inference for ALL scenes (model loaded once)..."
MAX_FRAMES_ARGS=""
if [ -n "$MAX_FRAMES" ] && [ "$MAX_FRAMES" -gt 0 ] 2>/dev/null; then
    MAX_FRAMES_ARGS="--max_frames $MAX_FRAMES"
fi
start_inf_all=$(get_now)
python run_inference_fastvggt.py \
    --dataset_path "${ALL_SOURCE_PATHS[@]}" \
    --image_source exclude_test \
    --output_root "$OUTPUT_DIR" \
    $MAX_FRAMES_ARGS
end_inf_all=$(get_now)
dur_inf_all=$(calc_duration "$start_inf_all" "$end_inf_all")
echo "All FastVGGT inference done in ${dur_inf_all}s"

# Regenerate train_list.txt to match actually processed frames
echo "Updating train_list.txt to match processed frames..."
for scene in "${DATASET_NAMES[@]}"; do
    rgb_out="$OUTPUT_DIR/$scene/vggt_results/rgb"
    train_list="$OUTPUT_DIR/$scene/train_list.txt"
    if [ -d "$rgb_out" ]; then
        ls "$rgb_out" | sort > "$train_list"
        echo "  $scene: $(wc -l < "$train_list") frames in train_list.txt"
    fi
done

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
# [2/6] CLIP Feature Extraction
# ==================================================================
echo ""
echo "[2/6] Extracting CLIP features for ALL scenes (model loaded once)..."
start_clip_all=$(get_now)
python clip_lifting/compute_obj_feature.py --dataset_path "${ALL_OUTPUT_PATHS[@]}"
end_clip_all=$(get_now)
dur_clip_all=$(calc_duration "$start_clip_all" "$end_clip_all")
echo "All CLIP feature extraction done in ${dur_clip_all}s"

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
# [3/6] ~ [6/6] Per-scene: PCA Encode + Project + Mesh + Smooth
# ==================================================================
declare -A ENCODE_TIMES PROJECT_TIMES MESH_TIMES SMOOTH_TIMES

for scene in "${DATASET_NAMES[@]}"; do
    dataset_path="$OUTPUT_DIR/$scene"

    echo ""
    echo "##################################################################"
    echo "Processing: $scene (steps 3-6)"
    echo "  Path: $dataset_path"
    echo "##################################################################"

    # ============ [3/6] PCA Encode ============
    echo "[3/6] PCA encoding CLIP features..."
    start_step=$(get_now)
    python clip_lifting/pca_encoder_obj.py --dataset_path "$dataset_path" --n_components "$n_components"
    ENCODE_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    # ============ [4/6] Feature Projection ============
    echo "[4/6] Projecting features to dense feature maps..."
    start_step=$(get_now)
    python clip_lifting/feature_projection.py --dataset_path "$dataset_path" --pca_flag --n_components "$n_components"
    PROJECT_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    # ============ [5/6] Extract Mesh ============
    echo "[5/6] Extracting mesh (feature mode)..."
    start_step=$(get_now)
    python extract_mesh_mode.py --dataset_path "$dataset_path" --mode feature --n_components "$n_components"
    MESH_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    # ============ [6/6] Smooth Mesh Feature ============
    smooth_cfg="${SMOOTH_PARAMS[$scene]}"
    start_step=$(get_now)
    if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
        echo "[6/6] Skipping smooth for $scene"
        SMOOTH_TIMES[$scene]="0.000"
    else
        IFS=',' read -r s_lam s_iter s_sigma <<< "$smooth_cfg"
        echo "[6/6] Smoothing mesh features (lam=$s_lam, iterations=$s_iter, sigma=$s_sigma)..."
        python clip_lifting/smooth_mesh_feature.py \
            --dataset_path "$dataset_path" \
            --n_components "$n_components" \
            --mode bilateral \
            --lam "$s_lam" \
            --iterations "$s_iter" \
            --sigma "$s_sigma" \
            --suffix "_uniform"
    fi
    SMOOTH_TIMES[$scene]=$(calc_duration "$start_step" "$(get_now)")

    echo "Finished $scene steps 3-6"
done

# ==================================================================
# Time aggregation
# ==================================================================
declare -A TIME_LOGS
for scene in "${DATASET_NAMES[@]}"; do
    t1="${INF_TIMES[$scene]}"
    t2="${CLIP_TIMES[$scene]}"
    t3="${ENCODE_TIMES[$scene]}"
    t4="${PROJECT_TIMES[$scene]}"
    t5="${MESH_TIMES[$scene]}"
    t6="${SMOOTH_TIMES[$scene]}"

    if [[ "$t1" != "N/A" && "$t2" != "N/A" ]]; then
        t_tot=$(awk "BEGIN {printf \"%.3f\", $t1 + $t2 + $t3 + $t4 + $t5 + $t6}")
    else
        t_tot="N/A"
    fi

    TIME_LOGS[$scene]="$t1,$t2,$t3,$t4,$t5,$t6,$t_tot"
done

# ==================================================================
# Report
# ==================================================================
{
    echo ""
    echo "##################################################################"
    echo "FASTVGGT CLIP RECONSTRUCT REPORT (PCA n_components=$n_components)"
    echo "##################################################################"
    echo ""
    echo "Data source:  $DATA_SOURCE_DIR"
    echo "Output dir:   $OUTPUT_DIR"
    echo "Max frames:   ${MAX_FRAMES:-all}"
    echo ""
    echo "Smooth hyperparameters per scene:"
    for scene in "${DATASET_NAMES[@]}"; do
        smooth_cfg="${SMOOTH_PARAMS[$scene]}"
        if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
            echo "  $scene: (skipped)"
        else
            IFS=',' read -r s_lam s_iter s_sigma <<< "$smooth_cfg"
            echo "  $scene: lam=$s_lam, iterations=$s_iter, sigma=$s_sigma"
        fi
    done
    echo ""
    echo "Execution Time (seconds)"
    echo "---------------------------------------------------------------------------------------------------------------------------"
    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "Dataset" "Inference" "CLIP Feat" "Encode" "Project" "Mesh" "Smooth" "TOTAL"
    echo "---------------------------------------------------------------------------------------------------------------------------"

    sum_t1=0; sum_t2=0; sum_t3=0; sum_t4=0; sum_t5=0; sum_t6=0; sum_tot=0
    num_datasets=${#DATASET_NAMES[@]}

    for scene in "${DATASET_NAMES[@]}"; do
        IFS=',' read -r t1 t2 t3 t4 t5 t6 t_tot <<< "${TIME_LOGS[$scene]}"

        smooth_cfg="${SMOOTH_PARAMS[$scene]}"
        if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
            t6_display="skip"
        else
            t6_display="$t6"
        fi

        printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
            "$scene" "$t1" "$t2" "$t3" "$t4" "$t5" "$t6_display" "$t_tot"

        [[ "$t1" == "N/A" ]] && t1=0
        [[ "$t2" == "N/A" ]] && t2=0
        [[ "$t_tot" == "N/A" ]] && t_tot=0
        sum_t1=$(awk "BEGIN {print $sum_t1 + $t1}")
        sum_t2=$(awk "BEGIN {print $sum_t2 + $t2}")
        sum_t3=$(awk "BEGIN {print $sum_t3 + $t3}")
        sum_t4=$(awk "BEGIN {print $sum_t4 + $t4}")
        sum_t5=$(awk "BEGIN {print $sum_t5 + $t5}")
        sum_t6=$(awk "BEGIN {print $sum_t6 + $t6}")
        sum_tot=$(awk "BEGIN {print $sum_tot + $t_tot}")
    done

    echo "---------------------------------------------------------------------------------------------------------------------------"

    if [ "$num_datasets" -gt 0 ]; then
        avg_t1=$(awk "BEGIN {printf \"%.3f\", $sum_t1 / $num_datasets}")
        avg_t2=$(awk "BEGIN {printf \"%.3f\", $sum_t2 / $num_datasets}")
        avg_t3=$(awk "BEGIN {printf \"%.3f\", $sum_t3 / $num_datasets}")
        avg_t4=$(awk "BEGIN {printf \"%.3f\", $sum_t4 / $num_datasets}")
        avg_t5=$(awk "BEGIN {printf \"%.3f\", $sum_t5 / $num_datasets}")
        avg_t6=$(awk "BEGIN {printf \"%.3f\", $sum_t6 / $num_datasets}")
        avg_tot=$(awk "BEGIN {printf \"%.3f\", $sum_tot / $num_datasets}")
    else
        avg_t1="N/A"; avg_t2="N/A"; avg_t3="N/A"; avg_t4="N/A"
        avg_t5="N/A"; avg_t6="N/A"; avg_tot="N/A"
    fi

    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "AVERAGE" "$avg_t1" "$avg_t2" "$avg_t3" "$avg_t4" "$avg_t5" "$avg_t6" "$avg_tot"
    echo "---------------------------------------------------------------------------------------------------------------------------"

    echo ""
    echo "Batch overhead:"
    echo "  FastVGGT total wall time (all scenes): ${dur_inf_all}s"
    echo "  CLIP total wall time (all scenes):     ${dur_clip_all}s"
} | tee "$REPORT_FILE"

echo ""
echo "Done."
echo "Report saved to: $REPORT_FILE"
