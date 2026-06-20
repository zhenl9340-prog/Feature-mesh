#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON_CMD=(${PYTHON_CMD:-python})

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$PROJECT_ROOT/data/lerf_ovs}"
DATASET_NAMES=(${DATASET_NAMES:-figurines ramen teatime waldo_kitchen})
# DATASET_NAMES=("ramen")

# BASE_OUTPUT_DIR="$HOME/Lingzhen/vggt/data/3D_OVS"
# DATASET_NAMES=("bed" "bench" "lawn" "table" "office_desk")

NAME_SUFFIX=""

if [ -z "$1" ]; then
    echo "Usage: $0 {rgb|sam|clip}"
    exit 1
fi

MODE=$1
n_components=48

if [ "$MODE" = "rgb" ]; then
    REPORT_DIR="${BASE_OUTPUT_DIR}/reports_rgb/reports"
elif [ "$MODE" = "sam" ]; then
    REPORT_DIR="${BASE_OUTPUT_DIR}/reports_sam/reports"
else
    REPORT_DIR="${BASE_OUTPUT_DIR}/reports_clip1/reports_pca_${n_components}"
fi

mkdir -p "$REPORT_DIR"
REPORT_FILE="${REPORT_DIR}/eval_report.txt"

echo "📂 Report will be saved to: $REPORT_FILE"

set -e

declare -A TIME_LOGS
declare -A IOU_LOGS
declare -A CLIP_MASK_THRESH
CLIP_MASK_THRESH["figurines"]="${MASK_THRESH_FIGURINES:-0.5}"
CLIP_MASK_THRESH["ramen"]="${MASK_THRESH_RAMEN:-0.6}"
CLIP_MASK_THRESH["teatime"]="${MASK_THRESH_TEATIME:-0.5}"
CLIP_MASK_THRESH["waldo_kitchen"]="${MASK_THRESH_WALDO_KITCHEN:-0.5}"
DEFAULT_CLIP_MASK_THRESH="${DEFAULT_CLIP_MASK_THRESH:-0.5}"

get_now() {
    date +%s.%N
}

calc_duration() {
    local start=$1
    local end=$2
    awk -v s="$start" -v e="$end" 'BEGIN {printf "%.3f", e - s}'
}

echo "=================================================================="
echo "🚀 [Eval] Batch Processing for ${#DATASET_NAMES[@]} datasets (mode=$MODE)"
echo "=================================================================="

for folder_name in "${DATASET_NAMES[@]}"; do

    dataset_path="${BASE_OUTPUT_DIR}/${folder_name}"

    echo ""
    echo "##################################################################"
    echo "👉 Processing Dataset: $folder_name"
    echo "   Path: $dataset_path"
    echo "##################################################################"

    start_total=$(get_now)
    # ============ [1/2] Render ============
    echo "[1/2] Rendering..."
    start_render=$(get_now)
    if [ "$MODE" = "rgb" ]; then
        :
    elif [ "$MODE" = "sam" ]; then
        "${PYTHON_CMD[@]}" sam_lifting/render_sam_mask.py --dataset_path "$dataset_path" --save_id_map --save_vis
    else
        "${PYTHON_CMD[@]}" clip_lifting/render_clip_feature.py --dataset_path "$dataset_path"  --n_components "$n_components" --vis 
    fi
    end_render=$(get_now)
    dur_render=$(calc_duration "$start_render" "$end_render")

    # ============ [2/2] Evaluate ============
    echo "[2/2] Evaluating..."
    start_eval=$(get_now)
    if [ "$MODE" = "rgb" ]; then
        eval_output=""
    elif [ "$MODE" = "sam" ]; then
        eval_output=$("${PYTHON_CMD[@]}" eval/evaluate_sam_mask.py --dataset_path "$dataset_path")
        echo "$eval_output"
    else
        mask_thresh="${CLIP_MASK_THRESH[$folder_name]:-$DEFAULT_CLIP_MASK_THRESH}"
        echo "Using mask_thresh=$mask_thresh for $folder_name"
        eval_output=$("${PYTHON_CMD[@]}" eval/evaluate_clip_feature.py \
            --dataset_name "${folder_name}" \
            --feat_dir "${BASE_OUTPUT_DIR}/${folder_name}/clip/render_clip_dim${n_components}/features" \
            --output_dir "${BASE_OUTPUT_DIR}/eval_result_clip2" \
            --label_folder "${BASE_OUTPUT_DIR}/${folder_name}/clip/gt_clip" \
            --pca_model_path "${BASE_OUTPUT_DIR}/${folder_name}/clip/pca_model_dim${n_components}.pkl" \
            --mask_thresh "$mask_thresh" \
            --rgb_dir "${BASE_OUTPUT_DIR}/${folder_name}/vggt_results/rgb" \
            --heatmap_alpha 0.5)

            # eval_output=$(python eval/eval_openclip.py \
            # --dataset_name "${folder_name}" \
            # --feat_dir "${BASE_OUTPUT_DIR}/${folder_name}/clip/render_clip_dim${n_components}/features" \
            # --output_dir "${BASE_OUTPUT_DIR}/eval_result_openclip" \
            # --label_folder "${BASE_OUTPUT_DIR}/${folder_name}/clip/gt_clip" \
            # --pca_model_path "${BASE_OUTPUT_DIR}/${folder_name}/clip/pca_model_dim${n_components}.pkl" \
            # --mask_thresh 0.45\
            # --rgb_dir "${BASE_OUTPUT_DIR}/${folder_name}/vggt_results/rgb" \
            # --heatmap_alpha 0.5)
        echo "$eval_output"
    fi
    end_eval=$(get_now)
    dur_eval=$(calc_duration "$start_eval" "$end_eval")

    # --- 总时间 ---
    end_total=$(get_now)
    dur_total=$(calc_duration "$start_total" "$end_total")

    TIME_LOGS[$folder_name]="$dur_render,$dur_eval,$dur_total"

    # --- 收集 mIoU ---
     if [ "$MODE" = "sam" ] || [ "$MODE" = "clip" ]; then
        miou_val=$(echo "$eval_output" | grep "Overall mIoU:" | awk '{print $NF}')
        if [ -z "$miou_val" ]; then
            miou_val="N/A"
        fi
    else
        miou_val="N/A"
    fi
    IOU_LOGS[$folder_name]=$miou_val

    echo "✅ Finished $folder_name in ${dur_total}s. mIoU: $miou_val"
done

# ==================================================================
# 计算 Overall mIoU
# ==================================================================
total_miou=0
valid_count=0

for folder_name in "${DATASET_NAMES[@]}"; do
    val="${IOU_LOGS[$folder_name]}"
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
# 报告生成
# ==================================================================
{
    echo ""
    echo "##################################################################"
    echo "📊 EVAL REPORT (mode=$MODE)"
    echo "##################################################################"

    # --- 表格 1: 运行时间 ---
    echo ""
    echo "Table 1: Execution Time (seconds)"
    echo "--------------------------------------------------------------"
    printf "%-20s | %-10s | %-10s | %-10s\n" \
        "Dataset" "Render" "Eval" "TOTAL"
    echo "--------------------------------------------------------------"

    sum_t1=0; sum_t2=0; sum_tot=0
    num_datasets=${#DATASET_NAMES[@]}

    for folder_name in "${DATASET_NAMES[@]}"; do
        IFS=',' read -r t1 t2 t_tot <<< "${TIME_LOGS[$folder_name]}"

        printf "%-20s | %-10s | %-10s | %-10s\n" \
            "$folder_name" "$t1" "$t2" "$t_tot"

        sum_t1=$(awk "BEGIN {print $sum_t1 + $t1}")
        sum_t2=$(awk "BEGIN {print $sum_t2 + $t2}")
        sum_tot=$(awk "BEGIN {print $sum_tot + $t_tot}")
    done

    echo "--------------------------------------------------------------"

    if [ "$num_datasets" -gt 0 ]; then
        avg_t1=$(awk "BEGIN {printf \"%.3f\", $sum_t1 / $num_datasets}")
        avg_t2=$(awk "BEGIN {printf \"%.3f\", $sum_t2 / $num_datasets}")
        avg_tot=$(awk "BEGIN {printf \"%.3f\", $sum_tot / $num_datasets}")
    else
        avg_t1="N/A"; avg_t2="N/A"; avg_tot="N/A"
    fi

    printf "%-20s | %-10s | %-10s | %-10s\n" \
        "AVERAGE" "$avg_t1" "$avg_t2" "$avg_tot"
    echo "--------------------------------------------------------------"

    # --- 表格 2: mIoU ---
    echo ""
    echo "Table 2: Performance Comparison (mIoU)"
    echo "----------------------------------------"
    printf "%-20s | %-10s\n" "Dataset" "mIoU"
    echo "----------------------------------------"

    for folder_name in "${DATASET_NAMES[@]}"; do
        val="${IOU_LOGS[$folder_name]}"
        printf "%-20s | %-10s\n" "$folder_name" "$val"
    done
    echo "----------------------------------------"
    printf "%-20s | %-10s\n" "OVERALL AVERAGE" "$avg_miou"
    echo "----------------------------------------"
} | tee "$REPORT_FILE"

echo ""
echo "Done."
echo "📄 Report saved to: $REPORT_FILE"
