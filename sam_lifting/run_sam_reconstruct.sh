#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/submodules/Tracking-Anything-with-DEVA:$PROJECT_ROOT/submodules/Tracking-Anything-with-DEVA/Grounded-Segment-Anything/segment_anything:${PYTHONPATH}"

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$PROJECT_ROOT/data/lerf_ovs}"

# NOTE: 以下两行赋值，第二行会覆盖第一行，请只保留需要的那一行
DATASET_NAMES=(${DATASET_NAMES:-figurines ramen teatime waldo_kitchen})
# DATASET_NAMES=("figurines")
# DATASET_NAMES=("bed" "bench" "lawn" "table")

NAME_SUFFIX=""

REPORT_DIR="${BASE_OUTPUT_DIR}/reports_sam/reports"
mkdir -p "$REPORT_DIR"
REPORT_FILE="${REPORT_DIR}/batch_report.txt"

echo "📂 Report will be saved to directory: $REPORT_DIR"

set -e

declare -A TIME_LOGS

get_now() {
    date +%s.%N
}

calc_duration() {
    local start=$1
    local end=$2
    # 🌟 修复: 加上 LC_ALL=C 防止不同语言环境下小数点解析报错
    LC_ALL=C awk -v s="$start" -v e="$end" 'BEGIN {printf "%.3f", e - s}'
}

print_header() {
    echo "=================================================================="
    echo "🚀 Starting Batch Processing for ${#DATASET_NAMES[@]} datasets"
    echo "=================================================================="
}
print_header

# 构造 ALL_DATASET_PATHS 数组
ALL_DATASET_PATHS=()
for name in "${DATASET_NAMES[@]}"; do
    ALL_DATASET_PATHS+=("${BASE_OUTPUT_DIR}/${name}")
done

# ==================================================================
# [1/4] VGGT Inference
# ==================================================================
echo ""
echo "[1/4] Running VGGT inference for ALL datasets (model loaded once)..."
start_inf_all=$(get_now)
# ⚠️ 注意: 如果这里注释掉了，且没有旧的 json 文件，t1 就会是 N/A
# python run_inference.py --dataset_path "${ALL_DATASET_PATHS[@]}"
end_inf_all=$(get_now)
dur_inf_all=$(calc_duration "$start_inf_all" "$end_inf_all")
echo "✅ All VGGT inference done in ${dur_inf_all}s"

declare -A INF_TIMES
for folder_name in "${DATASET_NAMES[@]}"; do
    json_file="${BASE_OUTPUT_DIR}/${folder_name}/vggt_results/inference_time.json"
    if [ -f "$json_file" ]; then
        INF_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['inference_time']:.3f}\")")
    else
        INF_TIMES[$folder_name]="N/A"
    fi
done

# ==================================================================
# [2/4] Extracting and tracking SAM
# ==================================================================
echo ""
echo "[2/4] Extracting SAM masks for ALL datasets (model loaded once)..."
start_sam_all=$(get_now)

cd submodules/Tracking-Anything-with-DEVA

python demo/batch_process_lerf.py \
        --dataset_paths "${ALL_DATASET_PATHS[@]}" \
        --chunk_size 4 \
        --amp \
        --temporal_setting semionline \
        --size 480 \
        --output "example/batch_output" \
        --suppress_small_objects \
        --SAM_PRED_IOU_THRESHOLD 0.7
cd ../..

end_sam_all=$(get_now)
dur_sam_all=$(calc_duration "$start_sam_all" "$end_sam_all")
echo "✅ All SAM masks extraction done in ${dur_sam_all}s"

declare -A SAM_TIMES
for folder_name in "${DATASET_NAMES[@]}"; do
    json_file="${BASE_OUTPUT_DIR}/${folder_name}/sam/extract_time.json"
    if [ -f "$json_file" ]; then
        SAM_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['extract_time']:.3f}\")")
    else
        SAM_TIMES[$folder_name]="N/A"
    fi
done

declare -A CONVERT_TIMES
declare -A MESH_TIMES

for folder_name in "${DATASET_NAMES[@]}"; do
    dataset_path="${BASE_OUTPUT_DIR}/${folder_name}"
    
    echo ""
    echo "##################################################################"
    echo "👉 Processing Dataset: $folder_name (steps 3-4)"
    echo "   Path: $dataset_path"
    echo "##################################################################"

    # ============ [3/4] Convert Attributes ============
    echo "[3/4] Converting attributes..."
    start_convert=$(get_now)
    python sam_lifting/convert_ids_to_onehot.py --dataset_path "$dataset_path"
    end_convert=$(get_now)
    CONVERT_TIMES[$folder_name]=$(calc_duration "$start_convert" "$end_convert")

    # ============ [4/4] Extract Mesh ============
    echo "[4/4] Extracting meshes..."
    start_extract=$(get_now)
    python extract_mesh_mode.py --dataset_path "$dataset_path" --mode mask
    end_extract=$(get_now)
    MESH_TIMES[$folder_name]=$(calc_duration "$start_extract" "$end_extract")

    echo "✅ Finished $folder_name steps 3-4"
done

# 汇总时间
for folder_name in "${DATASET_NAMES[@]}"; do
    t1="${INF_TIMES[$folder_name]}"
    t2="${SAM_TIMES[$folder_name]}"
    t3="${CONVERT_TIMES[$folder_name]}"
    t4="${MESH_TIMES[$folder_name]}"

    # 🌟 修复: 只有当四个时间都有值时，才计算 t_tot
    if [[ "$t1" != "N/A" && "$t2" != "N/A" && "$t3" != "N/A" && "$t4" != "N/A" ]]; then
        t_tot=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $t1 + $t2 + $t3 + $t4}")
    else
        t_tot="N/A"
    fi
    TIME_LOGS[$folder_name]="$t1,$t2,$t3,$t4,$t_tot"
done

# ==================================================================
# 最终报告生成
# ==================================================================
{
    echo ""
    echo "##################################################################"
    echo "📊 FINAL BATCH REPORT"
    echo "##################################################################"
    echo ""
    echo "Table 1: Execution Time (seconds)"
    echo "------------------------------------------------------------------------------------------------------------"
    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "Dataset" "Inference" "Process" "Convert" "Mesh" "TOTAL"
    echo "------------------------------------------------------------------------------------------------------------"

    sum_t1=0; sum_t2=0; sum_t3=0; sum_t4=0; sum_tot=0
    valid_count=0

    for folder_name in "${DATASET_NAMES[@]}"; do
        IFS=',' read -r t1 t2 t3 t4 t_tot <<< "${TIME_LOGS[$folder_name]}"
        printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
            "$folder_name" "$t1" "$t2" "$t3" "$t4" "$t_tot"

        # 🌟 修复: 只有当总时间不是 N/A 时才加入平均值计算
        if [[ "$t_tot" != "N/A" ]]; then
            sum_t1=$(LC_ALL=C awk "BEGIN {print $sum_t1 + $t1}")
            sum_t2=$(LC_ALL=C awk "BEGIN {print $sum_t2 + $t2}")
            sum_t3=$(LC_ALL=C awk "BEGIN {print $sum_t3 + $t3}")
            sum_t4=$(LC_ALL=C awk "BEGIN {print $sum_t4 + $t4}")
            sum_tot=$(LC_ALL=C awk "BEGIN {print $sum_tot + $t_tot}")
            valid_count=$((valid_count + 1))
        fi
    done

    echo "------------------------------------------------------------------------------------------------------------"

    # 🌟 修复: 确保 valid_count 大于 0 才能除，否则输出 N/A
    if [ "$valid_count" -gt 0 ]; then
        avg_t1=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $sum_t1 / $valid_count}")
        avg_t2=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $sum_t2 / $valid_count}")
        avg_t3=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $sum_t3 / $valid_count}")
        avg_t4=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $sum_t4 / $valid_count}")
        avg_tot=$(LC_ALL=C awk "BEGIN {printf \"%.3f\", $sum_tot / $valid_count}")
    else
        avg_t1="N/A"; avg_t2="N/A"; avg_t3="N/A"; avg_t4="N/A"; avg_tot="N/A"
    fi

    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "AVERAGE" "$avg_t1" "$avg_t2" "$avg_t3" "$avg_t4" "$avg_tot"
    echo "------------------------------------------------------------------------------------------------------------"

} | tee "$REPORT_FILE"

echo "Done. Report saved to: $REPORT_FILE"
