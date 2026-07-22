#!/bin/bash

# ========== 添加项目根目录到 PYTHONPATH ==========
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH}:${PROJECT_ROOT}"
cd "$PROJECT_ROOT"

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$PROJECT_ROOT/data/lerf_ovs}"
DATASET_NAMES=("figurines" "ramen" "teatime" "waldo_kitchen")
# BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$PROJECT_ROOT/data/ours}"
# DATASET_NAMES=(${DATASET_NAMES:-desktop})

# BASE_OUTPUT_DIR="$HOME/Lingzhen/vggt/data/3D_OVS"
# DATASET_NAMES=("bed" "bench" "lawn" "table" "office_desk")

n_components=48

# ========== 每个场景的 smooth 超参数 ==========
# 格式: "lam,iterations,sigma"    
declare -A SMOOTH_PARAMS
SMOOTH_PARAMS["figurines"]="0.7,4,0.1"
SMOOTH_PARAMS["ramen"]="0,0,0"
SMOOTH_PARAMS["teatime"]="0.35,3,0.1"
SMOOTH_PARAMS["waldo_kitchen"]="0.4,5,0.1"

# SMOOTH_PARAMS["bed"]="0,0,0"
# SMOOTH_PARAMS["bench"]="0,0,0"
# SMOOTH_PARAMS["lawn"]="0,0,0"
# SMOOTH_PARAMS["table"]="0,0,0"
# SMOOTH_PARAMS["office_desk"]="0,0,0"

REPORT_DIR="${BASE_OUTPUT_DIR}/reports_clip1/reports_pca_${n_components}"
mkdir -p "$REPORT_DIR"
REPORT_FILE="${REPORT_DIR}/reconstruct_report.txt"

echo "📂 Report will be saved to: $REPORT_FILE"

set -e

declare -A TIME_LOGS

get_now() {
    date +%s.%N
}

calc_duration() {
    local start=$1
    local end=$2
    awk -v s="$start" -v e="$end" 'BEGIN {printf "%.3f", e - s}'
}

# 构造所有场景路径
ALL_DATASET_PATHS=()
for folder_name in "${DATASET_NAMES[@]}"; do
    ALL_DATASET_PATHS+=("${BASE_OUTPUT_DIR}/${folder_name}")
done

echo "=================================================================="
echo "🚀 [CLIP Reconstruct] Batch Processing for ${#DATASET_NAMES[@]} datasets"
echo "=================================================================="

# ==================================================================
# [1/6] VGGT Inference — 所有场景一次性推理，模型只加载一次
# ==================================================================
echo ""
echo "[1/6] Running VGGT inference for ALL datasets (model loaded once)..."
start_inf_all=$(get_now)
python run_inference.py --dataset_path "${ALL_DATASET_PATHS[@]}"
end_inf_all=$(get_now)
dur_inf_all=$(calc_duration "$start_inf_all" "$end_inf_all")
echo "✅ All VGGT inference done in ${dur_inf_all}s"

# 读取每个场景的推理时间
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
# [2/6] CLIP Feature Extraction — 所有场景一次性处理，模型只加载一次
# ==================================================================
echo ""
echo "[2/6] Extracting CLIP features for ALL datasets (model loaded once)..."
start_clip_all=$(get_now)
python clip_lifting/compute_obj_feature.py --dataset_path "${ALL_DATASET_PATHS[@]}"
# python compute_feature_openclip.py --dataset_path "${ALL_DATASET_PATHS[@]}"
end_clip_all=$(get_now)
dur_clip_all=$(calc_duration "$start_clip_all" "$end_clip_all")
echo "✅ All CLIP feature extraction done in ${dur_clip_all}s"

# 读取每个场景的提取时间
declare -A CLIP_TIMES
for folder_name in "${DATASET_NAMES[@]}"; do
    json_file="${BASE_OUTPUT_DIR}/${folder_name}/clip/extract_time.json"
    if [ -f "$json_file" ]; then
        CLIP_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['extract_time']:.3f}\")")
        # CLIP_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$json_file')); print(f\"{d['extract_time_seconds']:.3f}\")")
    else
        CLIP_TIMES[$folder_name]="N/A"
    fi
done

# ==================================================================
# [3/6] ~ [6/6] 逐场景：Encode + Project + Mesh + Smooth
# ==================================================================
declare -A ENCODE_TIMES
declare -A PROJECT_TIMES
declare -A TSDF_TIMES
declare -A FEAT_FUS_TIMES
declare -A SMOOTH_TIMES

for folder_name in "${DATASET_NAMES[@]}"; do

    dataset_path="${BASE_OUTPUT_DIR}/${folder_name}"

    echo ""
    echo "##################################################################"
    echo "👉 Processing Dataset: $folder_name (steps 3-6)"
    echo "   Path: $dataset_path"
    echo "##################################################################"

    # ============ [3/6] PCA Encode ============
    echo "[3/6] PCA encoding CLIP features..."
    start_encode=$(get_now)
    python clip_lifting/pca_encoder_obj.py --dataset_path "$dataset_path" --n_components "$n_components"
    end_encode=$(get_now)
    dur_encode=$(calc_duration "$start_encode" "$end_encode")
    ENCODE_TIMES[$folder_name]=$dur_encode

    # ============ [4/6] Feature Projection ============
    echo "[4/6] Projecting features to 3D points..."
    start_project=$(get_now)
    python clip_lifting/feature_projection.py --dataset_path "$dataset_path" --pca_flag --n_components "$n_components"
    end_project=$(get_now)
    dur_project=$(calc_duration "$start_project" "$end_project")
    PROJECT_TIMES[$folder_name]=$dur_project

    # ============ [5/6] Extract Mesh ============
    echo "[5/6] Extracting mesh (feature mode)..."
    python extract_mesh_mode.py --dataset_path "$dataset_path" --mode feature --n_components "$n_components"

    mesh_time_json="${dataset_path}/mesh/extract_mesh_time.json"
    if [ -f "$mesh_time_json" ]; then
        TSDF_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$mesh_time_json')); print(f\"{d['tsdf_fusion_time']:.3f}\")")
        FEAT_FUS_TIMES[$folder_name]=$(python3 -c "import json; d=json.load(open('$mesh_time_json')); print(f\"{d['feature_fusion_time']:.3f}\")")
    else
        TSDF_TIMES[$folder_name]="N/A"
        FEAT_FUS_TIMES[$folder_name]="N/A"
    fi

    # ============ [6/6] Smooth Mesh Feature ============
    smooth_cfg="${SMOOTH_PARAMS[$folder_name]}"
    start_smooth=$(get_now)
    if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
        echo "[6/6] Skipping smooth for $folder_name"
        SMOOTH_TIMES[$folder_name]="0.000"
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
            --suffix  "_uniform"
    fi
    end_smooth=$(get_now)
    dur_smooth=$(calc_duration "$start_smooth" "$end_smooth")
    SMOOTH_TIMES[$folder_name]=$dur_smooth
    

    echo "✅ Finished $folder_name steps 3-6"
done

# ==================================================================
# 汇总每个场景的时间
# ==================================================================
for folder_name in "${DATASET_NAMES[@]}"; do
    t_inf="${INF_TIMES[$folder_name]}"
    t_tsdf="${TSDF_TIMES[$folder_name]}"
    t_clip="${CLIP_TIMES[$folder_name]}"
    # PCA compression = PCA encode + feature projection
    t_pca=$(awk "BEGIN {printf \"%.3f\", ${ENCODE_TIMES[$folder_name]} + ${PROJECT_TIMES[$folder_name]}}")
    t_feat="${FEAT_FUS_TIMES[$folder_name]}"
    t_smooth="${SMOOTH_TIMES[$folder_name]}"

    # 计算总时间
    if [[ "$t_inf" != "N/A" && "$t_clip" != "N/A" && "$t_tsdf" != "N/A" && "$t_feat" != "N/A" ]]; then
        t_tot=$(awk "BEGIN {printf \"%.3f\", $t_inf + $t_tsdf + $t_clip + $t_pca + $t_feat + $t_smooth}")
    else
        t_tot="N/A"
    fi

    TIME_LOGS[$folder_name]="$t_inf,$t_tsdf,$t_clip,$t_pca,$t_feat,$t_smooth,$t_tot"
done

# ==================================================================
# 报告生成
# ==================================================================
{
    echo ""
    echo "##################################################################"
    echo "📊 CLIP RECONSTRUCT REPORT (PCA n_components=$n_components)"
    echo "##################################################################"
    echo ""
    echo "Smooth hyperparameters per scene:"
    for folder_name in "${DATASET_NAMES[@]}"; do
        smooth_cfg="${SMOOTH_PARAMS[$folder_name]}"
        if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
            echo "  $folder_name: (skipped)"
        else
            IFS=',' read -r s_lam s_iter s_sigma <<< "$smooth_cfg"
            echo "  $folder_name: lam=$s_lam, iterations=$s_iter, sigma=$s_sigma"
        fi
    done
    echo ""
    echo "Execution Time (seconds)"
    echo "------------------------------------------------------------------------------------------------------------------------------"
    printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
        "Dataset" "VGGT Infer" "TSDF Fus" "CLIP Feat" "PCA Comp" "Feat Fus" "Smooth" "TOTAL"
    echo "------------------------------------------------------------------------------------------------------------------------------"

    sum_t1=0; sum_t2=0; sum_t3=0; sum_t4=0; sum_t5=0; sum_t6=0; sum_tot=0
    num_datasets=${#DATASET_NAMES[@]}

    for folder_name in "${DATASET_NAMES[@]}"; do
        IFS=',' read -r t_inf t_tsdf t_clip t_pca t_feat t_smooth t_tot <<< "${TIME_LOGS[$folder_name]}"

        # 显示时标注 skip
        smooth_cfg="${SMOOTH_PARAMS[$folder_name]}"
        if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
            t_smooth_display="skip"
        else
            t_smooth_display="$t_smooth"
        fi

        printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
            "$folder_name" "$t_inf" "$t_tsdf" "$t_clip" "$t_pca" "$t_feat" "$t_smooth_display" "$t_tot"

        [[ "$t_inf" == "N/A" ]] && t_inf=0
        [[ "$t_tsdf" == "N/A" ]] && t_tsdf=0
        [[ "$t_clip" == "N/A" ]] && t_clip=0
        [[ "$t_tot" == "N/A" ]] && t_tot=0
        sum_t1=$(awk "BEGIN {print $sum_t1 + $t_inf}")
        sum_t2=$(awk "BEGIN {print $sum_t2 + $t_tsdf}")
        sum_t3=$(awk "BEGIN {print $sum_t3 + $t_clip}")
        sum_t4=$(awk "BEGIN {print $sum_t4 + $t_pca}")
        sum_t5=$(awk "BEGIN {print $sum_t5 + $t_feat}")
        sum_t6=$(awk "BEGIN {print $sum_t6 + $t_smooth}")
        sum_tot=$(awk "BEGIN {print $sum_tot + $t_tot}")
    done

    echo "------------------------------------------------------------------------------------------------------------------------------"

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
    echo "------------------------------------------------------------------------------------------------------------------------------"

    echo ""
    echo "Batch overhead:"
    echo "  VGGT total wall time (all datasets):  ${dur_inf_all}s"
    echo "  CLIP total wall time (all datasets):   ${dur_clip_all}s"
} | tee "$REPORT_FILE"

echo ""
echo "Done."
echo "📄 Report saved to: $REPORT_FILE"
