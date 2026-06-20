#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$PROJECT_ROOT"

SOURCE_BASE="${SOURCE_BASE:-/home/rszhu/Lingzhen/vggt/data/lerf_ovs}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$PROJECT_ROOT/data/lerf_ovs_clip_compare/$RUN_ID}"
DATASET_NAMES=(${DATASET_NAMES:-figurines ramen teatime waldo_kitchen})
VARIANTS=(${VARIANTS:-vggt fastvggt})
N_COMPONENTS="${N_COMPONENTS:-48}"
FASTVGGT_EXTRA_ARGS=(${FASTVGGT_EXTRA_ARGS:-})
PYTHON_CMD_ENV="${PYTHON_CMD:-python}"
PYTHON_CMD=($PYTHON_CMD_ENV)

mkdir -p "$EXPERIMENT_ROOT"
MAIN_LOG="$EXPERIMENT_ROOT/run.log"
SUMMARY_REPORT="$EXPERIMENT_ROOT/clip_lifting_compare_report.md"
exec > >(tee -a "$MAIN_LOG") 2>&1

get_now() {
    date +%s.%N
}

calc_duration() {
    local start="$1"
    local end="$2"
    awk -v s="$start" -v e="$end" 'BEGIN {printf "%.3f", e - s}'
}

prepare_variant_tree() {
    local variant="$1"
    local variant_base="$EXPERIMENT_ROOT/$variant"
    mkdir -p "$variant_base"

    for scene in "${DATASET_NAMES[@]}"; do
        local src="$SOURCE_BASE/$scene"
        local dst="$variant_base/$scene"

        if [ ! -d "$src" ]; then
            echo "Missing source scene: $src" >&2
            exit 1
        fi

        mkdir -p "$dst/clip"
        ln -sfn "$src/images" "$dst/images"
        ln -sfn "$src/train_list.txt" "$dst/train_list.txt"
        ln -sfn "$src/test_list.txt" "$dst/test_list.txt"
        ln -sfn "$src/clip/gt_clip" "$dst/clip/gt_clip"
    done
}

dataset_paths_for_variant() {
    local variant="$1"
    local variant_base="$EXPERIMENT_ROOT/$variant"
    local paths=()
    for scene in "${DATASET_NAMES[@]}"; do
        paths+=("$variant_base/$scene")
    done
    printf '%s\n' "${paths[@]}"
}

read_json_time() {
    local path="$1"
    local key="$2"
    if [ -f "$path" ]; then
        "${PYTHON_CMD[@]}" -c "import json; d=json.load(open('$path')); print(f\"{float(d.get('$key', 0.0)):.3f}\")"
    else
        printf "N/A"
    fi
}

run_reconstruct_for_variant() {
    local variant="$1"
    local inference_script="$2"
    local variant_base="$EXPERIMENT_ROOT/$variant"
    local report_dir="$variant_base/reports_clip_compare/reports_pca_${N_COMPONENTS}"
    local report_file="$report_dir/reconstruct_report.txt"
    mkdir -p "$report_dir"

    mapfile -t dataset_paths < <(dataset_paths_for_variant "$variant")

    echo ""
    echo "=================================================================="
    echo "[CLIP lifting] Variant: $variant"
    echo "Experiment root: $variant_base"
    echo "=================================================================="

    local t0 t1 dur_inf_all dur_clip_all
    t0=$(get_now)
    if [ "$variant" = "fastvggt" ]; then
        "${PYTHON_CMD[@]}" "$PROJECT_ROOT/$inference_script" \
            --dataset_path "${dataset_paths[@]}" \
            --output_root "" \
            --image_source lists \
            "${FASTVGGT_EXTRA_ARGS[@]}"
    else
        "${PYTHON_CMD[@]}" "$PROJECT_ROOT/$inference_script" --dataset_path "${dataset_paths[@]}"
    fi
    t1=$(get_now)
    dur_inf_all=$(calc_duration "$t0" "$t1")

    t0=$(get_now)
    "${PYTHON_CMD[@]}" "$PROJECT_ROOT/clip_lifting/compute_obj_feature.py" --dataset_path "${dataset_paths[@]}"
    t1=$(get_now)
    dur_clip_all=$(calc_duration "$t0" "$t1")

    declare -A INF_TIMES CLIP_TIMES ENCODE_TIMES PROJECT_TIMES MESH_TIMES EVAL_MIOUS

    for scene in "${DATASET_NAMES[@]}"; do
        local dataset_path="$variant_base/$scene"
        echo ""
        echo "------------------------------------------------------------------"
        echo "Scene: $scene ($variant)"
        echo "------------------------------------------------------------------"

        INF_TIMES[$scene]="$(read_json_time "$dataset_path/vggt_results/inference_time.json" inference_time)"
        CLIP_TIMES[$scene]="$(read_json_time "$dataset_path/clip/extract_time.json" extract_time)"

        t0=$(get_now)
        "${PYTHON_CMD[@]}" "$PROJECT_ROOT/clip_lifting/pca_encoder_obj.py" \
            --dataset_path "$dataset_path" \
            --n_components "$N_COMPONENTS"
        t1=$(get_now)
        ENCODE_TIMES[$scene]="$(calc_duration "$t0" "$t1")"

        t0=$(get_now)
        "${PYTHON_CMD[@]}" "$PROJECT_ROOT/clip_lifting/feature_projection.py" \
            --dataset_path "$dataset_path" \
            --pca_flag \
            --n_components "$N_COMPONENTS"
        t1=$(get_now)
        PROJECT_TIMES[$scene]="$(calc_duration "$t0" "$t1")"

        t0=$(get_now)
        "${PYTHON_CMD[@]}" "$PROJECT_ROOT/extract_mesh_mode.py" \
            --dataset_path "$dataset_path" \
            --mode feature \
            --n_components "$N_COMPONENTS"
        t1=$(get_now)
        MESH_TIMES[$scene]="$(calc_duration "$t0" "$t1")"
    done

    {
        echo "CLIP RECONSTRUCT REPORT"
        echo "variant=$variant"
        echo "source_base=$SOURCE_BASE"
        echo "experiment_root=$variant_base"
        echo "n_components=$N_COMPONENTS"
        echo "smooth=skipped"
        echo "inference_script=$inference_script"
        echo "all_scene_inference_wall_time=$dur_inf_all"
        echo "all_scene_clip_wall_time=$dur_clip_all"
        echo ""
        printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
            "Dataset" "Inference" "CLIP Feat" "Encode" "Project" "Mesh" "TOTAL"
        echo "------------------------------------------------------------------------------------------------"
        for scene in "${DATASET_NAMES[@]}"; do
            local t_inf="${INF_TIMES[$scene]}"
            local t_clip="${CLIP_TIMES[$scene]}"
            local t_enc="${ENCODE_TIMES[$scene]}"
            local t_proj="${PROJECT_TIMES[$scene]}"
            local t_mesh="${MESH_TIMES[$scene]}"
            local total="N/A"
            if [[ "$t_inf" != "N/A" && "$t_clip" != "N/A" ]]; then
                total=$(awk "BEGIN {printf \"%.3f\", $t_inf + $t_clip + $t_enc + $t_proj + $t_mesh}")
            fi
            printf "%-20s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s\n" \
                "$scene" "$t_inf" "$t_clip" "$t_enc" "$t_proj" "$t_mesh" "$total"
        done
    } | tee "$report_file"

    PYTHON_CMD="$PYTHON_CMD_ENV" BASE_OUTPUT_DIR="$variant_base" DATASET_NAMES="${DATASET_NAMES[*]}" "$PROJECT_ROOT/run_eval.sh" clip

    for scene in "${DATASET_NAMES[@]}"; do
        local final_miou="$variant_base/eval_result_clip2/$scene/final_miou.txt"
        if [ -f "$final_miou" ]; then
            EVAL_MIOUS[$scene]="$(tail -n 1 "$final_miou" | awk '{print $NF}')"
        else
            EVAL_MIOUS[$scene]="N/A"
        fi
    done

    {
        echo ""
        echo "## $variant"
        echo ""
        echo "- Inference script: \`$inference_script\`"
        echo "- Variant root: \`$variant_base\`"
        echo "- Reconstruct report: \`$report_file\`"
        echo "- Eval report: \`$variant_base/reports_clip1/reports_pca_${N_COMPONENTS}/eval_report.txt\`"
        echo ""
        echo "| Scene | Inference s | Mesh s | mIoU |"
        echo "| --- | ---: | ---: | ---: |"
        for scene in "${DATASET_NAMES[@]}"; do
            echo "| $scene | ${INF_TIMES[$scene]} | ${MESH_TIMES[$scene]} | ${EVAL_MIOUS[$scene]} |"
        done
    } >> "$SUMMARY_REPORT"
}

if [ "${RESET_REPORT:-1}" = "1" ]; then
    cat > "$SUMMARY_REPORT" <<EOF
# CLIP Lifting VGGT vs FastVGGT Report

- Source base: \`$SOURCE_BASE\`
- Experiment root: \`$EXPERIMENT_ROOT\`
- Scenes: \`${DATASET_NAMES[*]}\`
- PCA components: \`$N_COMPONENTS\`
- Smooth step: skipped
- Log: \`$MAIN_LOG\`
EOF
fi

for variant in "${VARIANTS[@]}"; do
    prepare_variant_tree "$variant"
done

for variant in "${VARIANTS[@]}"; do
    if [ "$variant" = "vggt" ]; then
        run_reconstruct_for_variant "vggt" "run_inference.py"
    elif [ "$variant" = "fastvggt" ]; then
        run_reconstruct_for_variant "fastvggt" "run_inference_fastvggt.py"
    else
        echo "Unknown variant: $variant" >&2
        exit 1
    fi
done

echo ""
echo "Done."
echo "Summary report: $SUMMARY_REPORT"
