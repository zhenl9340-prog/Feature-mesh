#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$PROJECT_ROOT"

if [ -n "${PYTHON_CMD:-}" ]; then
    read -r -a PYTHON_RUN <<< "$PYTHON_CMD"
else
    PYTHON_RUN=(python)
fi

SOURCE_BASE="${SOURCE_BASE:-$PROJECT_ROOT/data/lerf_ovs_clip_compare/20260619_clip_compare/vggt}"
OUTPUT_BASE="${OUTPUT_BASE:-$PROJECT_ROOT/data/lerf_ovs_clip_crossval/20260619_vggt_cross}"
DATASET_NAMES=(${DATASET_NAMES:-figurines ramen teatime waldo_kitchen})
VARIANTS=(${VARIANTS:-openclip_crop openclip_dense maskclip_crop maskclip_dense})
N_COMPONENTS="${N_COMPONENTS:-48}"
MASK_THRESH="${MASK_THRESH:-0.6}"
HEATMAP_ALPHA="${HEATMAP_ALPHA:-0.5}"
SAM_SIZE="${SAM_SIZE:-1024}"

declare -A SMOOTH_PARAMS
SMOOTH_PARAMS["figurines"]="${SMOOTH_FIGURINES:-0.7,4,0.1}"
SMOOTH_PARAMS["ramen"]="${SMOOTH_RAMEN:-0,0,0}"
SMOOTH_PARAMS["teatime"]="${SMOOTH_TEATIME:-0.35,3,0.1}"
SMOOTH_PARAMS["waldo_kitchen"]="${SMOOTH_WALDO_KITCHEN:-0.4,5,0.1}"

echo "=================================================================="
echo "CLIP feature cross-validation"
echo "Source VGGT base: $SOURCE_BASE"
echo "Output base:      $OUTPUT_BASE"
echo "Datasets:         ${DATASET_NAMES[*]}"
echo "Variants:         ${VARIANTS[*]}"
echo "Python:           ${PYTHON_RUN[*]}"
echo "=================================================================="

"${PYTHON_RUN[@]}" scripts/clip_crossval_compute_features.py \
    --source_base "$SOURCE_BASE" \
    --output_base "$OUTPUT_BASE" \
    --dataset_names "${DATASET_NAMES[@]}" \
    --variants "${VARIANTS[@]}" \
    --sam_size "$SAM_SIZE"

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "##################################################################"
    echo "Variant: $variant"
    echo "##################################################################"

    for scene in "${DATASET_NAMES[@]}"; do
        dataset_path="$OUTPUT_BASE/$variant/$scene"
        echo ""
        echo "[$variant/$scene] PCA encode"
        "${PYTHON_RUN[@]}" clip_lifting/pca_encoder_obj.py \
            --dataset_path "$dataset_path" \
            --n_components "$N_COMPONENTS"

        echo "[$variant/$scene] Feature projection"
        "${PYTHON_RUN[@]}" clip_lifting/feature_projection.py \
            --dataset_path "$dataset_path" \
            --pca_flag \
            --n_components "$N_COMPONENTS"

        echo "[$variant/$scene] Mesh reconstruction"
        "${PYTHON_RUN[@]}" extract_mesh_mode.py \
            --dataset_path "$dataset_path" \
            --mode feature \
            --n_components "$N_COMPONENTS"

        smooth_cfg="${SMOOTH_PARAMS[$scene]:-skip}"
        if [ "$smooth_cfg" = "skip" ] || [ -z "$smooth_cfg" ]; then
            echo "[$variant/$scene] Smooth skipped"
        else
            IFS=',' read -r s_lam s_iter s_sigma <<< "$smooth_cfg"
            echo "[$variant/$scene] Smooth mesh features (lam=$s_lam, iterations=$s_iter, sigma=$s_sigma)"
            "${PYTHON_RUN[@]}" clip_lifting/smooth_mesh_feature.py \
                --dataset_path "$dataset_path" \
                --n_components "$N_COMPONENTS" \
                --mode bilateral \
                --lam "$s_lam" \
                --iterations "$s_iter" \
                --sigma "$s_sigma" \
                --suffix "_uniform"
        fi

        echo "[$variant/$scene] Render"
        "${PYTHON_RUN[@]}" clip_lifting/render_clip_feature.py \
            --dataset_path "$dataset_path" \
            --n_components "$N_COMPONENTS" \
            --vis

        echo "[$variant/$scene] Evaluation"
        if [[ "$variant" == openclip_* ]]; then
            eval_script="eval/eval_openclip.py"
        else
            eval_script="eval/evaluate_clip_feature.py"
        fi

        "${PYTHON_RUN[@]}" "$eval_script" \
            --dataset_name "$scene" \
            --feat_dir "$dataset_path/clip/render_clip_dim${N_COMPONENTS}/features" \
            --output_dir "$OUTPUT_BASE/$variant/eval_result" \
            --label_folder "$dataset_path/clip/gt_clip" \
            --pca_model_path "$dataset_path/clip/pca_model_dim${N_COMPONENTS}.pkl" \
            --mask_thresh "$MASK_THRESH" \
            --rgb_dir "$dataset_path/vggt_results/rgb" \
            --heatmap_alpha "$HEATMAP_ALPHA"
    done
done

"${PYTHON_RUN[@]}" scripts/summarize_clip_crossval.py \
    --output_base "$OUTPUT_BASE" \
    --dataset_names "${DATASET_NAMES[@]}" \
    --variants "${VARIANTS[@]}"

echo ""
echo "Done. Report: $OUTPUT_BASE/reports/clip_crossval_report.md"
