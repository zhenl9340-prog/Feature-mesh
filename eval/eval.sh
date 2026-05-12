#!/bin/bash

BASE_OUTPUT_DIR="$HOME/Lingzhen/vggt/lerf_ovs"

# 定义数组
DATASET_NAMES=("figurines" "ramen" "teatime" "waldo_kitchen") 

# 开始循环
for folder_name in "${DATASET_NAMES[@]}"; do
    echo "Processing dataset: ${folder_name}"
    
    python evaluate_iou_loc.py \
            --dataset_name "${folder_name}" \
            --feat_dir "${BASE_OUTPUT_DIR}/${folder_name}/render_output/features" \
            --output_dir "${BASE_OUTPUT_DIR}/eval_result1" \
            --json_folder "${BASE_OUTPUT_DIR}/${folder_name}/label" \
            --pca_model_path "${BASE_OUTPUT_DIR}/${folder_name}/pca_model.pkl"

done