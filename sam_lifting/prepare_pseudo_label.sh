#!/bin/bash

# Check if the user provided an argument
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <dataset_path>"
    exit 1
fi

dataset_path="$(realpath "$1")"

if [ ! -d "$dataset_path" ]; then
    echo "Error: Folder '$dataset_path' does not exist."
    exit 2
fi

# Absolute path to DEVA
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEVA_DIR="${SCRIPT_DIR}/../submodules/Tracking-Anything-with-DEVA"

img_path="${dataset_path}/vggt_results/rgb"
train_list="${dataset_path}/train_list.txt"
deva_output="${DEVA_DIR}/example/$(basename "$dataset_path")"

# ========== Filter training images ==========
if [ ! -f "$train_list" ]; then
    echo "Error: train_list.txt not found at: $train_list"
    exit 3
fi

# Create a temporary directory with symlinks to training images only
filtered_img_path="${dataset_path}/vggt_results/rgb_train"
rm -rf "$filtered_img_path"
mkdir -p "$filtered_img_path"

count=0
while IFS= read -r line || [ -n "$line" ]; do
    fname="$(echo "$line" | xargs)"  # trim whitespace
    [ -z "$fname" ] && continue

    # Strip extension from train_list entry (e.g. frame_00001.jpg -> frame_00001)
    basename_no_ext="${fname%.*}"

    # Look for the corresponding .png file in rgb/
    png_file="${img_path}/${basename_no_ext}.png"
    if [ -f "$png_file" ]; then
        ln -s "$png_file" "${filtered_img_path}/${basename_no_ext}.png"
        count=$((count + 1))
    else
        echo "Warning: training image not found: ${png_file}"
    fi
done < "$train_list"

echo "Filtered ${count} training images -> ${filtered_img_path}"

# ========== 1. DEVA anything mask ==========
ORIG_DIR="$(pwd)"
cd "$DEVA_DIR"

# colored mask for visualization check
python "${DEVA_DIR}/demo/demo_automatic.py" \
  --chunk_size 4 \
  --img_path "$filtered_img_path" \
  --amp \
  --temporal_setting semionline \
  --size 480\
  --output "$deva_output" \
  --suppress_small_objects \
  --SAM_PRED_IOU_THRESHOLD 0.7

mv "${deva_output}/Annotations" "${deva_output}/Annotations_color"

# gray mask for training
python "${DEVA_DIR}/demo/demo_automatic.py" \
  --chunk_size 4 \
  --img_path "$filtered_img_path" \
  --amp \
  --temporal_setting semionline \
  --size 480 \
  --output "$deva_output" \
  --use_short_id \
  --suppress_small_objects \
  --SAM_PRED_IOU_THRESHOLD 0.7

cd "$ORIG_DIR"

# ========== 2. Copy results to dataset path ==========
mkdir -p "${dataset_path}/sam"
cp -r "${deva_output}/Annotations" "${dataset_path}/sam/object_mask"
cp -r "${deva_output}/pred.json" "${dataset_path}/sam/"

# ========== 3. Clean up temporary filtered directory ==========
rm -rf "$filtered_img_path"
echo "Done. Results saved to ${dataset_path}/sam/"