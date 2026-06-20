#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/rszhu/Lingzhen/Semantic-Mesh-Reconstruction"
LLAVA_REPO="${LLAVA_REPO:-/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference}"
QUESTION_JSON="${QUESTION_JSON:-$LLAVA_REPO/data/scanqa_annotations/ScanQA_v1.0_val.json}"
SCENE_LIST="${SCENE_LIST:-$ROOT/outputs/full_scanqa_vggt20_scene_list.txt}"
FULL_OUT="${FULL_OUT:-$ROOT/outputs/full_scanqa_mesh_vggt20_c_norm_pca48_restore_norm_nb20}"
EXCLUDE_SCENES="${EXCLUDE_SCENES:-scene0000_00}"
SCENE_LIMIT="${SCENE_LIMIT:-0}"
SCENE_OFFSET="${SCENE_OFFSET:-0}"
CLEANUP_SCENE_DATA="${CLEANUP_SCENE_DATA:-0}"
CLEANUP_SCENE_OUTPUT="${CLEANUP_SCENE_OUTPUT:-0}"

cd "$ROOT"

echo "[setup] Build scene list from ScanQA val annotations"
mkdir -p "$(dirname "$SCENE_LIST")" "$FULL_OUT/vqa" "$FULL_OUT/vqa_official_eval"
python - "$QUESTION_JSON" "$SCENE_LIST" "$EXCLUDE_SCENES" <<'PY'
import json
import re
import sys
from pathlib import Path

question_json = Path(sys.argv[1])
scene_list = Path(sys.argv[2])
exclude = {item.strip() for item in sys.argv[3].split(",") if item.strip()}
rows = json.load(open(question_json))
scenes = []
seen = set()
for row in rows:
    scene = row.get("scene_id") or row.get("scene") or ""
    if not scene:
        qid = str(row.get("question_id", ""))
        match = re.search(r"(scene\d{4}_\d{2})", qid)
        scene = match.group(1) if match else ""
    if scene and scene not in exclude and scene not in seen:
        seen.add(scene)
        scenes.append(scene)
scene_list.write_text("\n".join(scenes) + "\n")
print(f"Excluded scenes: {sorted(exclude)}")
print(f"Wrote {len(scenes)} scenes to {scene_list}")
PY

mapfile -t SCENES < "$SCENE_LIST"
TOTAL=${#SCENES[@]}
echo "[setup] Total scenes: $TOTAL; offset=$SCENE_OFFSET; limit=$SCENE_LIMIT"
echo "[setup] Cleanup: scene_data=$CLEANUP_SCENE_DATA; per_scene_output=$CLEANUP_SCENE_OUTPUT"

END=$TOTAL
if [[ "$SCENE_LIMIT" != "0" ]]; then
  END=$((SCENE_OFFSET + SCENE_LIMIT))
  if (( END > TOTAL )); then
    END=$TOTAL
  fi
fi

for ((i=SCENE_OFFSET; i<END; i++)); do
  scene="${SCENES[$i]}"
  echo "============================================================"
  echo "[scene $((i + 1))/$TOTAL] $scene"
  echo "============================================================"

  SCENE_ID="$scene" bash llm_inference/run_scene_mesh_vqa_vggt20.sh

  SCENE_OUT="$ROOT/outputs/scanqa_mesh_vggt20_${scene}_norm_pca48_restore_norm"
  cp "$SCENE_OUT/vqa/$scene.json" "$FULL_OUT/vqa/$scene.json"
  cp "$SCENE_OUT/vqa/${scene}_gt.json" "$FULL_OUT/vqa/${scene}_gt.json"
  cp "$SCENE_OUT/vqa_official_eval/$scene.json" "$FULL_OUT/vqa_official_eval/$scene.json"
  cp "$SCENE_OUT/vqa_official_eval/${scene}_gt.json" "$FULL_OUT/vqa_official_eval/${scene}_gt.json"
  cp "$SCENE_OUT/vqa/scanqa_eval_results.json" "$FULL_OUT/vqa/${scene}_scanqa_eval_results.json" 2>/dev/null || true
  cp "$SCENE_OUT/vqa/scanqa_em_eval_results.json" "$FULL_OUT/vqa/${scene}_scanqa_em_eval_results.json" 2>/dev/null || true

  if [[ "$CLEANUP_SCENE_DATA" == "1" ]]; then
    echo "[cleanup] Removing intermediate data for $scene"
    rm -rf "$ROOT/data/scannet_vggt20/$scene"
  fi

  if [[ "$CLEANUP_SCENE_OUTPUT" == "1" ]]; then
    echo "[cleanup] Removing per-scene output for $scene after copying to full output"
    rm -rf "$SCENE_OUT"
  fi
done

echo "[eval] Run full ScanQA EM and official metrics over: $FULL_OUT/vqa_official_eval"
conda run --no-capture-output -n llava python llm_inference/evaluate_scanqa_em.py \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_em_eval_results.json"

conda run --no-capture-output -n llava python "$LLAVA_REPO/scripts/scanqa_evaluator.py" \
  --pred_dir "$FULL_OUT/vqa_official_eval" \
  --output_path "$FULL_OUT/vqa/scanqa_eval_results.json"

echo "Full evaluation complete: $FULL_OUT"
