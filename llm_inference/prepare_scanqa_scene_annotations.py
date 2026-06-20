import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser("Create a single-scene ScanQA annotation file with numeric ids.")
    parser.add_argument(
        "--annotation_path",
        type=Path,
        default=Path("/home/rszhu/Lingzhen/SplatTalk-LLaVA-Inference/data/scanqa_annotations/ScanQA_v1.0_train.json"),
    )
    parser.add_argument("--scene_id", default="scene0000_00")
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("data/scannet_vggt/scene0000_00_20/scanqa_scene0000_00_train_numeric.json"),
    )
    args = parser.parse_args()

    with open(args.annotation_path.expanduser(), "r") as f:
        rows = json.load(f)

    scene_rows = [row for row in rows if row.get("scene_id") == args.scene_id]
    for idx, row in enumerate(scene_rows):
        row["original_question_id"] = row.get("question_id")
        row["question_id"] = idx

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(scene_rows, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(scene_rows)} questions for {args.scene_id} to {args.output_path}")


if __name__ == "__main__":
    main()
