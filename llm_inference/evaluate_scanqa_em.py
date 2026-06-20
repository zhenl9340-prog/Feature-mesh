import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


def clean_answer(data: str) -> str:
    data = data.lower()
    data = re.sub("[ ]+$", "", data)
    data = re.sub("^[ ]+", "", data)
    data = re.sub(" {2,}", " ", data)
    data = re.sub("\\.[ ]{2,}", ". ", data)
    data = re.sub("[^a-zA-Z0-9,'\\s\\-:]+", "", data)
    data = re.sub("ç", "c", data)
    data = re.sub("’", "'", data)
    data = re.sub(r"\bletf\b", "left", data)
    data = re.sub(r"\blet\b", "left", data)
    data = re.sub(r"\btehre\b", "there", data)
    data = re.sub(r"\brigth\b", "right", data)
    data = re.sub(r"\brght\b", "right", data)
    data = re.sub(r"\bbehine\b", "behind", data)
    data = re.sub(r"\btv\b", "TV", data)
    data = re.sub(r"\bchai\b", "chair", data)
    data = re.sub(r"\bwasing\b", "washing", data)
    data = re.sub(r"\bwaslked\b", "walked", data)
    data = re.sub(r"\boclock\b", "o'clock", data)
    data = re.sub(r"\bo'[ ]+clock\b", "o'clock", data)

    replacements = {
        "0": "zero",
        "1": "one",
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
        "10": "ten",
        "11": "eleven",
        "12": "twelve",
        "13": "thirteen",
        "14": "fourteen",
        "15": "fifteen",
        "16": "sixteen",
        "17": "seventeen",
        "18": "eighteen",
        "19": "nineteen",
        "20": "twenty",
        "23": "twenty-three",
    }
    data = re.sub(r"\bnone\b", "zero", data)
    for digit, word in replacements.items():
        data = re.sub(rf"\b{digit}\b", word, data)

    data = re.sub(r"\b([a-zA-Z]+)([0-9])\b", r"\g<1>", data)
    data = re.sub(r"\ba\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\ban\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bthe\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bbackwards\b", "backward", data)
    return data


def answer_match(pred: str, gts: list[str]) -> tuple[int, int]:
    if pred in gts:
        return 1, 1
    pred_joined = "".join(pred.split())
    for gt in gts:
        gt_joined = "".join(gt.split())
        if pred_joined in gt_joined or gt_joined in pred_joined:
            return 0, 1
    return 0, 0


def evaluate_scene(pred_path: Path, gt_path: Path) -> dict:
    preds = json.load(open(pred_path))
    gts = json.load(open(gt_path))
    assert len(preds) == len(gts), f"Prediction/GT count mismatch: {len(preds)} vs {len(gts)}"

    rows = []
    em = 0
    refined = 0
    for pred, gt in zip(preds, gts):
        assert str(pred["question_id"]) == str(gt["question_id"])
        pred_answer = clean_answer(pred["text"])
        gt_answers = [clean_answer(answer) for answer in gt["text"]]
        item_em, item_refined = answer_match(pred_answer, gt_answers)
        em += item_em
        refined += item_refined
        rows.append(
            {
                "question_id": pred["question_id"],
                "prediction": pred["text"],
                "prediction_clean": pred_answer,
                "answers_clean": gt_answers,
                "em": item_em,
                "em_refined": item_refined,
            }
        )

    return {
        "num_samples": len(preds),
        "[scanqa] EM1": em / len(preds),
        "[scanqa] EM1_refined": refined / len(preds),
        "details": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser("Evaluate ScanQA EM/refined EM using SplatTalk answer normalization.")
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, default=None)
    args = parser.parse_args()

    scene_scores = {}
    for pred_path in sorted(args.pred_dir.glob("*.json")):
        if pred_path.name.endswith("_gt.json") or pred_path.name == "scanqa_eval_results.json":
            continue
        gt_path = pred_path.with_name(pred_path.stem + "_gt.json")
        if not gt_path.exists():
            continue
        scene_scores[pred_path.name] = evaluate_scene(pred_path, gt_path)

    summary = {
        "[scanqa] EM1": float(np.mean([score["[scanqa] EM1"] for score in scene_scores.values()])),
        "[scanqa] EM1_refined": float(
            np.mean([score["[scanqa] EM1_refined"] for score in scene_scores.values()])
        ),
    }
    output = {"per_scene": scene_scores, "summary": summary}

    output_path = args.output_path or args.pred_dir / "scanqa_em_eval_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2))
    print(f"Saved evaluation results to: {output_path}")


if __name__ == "__main__":
    main()
