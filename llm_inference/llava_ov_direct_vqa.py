"""
LLaVA-OV direct multi-image VQA baseline for ScanQA.

Loads 20 images per scene and feeds them directly to LLaVA-OV
as multi-image input (no 3D lifting). This serves as the key
ablation baseline showing the value of 3D mesh lifting.
"""

import argparse
import json
import sys
import os
import re
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.environ.get("LLAVA_NEXT_ROOT", "/home/rszhu/Lingzhen/LLaVA-NeXT"))

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    tokenizer_image_token,
    get_model_name_from_path,
    KeywordsStoppingCriteria,
)
import transformers


def preprocess_qwen(sources, tokenizer, has_image=False, max_len=2048,
                    system_message="You are a helpful assistant."):
    roles = {"human": "<|im_start|>user", "gpt": "<|im_start|>assistant"}
    im_start, im_end = tokenizer.additional_special_tokens_ids
    nl_tokens = tokenizer("\n").input_ids
    _system = tokenizer("system").input_ids + nl_tokens

    source = sources
    if roles[source[0]["from"]] != roles["human"]:
        source = source[1:]

    input_id = []
    system = [im_start] + _system + tokenizer(system_message).input_ids + [im_end] + nl_tokens
    input_id += system

    for j, sentence in enumerate(source):
        role = roles[sentence["from"]]
        if has_image and sentence["value"] is not None and "<image>" in sentence["value"]:
            texts = sentence["value"].split("<image>")
            _input_id = tokenizer(role).input_ids + nl_tokens
            for i, text in enumerate(texts):
                _input_id += tokenizer(text).input_ids
                if i < len(texts) - 1:
                    _input_id += [IMAGE_TOKEN_INDEX] + nl_tokens
            _input_id += [im_end] + nl_tokens
        else:
            if sentence["value"] is None:
                _input_id = tokenizer(role).input_ids + nl_tokens
            else:
                _input_id = (tokenizer(role).input_ids + nl_tokens +
                             tokenizer(sentence["value"]).input_ids + [im_end] + nl_tokens)
        input_id += _input_id

    input_ids = torch.tensor([input_id], dtype=torch.long)
    return input_ids


def run_vqa(args):
    disable_torch_init()

    model_path = os.path.expanduser(args.model_path)
    model_name = args.model_name_override or get_model_name_from_path(model_path)
    print(f"Loading model: {model_name} from {model_path}")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        attn_implementation=args.attn_implementation,
    )
    print(f"Model loaded. Context length: {context_len}")

    with open(args.question_json, "r") as f:
        all_questions = json.load(f)

    scene_questions = {}
    for row in all_questions:
        sid = row.get("scene_id", "")
        if sid:
            scene_questions.setdefault(sid, []).append(row)

    data_root = Path(args.data_root)
    scanqa_root = Path(args.scanqa_root)
    output_root = Path(args.output_dir)

    scenes = sorted(scene_questions.keys())
    if args.exclude_scenes:
        exclude = {s.strip() for s in args.exclude_scenes.split(",") if s.strip()}
        scenes = [s for s in scenes if s not in exclude]
    if args.scene_limit > 0:
        scenes = scenes[args.scene_offset:args.scene_offset + args.scene_limit]

    print(f"Processing {len(scenes)} scenes, {sum(len(scene_questions[s]) for s in scenes)} questions total")

    vqa_dir = output_root / "vqa"
    eval_dir = output_root / "vqa_official_eval"
    vqa_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    for scene_idx, scene_id in enumerate(scenes):
        print(f"\n[{scene_idx+1}/{len(scenes)}] {scene_id}")

        frames_file = data_root / scene_id / "selected_frames.txt"
        if not frames_file.exists():
            print(f"  WARNING: {frames_file} not found, skipping")
            continue
        frame_ids = [line.strip() for line in frames_file.read_text().strip().split("\n") if line.strip()]
        if args.num_images > 0 and len(frame_ids) > args.num_images:
            step = len(frame_ids) / args.num_images
            frame_ids = [frame_ids[int(i * step)] for i in range(args.num_images)]
        print(f"  Frames: {len(frame_ids)}")

        color_dir = scanqa_root / scene_id / "color"
        images = []
        image_tensors = []
        for fid in frame_ids:
            img_path = color_dir / f"{fid}.jpg"
            if not img_path.exists():
                print(f"  WARNING: {img_path} not found")
                continue
            img = Image.open(img_path).convert("RGB")
            img = img.resize((384, 384), Image.BICUBIC)
            images.append(img)
            tensor = image_processor.preprocess(img, return_tensors="pt")["pixel_values"]
            image_tensors.append(tensor.half().cuda())

        num_images = len(image_tensors)
        if num_images == 0:
            print(f"  No images loaded, skipping")
            continue

        image_tokens = DEFAULT_IMAGE_TOKEN * num_images
        questions = scene_questions[scene_id]
        results = []
        gts = []

        for qi, row in enumerate(tqdm(questions, desc=f"  VQA {scene_id}", leave=False)):
            question = row["question"]
            prompt_text = image_tokens + "\n" + question

            conv_input = [
                {"from": "human", "value": prompt_text},
                {"from": "gpt", "value": None},
            ]
            input_ids = preprocess_qwen(conv_input, tokenizer, has_image=True).cuda()

            conv = conv_templates["qwen_1_5"].copy()
            stop_str = conv.sep

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensors,
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )

            output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            if output_text.endswith(stop_str):
                output_text = output_text[:-len(stop_str)].strip()

            qid = row.get("question_id", qi)
            results.append({"question_id": qid, "text": output_text})
            if "answers" in row:
                gts.append({"question_id": qid, "text": row["answers"]})

        # Save per-scene results
        with open(vqa_dir / f"{scene_id}.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if gts:
            with open(vqa_dir / f"{scene_id}_gt.json", "w") as f:
                json.dump(gts, f, indent=2, ensure_ascii=False)

        # Save eval-format copies (with integer question_id)
        eval_pred = []
        eval_gt = []
        for idx, r in enumerate(results):
            eval_pred.append({"question_id": idx, "text": r["text"]})
        for idx, g in enumerate(gts):
            eval_gt.append({"question_id": idx, "text": g["text"]})
        with open(eval_dir / f"{scene_id}.json", "w") as f:
            json.dump(eval_pred, f, indent=2, ensure_ascii=False)
        if eval_gt:
            with open(eval_dir / f"{scene_id}_gt.json", "w") as f:
                json.dump(eval_gt, f, indent=2, ensure_ascii=False)

        print(f"  Done: {len(results)} answers saved")

    print(f"\nAll scenes complete. Results in {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("LLaVA-OV direct multi-image VQA on ScanQA")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--model_name_override", default=None,
                        help="Override model name for builder dispatch (e.g. llava-onevision-qwen2-7b-ov)")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--question_json", required=True)
    parser.add_argument("--data_root", required=True,
                        help="Root dir containing scene folders with selected_frames.txt")
    parser.add_argument("--scanqa_root", required=True,
                        help="Root dir of ScanNet ScanQA data (with color/ subfolders)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--exclude_scenes", default="scene0000_00")
    parser.add_argument("--scene_limit", type=int, default=0)
    parser.add_argument("--scene_offset", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_images", type=int, default=0,
                        help="Max images per scene (0=use all from selected_frames.txt)")
    args = parser.parse_args()
    run_vqa(args)
