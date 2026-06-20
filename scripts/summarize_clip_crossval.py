#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List


VARIANTS = {
    "openclip_crop": ("OpenCLIP", "crop/global"),
    "openclip_dense": ("OpenCLIP", "dense+mask-pool"),
    "maskclip_crop": ("MaskCLIP", "crop/global"),
    "maskclip_dense": ("MaskCLIP", "dense+mask-pool"),
}


def read_miou(path: Path) -> float:
    try:
        return float(path.read_text().strip())
    except Exception:
        return float("nan")


def fmt(value: float) -> str:
    return "N/A" if math.isnan(value) else f"{value:.4f}"


def mean(values: List[float]) -> float:
    valid = [v for v in values if not math.isnan(v)]
    return sum(valid) / len(valid) if valid else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser("Summarize CLIP cross-validation mIoU results")
    parser.add_argument("--output_base", type=Path, required=True)
    parser.add_argument("--dataset_names", nargs="+", default=["figurines", "ramen", "teatime", "waldo_kitchen"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    parser.add_argument("--report_path", type=Path, default=None)
    args = parser.parse_args()

    results: Dict[str, Dict[str, float]] = {}
    for variant in args.variants:
        results[variant] = {}
        for scene in args.dataset_names:
            miou_path = args.output_base / variant / "eval_result" / scene / "final_miou.txt"
            results[variant][scene] = read_miou(miou_path)

    report_path = args.report_path or (args.output_base / "reports" / "clip_crossval_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# CLIP Feature Cross-Validation Report")
    lines.append("")
    lines.append(f"Output base: `{args.output_base}`")
    lines.append("")
    lines.append("## Design")
    lines.append("")
    lines.append("Fixed VGGT inference results are reused. The experiment crosses two factors:")
    lines.append("")
    lines.append("| Variant | Model | Feature extraction | Eval text encoder |")
    lines.append("|---|---|---|---|")
    for variant in args.variants:
        model, method = VARIANTS[variant]
        lines.append(f"| `{variant}` | {model} | {method} | {model} |")

    lines.append("")
    lines.append("## mIoU")
    lines.append("")
    header = "| Variant | " + " | ".join(args.dataset_names) + " | Average |"
    lines.append(header)
    lines.append("|---|" + "|".join(["---"] * (len(args.dataset_names) + 1)) + "|")
    for variant in args.variants:
        vals = [results[variant][scene] for scene in args.dataset_names]
        row = [f"`{variant}`"] + [fmt(v) for v in vals] + [fmt(mean(vals))]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## Best Per Scene")
    lines.append("")
    lines.append("| Scene | Best variant | mIoU |")
    lines.append("|---|---|---|")
    for scene in args.dataset_names:
        scene_vals = [(variant, results[variant][scene]) for variant in args.variants]
        valid = [(variant, val) for variant, val in scene_vals if not math.isnan(val)]
        if valid:
            best_variant, best_val = max(valid, key=lambda item: item[1])
            lines.append(f"| {scene} | `{best_variant}` | {best_val:.4f} |")
        else:
            lines.append(f"| {scene} | N/A | N/A |")

    lines.append("")
    lines.append("## Factor Means")
    lines.append("")
    lines.append("| Factor | Level | Average mIoU |")
    lines.append("|---|---|---|")
    for model in ("OpenCLIP", "MaskCLIP"):
        vals = [
            results[v][scene]
            for v in args.variants
            for scene in args.dataset_names
            if VARIANTS[v][0] == model
        ]
        lines.append(f"| Model | {model} | {fmt(mean(vals))} |")
    for method in ("crop/global", "dense+mask-pool"):
        vals = [
            results[v][scene]
            for v in args.variants
            for scene in args.dataset_names
            if VARIANTS[v][1] == method
        ]
        lines.append(f"| Feature method | {method} | {fmt(mean(vals))} |")

    report_path.write_text("\n".join(lines) + "\n")
    print(report_path)
    print("")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
