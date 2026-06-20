import argparse
import colorsys
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import trimesh


def inverse_transform_pca(features: np.ndarray, pca, batch_size: int) -> np.ndarray:
    chunks = []
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        chunks.append(pca.inverse_transform(features[start:end].astype(np.float32)))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def compute_entropy(features: torch.Tensor, batch_size: int) -> torch.Tensor:
    entropies = []
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        probs = torch.softmax(features[start:end].float(), dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        entropies.append(entropy.cpu())
    return torch.cat(entropies, dim=0)


def block_palette(num_blocks: int) -> np.ndarray:
    colors = []
    for i in range(num_blocks):
        hue = i / max(num_blocks, 1)
        rgb = colorsys.hsv_to_rgb(hue, 0.82, 0.95)
        colors.append([int(255 * v) for v in rgb] + [255])
    return np.asarray(colors, dtype=np.uint8)


def load_features(args):
    attrs = np.load(args.mesh_feature_path)
    if attrs.ndim != 2:
        raise ValueError(f"Expected mesh features with shape [V,C], got {attrs.shape}")

    valid_mask = np.isfinite(attrs).all(axis=1)
    valid_indices = np.nonzero(valid_mask)[0].astype(np.int64)
    if not len(valid_indices):
        raise ValueError("No finite mesh feature rows found.")
    if len(valid_indices) != attrs.shape[0]:
        print(f"[mesh] Dropping {attrs.shape[0] - len(valid_indices)} invalid vertices.")
        attrs = attrs[valid_mask]

    if args.pca_model_path:
        pca = joblib.load(args.pca_model_path)
        attrs = inverse_transform_pca(attrs, pca, args.decode_batch_size)
        print(f"[mesh] PCA decoded features: {attrs.shape}")
    else:
        attrs = attrs.astype(np.float32)
        print(f"[mesh] Loaded raw features: {attrs.shape}")

    features = torch.from_numpy(attrs)
    if args.normalize:
        features = F.normalize(features, p=2, dim=-1, eps=1e-6)
    return features, valid_indices


def select_vertices(features: torch.Tensor, valid_indices: np.ndarray, args):
    patch_tokens = args.patch_size * args.patch_size
    max_blocks = features.shape[0] // patch_tokens
    num_blocks = min(args.num_blocks, max_blocks)
    if num_blocks <= 0:
        raise ValueError(f"Need at least {patch_tokens} valid vertices; got {features.shape[0]}")

    num_select = num_blocks * patch_tokens
    entropy = compute_entropy(features, args.entropy_batch_size)
    topk_local = torch.topk(entropy, k=num_select, largest=True, sorted=True).indices.numpy()
    selected_vertex_indices = valid_indices[topk_local]
    selected_entropy = entropy[topk_local].numpy().astype(np.float32)

    rank = np.arange(num_select, dtype=np.int64)
    block_id = (rank // patch_tokens).astype(np.int32)
    patch_offset = rank % patch_tokens
    patch_y = (patch_offset // args.patch_size).astype(np.int32)
    patch_x = (patch_offset % args.patch_size).astype(np.int32)

    return {
        "num_blocks": num_blocks,
        "patch_size": args.patch_size,
        "selected_vertex_indices": selected_vertex_indices.astype(np.int64),
        "rank": rank,
        "block_id": block_id,
        "patch_y": patch_y,
        "patch_x": patch_x,
        "entropy": selected_entropy,
    }


def export_highlight_ply(mesh_path: Path, selected: dict, output_path: Path):
    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    num_vertices = len(mesh.vertices)
    colors = np.full((num_vertices, 4), [185, 185, 185, 255], dtype=np.uint8)
    palette = block_palette(selected["num_blocks"])
    selected_indices = selected["selected_vertex_indices"]
    valid = (selected_indices >= 0) & (selected_indices < num_vertices)
    if not np.all(valid):
        print(f"[warn] Dropping {int((~valid).sum())} selected indices outside mesh vertex range.")
    selected_indices = selected_indices[valid]
    block_id = selected["block_id"][valid]

    colors[selected_indices] = palette[block_id]
    mesh.visual.vertex_colors = colors
    mesh.vertex_attributes["selected_rank"] = np.full(num_vertices, -1, dtype=np.int32)
    mesh.vertex_attributes["selected_block"] = np.full(num_vertices, -1, dtype=np.int32)
    mesh.vertex_attributes["selected_entropy"] = np.zeros(num_vertices, dtype=np.float32)
    mesh.vertex_attributes["selected_rank"][selected_indices] = selected["rank"][valid].astype(np.int32)
    mesh.vertex_attributes["selected_block"][selected_indices] = block_id.astype(np.int32)
    mesh.vertex_attributes["selected_entropy"][selected_indices] = selected["entropy"][valid]
    mesh.export(output_path)


def main():
    parser = argparse.ArgumentParser("Export entropy-selected mesh vertices for CloudCompare inspection.")
    parser.add_argument("--mesh_feature_path", type=Path, required=True)
    parser.add_argument("--mesh_path", type=Path, required=True)
    parser.add_argument("--pca_model_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_blocks", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=27)
    parser.add_argument("--decode_batch_size", type=int, default=50000)
    parser.add_argument("--entropy_batch_size", type=int, default=50000)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    features, valid_indices = load_features(args)
    selected = select_vertices(features, valid_indices, args)

    stem = f"selected_vertices_numblocks{selected['num_blocks']}"
    npz_path = args.output_dir / f"{stem}.npz"
    ply_path = args.output_dir / f"{stem}_highlight.ply"
    summary_path = args.output_dir / f"{stem}_summary.json"

    np.savez_compressed(npz_path, **selected)
    export_highlight_ply(args.mesh_path, selected, ply_path)

    summary = {
        "mesh_feature_path": str(args.mesh_feature_path),
        "mesh_path": str(args.mesh_path),
        "pca_model_path": str(args.pca_model_path) if args.pca_model_path else "",
        "normalize": bool(args.normalize),
        "num_blocks": int(selected["num_blocks"]),
        "patch_size": int(selected["patch_size"]),
        "num_selected_vertices": int(len(selected["selected_vertex_indices"])),
        "entropy_min": float(selected["entropy"].min()),
        "entropy_max": float(selected["entropy"].max()),
        "entropy_mean": float(selected["entropy"].mean()),
        "npz_path": str(npz_path),
        "highlight_ply_path": str(ply_path),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
