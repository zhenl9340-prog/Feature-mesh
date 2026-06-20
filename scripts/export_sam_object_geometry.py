import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh or Scene at {path}, got {type(mesh)}")
    return mesh


def resolve_output_dir(dataset_path: Path, output_dir: Path) -> Path:
    if output_dir.is_absolute():
        return output_dir
    return dataset_path / output_dir


def finite_float_list(values: np.ndarray, precision: int = 6) -> list:
    values = np.asarray(values, dtype=np.float64)
    return [round(float(v), precision) for v in values.tolist()]


def confidence_stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "max": None,
        }
    return {
        "mean": round(float(np.mean(values)), 6),
        "std": round(float(np.std(values)), 6),
        "min": round(float(np.min(values)), 6),
        "p10": round(float(np.percentile(values, 10)), 6),
        "p50": round(float(np.percentile(values, 50)), 6),
        "p90": round(float(np.percentile(values, 90)), 6),
        "max": round(float(np.max(values)), 6),
    }


def bbox_stats(vertices: np.ndarray) -> dict:
    if vertices.size == 0:
        return {
            "bbox_min": None,
            "bbox_max": None,
            "center": None,
            "size": None,
            "bbox_volume": 0.0,
            "bbox_diagonal": 0.0,
        }

    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    size = bbox_max - bbox_min
    center = (bbox_min + bbox_max) * 0.5
    return {
        "bbox_min": finite_float_list(bbox_min),
        "bbox_max": finite_float_list(bbox_max),
        "center": finite_float_list(center),
        "size": finite_float_list(size),
        "bbox_volume": round(float(np.prod(np.maximum(size, 0.0))), 9),
        "bbox_diagonal": round(float(np.linalg.norm(size)), 6),
    }


def face_count_for_object(faces: np.ndarray, object_ids: np.ndarray, object_id: int) -> dict:
    if faces.size == 0:
        return {"strict_face_count": 0, "touching_face_count": 0}
    face_ids = object_ids[faces]
    strict = np.all(face_ids == object_id, axis=1)
    touching = np.any(face_ids == object_id, axis=1)
    return {
        "strict_face_count": int(strict.sum()),
        "touching_face_count": int(touching.sum()),
    }


def quality_flags_for_object(
    item: dict,
    min_vertices: int,
    min_bbox_volume: float,
    min_bbox_extent: float,
    min_mean_confidence: float,
) -> list:
    flags = []
    size = np.asarray(item["size"], dtype=np.float64)
    if item["vertex_count"] < min_vertices:
        flags.append("small_object")
    if item["bbox_volume"] < min_bbox_volume or float(size.max(initial=0.0)) < min_bbox_extent:
        flags.append("tiny_bbox")
    mean_conf = item["confidence"]["mean"]
    if mean_conf is not None and mean_conf < min_mean_confidence:
        flags.append("low_confidence")
    return flags


def palette(object_id: int) -> np.ndarray:
    rng = np.random.default_rng(int(object_id) * 1009 + 17)
    rgb = rng.integers(50, 245, size=3, dtype=np.uint8)
    return np.array([int(rgb[0]), int(rgb[1]), int(rgb[2]), 70], dtype=np.uint8)


def export_bbox_mesh(objects: list, output_path: Path):
    boxes = []
    for item in objects:
        size = np.asarray(item["size"], dtype=np.float64)
        center = np.asarray(item["center"], dtype=np.float64)
        if np.any(size <= 0):
            continue
        transform = np.eye(4)
        transform[:3, 3] = center
        box = trimesh.creation.box(extents=size, transform=transform)
        box.visual.face_colors = np.tile(palette(item["object_id"]), (len(box.faces), 1))
        box.metadata["object_id"] = int(item["object_id"])
        boxes.append(box)

    if boxes:
        merged = trimesh.util.concatenate(boxes)
    else:
        merged = trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    merged.export(output_path)


def bbox_edge_segments(item: dict) -> list:
    bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
    bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    edge_indices = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return [(corners[a], corners[b]) for a, b in edge_indices]


def create_bbox_wire_mesh(objects: list, radius: float, sections: int = 6) -> trimesh.Trimesh:
    edge_meshes = []
    for item in objects:
        col = palette(item["object_id"]).copy()
        col[3] = 255
        for start, end in bbox_edge_segments(item):
            if np.linalg.norm(end - start) <= 1e-12:
                continue
            edge = trimesh.creation.cylinder(
                radius=radius,
                sections=sections,
                segment=np.vstack([start, end]),
            )
            edge.visual.face_colors = np.tile(col, (len(edge.faces), 1))
            edge_meshes.append(edge)

    if not edge_meshes:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    return trimesh.util.concatenate(edge_meshes)


def export_colored_mesh_with_bbox_wires(
    mesh: trimesh.Trimesh,
    object_ids: np.ndarray,
    objects: list,
    output_path: Path,
    background_id: int,
    wire_radius: float,
):
    colors = np.full((len(mesh.vertices), 4), [175, 175, 175, 255], dtype=np.uint8)
    for oid in np.unique(object_ids):
        if int(oid) == background_id:
            colors[object_ids == oid] = [95, 95, 95, 255]
        else:
            col = palette(int(oid)).copy()
            col[3] = 255
            colors[object_ids == oid] = col

    base_mesh = mesh.copy()
    base_mesh.visual.vertex_colors = colors
    base_mesh.vertex_attributes["object_id"] = object_ids.astype(np.int32)

    wire_mesh = create_bbox_wire_mesh(objects, radius=wire_radius)
    combined = trimesh.util.concatenate([base_mesh, wire_mesh])
    combined.export(output_path)


def export_object_colored_mesh(
    mesh: trimesh.Trimesh,
    object_ids: np.ndarray,
    output_path: Path,
    background_id: int,
):
    colors = np.full((len(mesh.vertices), 4), [180, 180, 180, 255], dtype=np.uint8)
    for oid in np.unique(object_ids):
        if int(oid) == background_id:
            colors[object_ids == oid] = [90, 90, 90, 255]
        else:
            col = palette(int(oid)).copy()
            col[3] = 255
            colors[object_ids == oid] = col
    debug_mesh = mesh.copy()
    debug_mesh.visual.vertex_colors = colors
    debug_mesh.vertex_attributes["object_id"] = object_ids.astype(np.int32)
    debug_mesh.export(output_path)


def build_scene_json(
    dataset_path: Path,
    mesh_path: Path,
    attribute_path: Path,
    mesh: trimesh.Trimesh,
    attrs: np.ndarray,
    args,
):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    object_ids = np.argmax(attrs, axis=1).astype(np.int32)
    confidence = np.max(attrs, axis=1).astype(np.float32)

    total_vertices = int(len(vertices))
    scene_bbox = bbox_stats(vertices)
    unique_ids = sorted(int(x) for x in np.unique(object_ids).tolist())

    background_mask = object_ids == args.background_id
    background_vertices = vertices[background_mask]
    background_conf = confidence[background_mask]
    background = {
        "object_id": int(args.background_id),
        "vertex_count": int(background_mask.sum()),
        "vertex_ratio": round(float(background_mask.sum() / max(total_vertices, 1)), 6),
        **bbox_stats(background_vertices),
        "confidence": confidence_stats(background_conf),
    }

    objects = []
    for oid in unique_ids:
        if oid == args.background_id:
            continue
        mask = object_ids == oid
        obj_vertices = vertices[mask]
        obj_conf = confidence[mask]
        item = {
            "object_id": int(oid),
            "vertex_count": int(mask.sum()),
            "vertex_ratio": round(float(mask.sum() / max(total_vertices, 1)), 6),
            **bbox_stats(obj_vertices),
            **face_count_for_object(faces, object_ids, oid),
            "confidence": confidence_stats(obj_conf),
        }
        flags = quality_flags_for_object(
            item,
            min_vertices=args.min_vertices,
            min_bbox_volume=args.min_bbox_volume,
            min_bbox_extent=args.min_bbox_extent,
            min_mean_confidence=args.min_mean_confidence,
        )
        item["quality_flags"] = flags
        item["is_filtered"] = bool(flags)
        objects.append(item)

    objects.sort(key=lambda x: (-x["vertex_count"], x["object_id"]))

    scene = {
        "scene_id": dataset_path.name,
        "dataset_path": str(dataset_path),
        "coordinate_frame": {
            "source": "fastvggt_relative",
            "up_axis": None,
            "note": "Human up/down relations are not inferred in phase 2.",
        },
        "source_files": {
            "mesh_path": str(mesh_path),
            "mask_attribute_path": str(attribute_path),
        },
        "filter_config": {
            "background_id": int(args.background_id),
            "min_vertices": int(args.min_vertices),
            "min_bbox_volume": float(args.min_bbox_volume),
            "min_bbox_extent": float(args.min_bbox_extent),
            "min_mean_confidence": float(args.min_mean_confidence),
        },
        "scene_bbox": scene_bbox,
        "objects": objects,
        "background_stats": background,
        "source_quality": {
            "num_vertices": total_vertices,
            "num_faces": int(len(faces)),
            "num_attribute_channels": int(attrs.shape[1]),
            "num_unique_vertex_object_ids": int(len(unique_ids)),
            "unique_vertex_object_ids": unique_ids,
            "num_objects_non_background": int(len(objects)),
            "num_objects_filtered": int(sum(1 for item in objects if item["is_filtered"])),
        },
    }
    return scene, object_ids


def write_json(path: Path, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def write_summary(path: Path, scene: dict):
    lines = []
    lines.append(f"scene_id: {scene['scene_id']}")
    lines.append(f"num_vertices: {scene['source_quality']['num_vertices']}")
    lines.append(f"num_faces: {scene['source_quality']['num_faces']}")
    lines.append(f"objects_non_background: {len(scene['objects'])}")
    lines.append(f"objects_filtered: {scene['source_quality']['num_objects_filtered']}")
    lines.append("")
    lines.append(
        "object_id vertex_count filtered flags confidence_mean bbox_min bbox_max size"
    )
    for item in scene["objects"]:
        flags = ",".join(item["quality_flags"]) if item["quality_flags"] else "-"
        lines.append(
            f"{item['object_id']:>9d} "
            f"{item['vertex_count']:>12d} "
            f"{str(item['is_filtered']):>8s} "
            f"{flags:>24s} "
            f"{item['confidence']['mean']!s:>15s} "
            f"{item['bbox_min']} "
            f"{item['bbox_max']} "
            f"{item['size']}"
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        "Export per-object geometry JSON from a SAM-lifted mesh."
    )
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--mesh_path", type=Path, default=None)
    parser.add_argument("--mask_attribute_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("object_json_vqa"))
    parser.add_argument("--background_id", type=int, default=0)
    parser.add_argument("--min_vertices", type=int, default=100)
    parser.add_argument("--min_bbox_volume", type=float, default=1e-6)
    parser.add_argument("--min_bbox_extent", type=float, default=1e-3)
    parser.add_argument("--min_mean_confidence", type=float, default=0.25)
    parser.add_argument(
        "--bbox_wire_radius",
        type=float,
        default=None,
        help="Cylinder radius for bbox wireframe PLY. Default is scene diagonal / 1200.",
    )
    args = parser.parse_args()

    dataset_path = args.dataset_path
    mesh_path = args.mesh_path or dataset_path / "mesh" / "fused_mesh_mask.ply"
    attr_path = args.mask_attribute_path or dataset_path / "mesh" / "fused_mask_attributes.npy"
    output_dir = resolve_output_dir(dataset_path, args.output_dir)
    debug_dir = output_dir / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh(mesh_path)
    attrs = np.load(attr_path)
    if attrs.ndim != 2:
        raise ValueError(f"Expected attributes [V,C], got {attrs.shape}")
    if attrs.shape[0] != len(mesh.vertices):
        raise ValueError(
            f"Vertex/attribute mismatch: mesh has {len(mesh.vertices)} vertices, "
            f"attributes has {attrs.shape[0]} rows."
        )

    scene, object_ids = build_scene_json(
        dataset_path=dataset_path,
        mesh_path=mesh_path,
        attribute_path=attr_path,
        mesh=mesh,
        attrs=attrs,
        args=args,
    )
    filtered = dict(scene)
    filtered["objects"] = [item for item in scene["objects"] if not item["is_filtered"]]

    write_json(output_dir / "scene_object_geometry_all.json", scene)
    write_json(output_dir / "scene_object_geometry_filtered.json", filtered)
    write_json(output_dir / "background_stats.json", scene["background_stats"])
    write_summary(debug_dir / "object_geometry_summary.txt", scene)
    export_bbox_mesh(scene["objects"], debug_dir / "object_bbox_merged.ply")
    export_object_colored_mesh(
        mesh,
        object_ids,
        debug_dir / "object_id_colored_mesh.ply",
        background_id=args.background_id,
    )
    scene_diag = max(float(scene["scene_bbox"]["bbox_diagonal"]), 1e-6)
    wire_radius = args.bbox_wire_radius
    if wire_radius is None:
        wire_radius = scene_diag / 1200.0
    export_colored_mesh_with_bbox_wires(
        mesh,
        object_ids,
        scene["objects"],
        debug_dir / "sam_mask_scene_with_all_bboxes.ply",
        background_id=args.background_id,
        wire_radius=wire_radius,
    )
    export_colored_mesh_with_bbox_wires(
        mesh,
        object_ids,
        filtered["objects"],
        debug_dir / "sam_mask_scene_with_filtered_bboxes.ply",
        background_id=args.background_id,
        wire_radius=wire_radius,
    )

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "objects_all": len(scene["objects"]),
                "objects_filtered": len(filtered["objects"]),
                "background_vertices": scene["background_stats"]["vertex_count"],
                "bbox_wire_radius": wire_radius,
                "summary": str(debug_dir / "object_geometry_summary.txt"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
