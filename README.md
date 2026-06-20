# Semantic Mesh Reconstruction

This project lifts 2D foundation models (CLIP, SAM, LLaVA) to 3D through TSDF fusion, reconstructing explicit 3D meshes with semantic, segmentation, or VQA attributes on vertices.

Three pipelines are provided:

| Pipeline | 2D Model | 3D Reconstructor | Task | Dataset | Metric |
|----------|----------|-------------------|------|---------|--------|
| **CLIP Lifting** | MaskCLIP + MobileSAMv2 | VGGT (~20 frames) | Open-vocabulary segmentation | LERF-OVS, 3D-OVS | mIoU |
| **SAM Lifting** | DEVA + SAM | VGGT (~20 frames) | Instance segmentation | LERF-OVS | mIoU |
| **LLaVA Lifting** | SplatTalk / LLaVA-OneVision | FastVGGT (100 frames) | 3D Visual Question Answering | ScanQA (ScanNet) | EM, BLEU, METEOR |

## Repository Layout

```text
.
├── run_inference.py              # [Shared] VGGT geometry inference (~20 frames)
├── run_inference_fastvggt.py     # [Shared] FastVGGT geometry inference (100 frames)
├── extract_mesh_mode.py          # [Shared] TSDF fusion + Marching Cubes (--mode rgb/feature/mask)
├── run_eval.sh                   # [Shared] Evaluation dispatcher (clip / sam)
├── visual_util.py                # [Shared] Sky segmentation, download helpers
│
├── clip_lifting/                 # === CLIP Lifting Pipeline ===
│   ├── run_clip_reconstruct.sh   #   Entry: full reconstruction pipeline
│   ├── compute_obj_feature.py    #   Step 2: MobileSAMv2 + MaskCLIP feature extraction
│   ├── pca_encoder_obj.py        #   Step 3: PCA 512D → 48D compression
│   ├── feature_projection.py     #   Step 4: Object features → dense pixel feature maps
│   ├── smooth_mesh_feature.py    #   Step 6: Bilateral Laplacian smoothing (optional)
│   ├── render_clip_feature.py    #   Eval: Mesh → 2D feature rendering (PyTorch3D)
│   ├── compute_feature_openclip.py  # Alternative: OpenCLIP feature extraction
│   ├── overlay_feature_vis.py    #   Visualization: feature overlay
│   └── visualize_dense_feature_pca.py  # Visualization: PCA feature maps
│
├── sam_lifting/                  # === SAM Lifting Pipeline ===
│   ├── run_sam_reconstruct.sh    #   Entry: full reconstruction pipeline
│   ├── convert_ids_to_onehot.py  #   Step 3: Object ID maps → one-hot encoding
│   ├── render_sam_mask.py        #   Eval: Mesh → 2D object ID rendering (PyTorch3D)
│   └── prepare_pseudo_label.sh   #   Data prep: pseudo label generation
│
├── llm_inference/                # === LLaVA / VQA Pipeline ===
│   ├── run_scene0050_mesh_vqa_c_route.sh    # Entry: single-scene VQA (8 steps)
│   ├── run_scanqa_mesh_vqa_full_c_route.sh  # Entry: batch ScanQA evaluation
│   ├── compute_splattalk_llava_dense_feature.py  # Step 4: SplatTalk/LLaVA patch features
│   ├── compute_llava_dense_feature.py       # Alternative: HuggingFace LLaVA features
│   ├── pca_encoder_dense_feature.py         # Step 5: PCA for dense features (C,H,W)
│   ├── compute_dense_feature_norms.py       # L2 norm maps for dense features
│   ├── mesh_feature_vqa.py                  # Step 7: VQA inference (entropy + LLaVA)
│   ├── prepare_scannet_vggt_subset.py       # Step 1: ScanNet data preparation
│   ├── prepare_scanqa_scene_annotations.py  # ScanQA annotation preprocessing
│   └── evaluate_scanqa_em.py                # Step 8: Exact Match evaluation
│
├── eval/                         # === Evaluation Scripts ===
│   ├── evaluate_clip_feature.py  #   CLIP mIoU evaluation
│   ├── evaluate_sam_mask.py      #   SAM mIoU evaluation
│   ├── eval_openclip.py          #   OpenCLIP evaluation
│   ├── evaluate_iou_3dovs.py     #   3D-OVS IoU evaluation
│   ├── evaluate_iou_loc.py       #   Localization IoU evaluation
│   ├── evaluate_lerf_clip.py     #   LERF CLIP evaluation
│   ├── evaluate_feature_compre_abla.py  # Feature compression ablation
│   ├── eval_acc.py               #   Accuracy evaluation
│   ├── calc_iou_table.py         #   IoU table summary
│   ├── openclip_encoder.py       #   OpenCLIP encoder for evaluation
│   ├── colormaps.py, colors.py, utils.py  # Visualization & evaluation utilities
│   └── eval.sh                   #   Legacy evaluation script
│
├── scripts/                      # === Experimental / Testing Scripts ===
│   ├── run_lerf_clip_compare_vggt_fastvggt.sh  # VGGT vs FastVGGT CLIP comparison
│   ├── run_clip_crossval.sh      #   CLIP variant cross-validation
│   ├── clip_crossval_compute_features.py  # Cross-validation feature extraction
│   ├── summarize_clip_crossval.py         # Cross-validation summary
│   ├── export_sam_object_geometry.py      # Export SAM object geometry
│   └── export_selected_vertices.py        # Export selected mesh vertices
│
├── utils/                        # === Shared Utilities ===
│   ├── general_utils.py          #   GPU garbage collection
│   ├── MaskCLIPFeaturizer.py     #   MaskCLIP model wrapper
│   └── OpenCLIPNetwork.py        #   OpenCLIP model wrapper
│
├── vggt/                         # Vendored VGGT / FastVGGT model code
├── submodules/
│   └── Tracking-Anything-with-DEVA/  # DEVA video tracking (for SAM pipeline)
├── data/                         # Datasets and outputs (gitignored)
├── docs/                         # Paper PDF, weight instructions
├── environment.yml
├── requirements.txt
└── THIRD_PARTY_NOTICES.md
```

## Environment

Tested with Python 3.10, CUDA 12.1, PyTorch 2.3.1, PyTorch3D 0.7.8.

```bash
conda env create -f environment.yml
conda activate semantic-mesh
pip install -r requirements.txt
```

The LLaVA pipeline requires a separate `llava` conda environment with the SplatTalk-LLaVA-Inference dependencies.

## Data Layout

```text
data/
  lerf_ovs/                    # CLIP & SAM pipelines
    figurines/
      images/
      train_list.txt
      test_list.txt
      clip/gt_clip/            # Ground truth for CLIP evaluation
      sam/gt_sam/              # Ground truth for SAM evaluation
    ramen/
    teatime/
    waldo_kitchen/

  scannet_fastvggt/            # LLaVA / VQA pipeline
    scene0050_00/
      images/
      train_list.txt
      vggt_results/
```

## Checkpoints

See [docs/WEIGHTS.md](docs/WEIGHTS.md) for checkpoint locations.

- **VGGT**: auto-downloaded from Hugging Face via `torch.hub`
- **FastVGGT**: checkpoint at `<FastVGGT_ROOT>/ckpt/model_tracker_fixed_e20.pt`
- **DEVA/SAM**: place under `submodules/Tracking-Anything-with-DEVA/saves/`
- **LLaVA**: `lmms-lab/llava-onevision-qwen2-7b-ov` (auto-downloaded from Hugging Face)

---

## Pipeline 1: CLIP Lifting

Reconstructs a 3D mesh with per-vertex CLIP features for open-vocabulary text querying.

```text
images/ ──[VGGT]──> depth, pose, intrinsic
    ──[MobileSAMv2 + MaskCLIP]──> object-level features (N, 512)
    ──[PCA]──> compressed features (N, 48)
    ──[Projection]──> dense pixel feature maps (C, H, W)
    ──[TSDF Fusion + Marching Cubes]──> semantic mesh + vertex features
    ──[Smoothing]──> smoothed mesh features (optional)
```

### Run

```bash
conda activate semantic-mesh
bash clip_lifting/run_clip_reconstruct.sh
```

Override datasets:

```bash
BASE_OUTPUT_DIR=/path/to/data/lerf_ovs \
DATASET_NAMES="figurines ramen teatime waldo_kitchen" \
bash clip_lifting/run_clip_reconstruct.sh
```

### Evaluate

```bash
bash run_eval.sh clip
```

### Outputs

```text
<scene>/vggt_results/           # Depth, poses, intrinsics, RGB
<scene>/clip/language_features/ # Per-frame object features (_s.npy, _f.npy)
<scene>/clip/pca_encode_features_dim48/  # PCA-compressed features
<scene>/clip/dense_features_dim48/       # Dense pixel feature maps
<scene>/mesh/fused_mesh_feature_dim48.ply         # 3D mesh
<scene>/mesh/fused_feature_attributes_dim48.npy   # Vertex features
```

---

## Pipeline 2: SAM Lifting

Reconstructs a 3D mesh with per-vertex instance segmentation masks.

```text
images/ ──[VGGT]──> depth, pose, intrinsic
    ──[DEVA + SAM]──> tracked object ID maps
    ──[One-hot conversion]──> one-hot mask volumes
    ──[TSDF Fusion + Marching Cubes]──> instance-segmented mesh
```

### Run

```bash
conda activate semantic-mesh
bash sam_lifting/run_sam_reconstruct.sh
```

### Evaluate

```bash
bash run_eval.sh sam
```

### Outputs

```text
<scene>/sam/object_mask/         # DEVA-tracked object masks
<scene>/sam/object_mask_onehot/  # One-hot encoded masks
<scene>/mesh/fused_mesh_mask.ply          # 3D mesh
<scene>/mesh/fused_mask_attributes.npy    # Vertex mask attributes
```

---

## Pipeline 3: LLaVA Lifting (3D VQA)

Reconstructs a 3D mesh with per-vertex LLaVA features, enabling 3D visual question answering. Uses FastVGGT (supports 100 frames) to match the SplatTalk baseline.

```text
ScanNet images (100 frames)
    ──[FastVGGT]──> depth, pose, intrinsic
    ──[SplatTalk/LLaVA]──> projected patch features + L2 norms
    ──[PCA]──> compressed direction features
    ──[TSDF Fusion x2]──> mesh with direction features + norm scalar
    ──[PCA decode + norm restore + entropy selection]──> pseudo patches
    ──[LLaVA generation]──> VQA answers
```

### Run (single scene)

```bash
SCENE_ID=scene0050_00 bash llm_inference/run_scene0050_mesh_vqa_c_route.sh
```

### Run (full ScanQA evaluation)

```bash
bash llm_inference/run_scanqa_mesh_vqa_full_c_route.sh
```

### Key steps (8 stages)

1. `prepare_scannet_vggt_subset.py` — Prepare ScanNet image subset
2. Inline script — Create symlinks and `train_list.txt`
3. `run_inference_fastvggt.py` — FastVGGT inference (100 frames)
4. `compute_splattalk_llava_dense_feature.py` — LLaVA feature extraction (normalized directions + L2 norms)
5. `pca_encoder_dense_feature.py` — PCA compression of direction features
6. `extract_mesh_mode.py --mode feature` — TSDF fusion (directions + norms separately)
7. `mesh_feature_vqa.py` — PCA decode, norm restoration, entropy-based pseudo patch selection, LLaVA generation
8. `evaluate_scanqa_em.py` + `scanqa_evaluator.py` — EM and official ScanQA metrics

### Outputs

```text
<scene>/vggt_results/                    # FastVGGT outputs
<scene>/llava_7b_norm/                   # LLaVA features and norms
<scene>/llava_norm/                      # PCA-compressed features
<scene>/mesh/fused_llava_*_dim48.npy     # Mesh-lifted features
outputs/scanqa_mesh_fastvggt_*/vqa/      # VQA predictions and evaluation
```

---

## Experimental Scripts

The `scripts/` directory contains testing and comparison experiments:

| Script | Purpose |
|--------|---------|
| `run_lerf_clip_compare_vggt_fastvggt.sh` | Compare VGGT vs FastVGGT for CLIP lifting |
| `run_clip_crossval.sh` | Cross-validate CLIP variants (OpenCLIP/MaskCLIP x crop/dense) |
| `clip_crossval_compute_features.py` | Feature extraction for cross-validation |
| `summarize_clip_crossval.py` | Summarize cross-validation results |
| `export_sam_object_geometry.py` | Export SAM-segmented object geometry |
| `export_selected_vertices.py` | Export selected mesh vertices |

## Citation

```bibtex
@article{semanticmesh2026,
  title={Semantic Mesh Reconstruction for Open-Vocabulary 3D Segmentation within One Minute},
  author={Anonymous},
  year={2026}
}
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party licenses.
