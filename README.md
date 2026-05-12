# Semantic Mesh Reconstruction for Open-Vocabulary 3D Segmentation within One Minute

This repository contains the implementation for **Semantic Mesh Reconstruction for Open-Vocabulary 3D Segmentation within One Minute**. The project reconstructs an explicit 3D mesh whose vertices carry semantic attributes, enabling open-vocabulary 3D segmentation without per-scene optimization.

The codebase is organized around two pipelines:

- **CLIP lifting**: reconstructs a semantic mesh with vertex-wise CLIP language features for open-vocabulary text querying.
- **SAM lifting**: reconstructs a mesh with vertex-wise instance/object mask attributes using SAM and DEVA.

The implementation builds on VGGT for fast feed-forward geometry, TSDF fusion for mesh reconstruction, MaskCLIP/MobileSAM/DEVA for 2D semantic signals, and PyTorch3D for mesh-to-image rendering during evaluation.

## Method Overview

Given sparse multi-view RGB images, the pipeline:

1. Runs **VGGT** to estimate depth maps, camera intrinsics, camera poses, and RGB frames for fusion.
2. Extracts 2D semantic information:
   - CLIP branch: object-aware MaskCLIP features from RGB frames.
   - SAM branch: DEVA-tracked SAM instance masks.
3. Compresses or converts 2D semantic attributes:
   - CLIP branch: PCA compresses 512-D CLIP features to a compact feature space.
   - SAM branch: tracked object IDs are converted to one-hot masks.
4. Projects dense semantic maps into TSDF fusion and extracts a semantic mesh.
5. Evaluates by rendering semantic mesh attributes back to 2D and computing mIoU.

## Repository Layout

```text
.
├── run_clip_reconstruct.sh      # CLIP semantic mesh reconstruction
├── run_sam_reconstruct.sh       # SAM/DEVA instance mesh reconstruction
├── run_eval.sh                  # Evaluation for clip or sam mode
├── run_inference.py             # VGGT geometry inference
├── extract_mesh_mode.py         # TSDF fusion with RGB/feature/mask attributes
├── clip_lifting/                # CLIP feature extraction, PCA, projection, rendering
├── sam_lifting/                 # SAM one-hot conversion and SAM mask rendering
├── eval/                        # mIoU evaluation scripts
├── vggt/                        # Vendored VGGT model code used by this pipeline
├── submodules/
│   └── Tracking-Anything-with-DEVA/
│       ├── deva/
│       ├── demo/batch_process_lerf.py
│       ├── saves/               # local checkpoints, ignored by Git
│       └── Grounded-Segment-Anything/segment_anything/
├── data/README.md               # Dataset layout instructions
├── docs/
│   ├── WEIGHTS.md
│   └── Semantic_Mesh_Reconstruction_for_Open-Vocabulary_3D_Segmentation_within_One_Minute.pdf
├── environment.yml
├── requirements.txt
└── THIRD_PARTY_NOTICES.md
```

## Environment

The tested environment uses Python 3.10, CUDA 12.1, PyTorch 2.3.1, torchvision 0.18.1, and PyTorch3D 0.7.8.

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate semantic-mesh
pip install -r requirements.txt
```

If PyTorch3D installation fails, install it using the wheel or conda package matching your PyTorch/CUDA version, then rerun:

```bash
pip install -r requirements.txt
```

## Checkpoints

Large model checkpoints are not tracked by Git. See [docs/WEIGHTS.md](docs/WEIGHTS.md) for the expected checkpoint locations.

At runtime, VGGT downloads its checkpoint from Hugging Face through `torch.hub.load_state_dict_from_url` unless already cached.

DEVA/SAM checkpoints should be placed under:

```text
submodules/Tracking-Anything-with-DEVA/saves/
```

Expected files:

```text
DEVA-propagation.pth
mobile_sam.pt
sam_vit_h_4b8939.pth
```

## Data Layout

Place datasets under `data/` using this structure:

```text
data/
  lerf_ovs/
    figurines/
      images/
      train_list.txt
      test_list.txt
      clip/gt_clip/       # required for CLIP evaluation
      sam/gt_sam/         # required for SAM evaluation
    ramen/
    teatime/
    waldo_kitchen/
```

For 3D-OVS, use the same per-scene structure under:

```text
data/3D_OVS/<scene>/
```

Generated folders such as `vggt_results/`, `clip/`, `sam/`, `mesh/`, reports, rendered features, and evaluation outputs are ignored by Git.

## CLIP Lifting Pipeline

Run the full CLIP semantic mesh reconstruction pipeline:

```bash
conda activate semantic-mesh
cd /path/to/Semantic_mesh

bash run_clip_reconstruct.sh
```

By default, the script processes LERF-OVS scenes:

```text
figurines ramen teatime waldo_kitchen
```

Override dataset root and scene list:

```bash
BASE_OUTPUT_DIR=/path/to/data/lerf_ovs \
DATASET_NAMES="figurines ramen" \
bash run_clip_reconstruct.sh
```

Main stages:

```text
run_inference.py
clip_lifting/compute_obj_feature.py
clip_lifting/pca_encoder_obj.py
clip_lifting/feature_projection.py
extract_mesh_mode.py --mode feature
```

Main outputs:

```text
data/<dataset>/<scene>/vggt_results/
data/<dataset>/<scene>/clip/language_features/
data/<dataset>/<scene>/clip/pca_encode_features_dim48/
data/<dataset>/<scene>/clip/dense_features_dim48/
data/<dataset>/<scene>/mesh/fused_mesh_feature_dim48.ply
data/<dataset>/<scene>/mesh/fused_feature_attributes_dim48.npy
```

## SAM Lifting Pipeline

Run the SAM/DEVA instance mesh reconstruction pipeline:

```bash
conda activate semantic-mesh
cd /path/to/Semantic_mesh

bash run_sam_reconstruct.sh
```

Main stages:

```text
submodules/Tracking-Anything-with-DEVA/demo/batch_process_lerf.py
sam_lifting/convert_ids_to_onehot.py
extract_mesh_mode.py --mode mask
```

Main outputs:

```text
data/<dataset>/<scene>/sam/object_mask/
data/<dataset>/<scene>/sam/object_mask_onehot/
data/<dataset>/<scene>/mesh/fused_mesh_mask.ply
data/<dataset>/<scene>/mesh/fused_mask_attributes.npy
```

## Evaluation

Evaluate CLIP lifting:

```bash
bash run_eval.sh clip
```

Evaluate SAM lifting:

```bash
bash run_eval.sh sam
```

CLIP evaluation renders mesh features to 2D and computes prompt-wise IoU against `clip/gt_clip`.

SAM evaluation renders mesh object IDs to 2D and computes IoU against `sam/gt_sam`.

Reports are saved under:

```text
data/<dataset>/reports_clip1/reports_pca_48/eval_report.txt
data/<dataset>/reports_sam/reports/
```

## Tested Results

On LERF-OVS with PCA dimension 48, the clean project pipeline was tested on:

```text
figurines
ramen
teatime
waldo_kitchen
```

CLIP evaluation mIoU:

```text
figurines      0.3931
ramen          0.4764
teatime        0.5769
waldo_kitchen  0.3703
overall avg    0.4542
```

The SAM reconstruction branch also completed successfully on all four scenes and produced `fused_mesh_mask.ply` and `fused_mask_attributes.npy`.

## Notes

- The smoothing step in `run_clip_reconstruct.sh` is currently present but commented out.
- `run_sam_reconstruct.sh` assumes VGGT outputs already exist. In the current script, the VGGT inference line is intentionally commented because the CLIP pipeline or a prior run can generate `vggt_results/`.
- `sam_lifting/render_sam_mask.py` contains dataset-specific prompt-to-ID mappings for LERF-OVS and 3D-OVS scenes.
- Gurobi is optional for DEVA consensus. If unavailable, DEVA falls back to its non-Gurobi path.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@article{semanticmesh2026,
  title={Semantic Mesh Reconstruction for Open-Vocabulary 3D Segmentation within One Minute},
  author={Anonymous},
  year={2026}
}
```

Also cite the third-party projects listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
