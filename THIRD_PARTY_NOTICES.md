# Third-Party Notices

This repository vendors or depends on several research codebases and model checkpoints.

## VGGT

The `vggt/` directory is derived from VGGT: Visual Geometry Grounded Transformer.

- Project: https://github.com/facebookresearch/vggt
- License: see `LICENSE_VGGT.txt`

Please follow the VGGT license and checkpoint terms for your use case.

## Tracking Anything with DEVA

The `submodules/Tracking-Anything-with-DEVA/deva/` code and `demo/batch_process_lerf.py` are derived from Tracking Anything with DEVA.

- Project: https://github.com/hkchengrex/Tracking-Anything-with-DEVA
- License: see `submodules/Tracking-Anything-with-DEVA/LICENSE.md`

DEVA checkpoint files are not tracked by Git.

## Segment Anything

The Segment Anything implementation used by DEVA is vendored under:

```text
submodules/Tracking-Anything-with-DEVA/Grounded-Segment-Anything/segment_anything/
```

- Project: https://github.com/facebookresearch/segment-anything

SAM checkpoint files are not tracked by Git.

## Other Dependencies

This project also depends on PyTorch, PyTorch3D, Open3D, trimesh, MaskCLIP, MobileSAMV2, scikit-learn, scipy, OpenCV, and related Python packages. See `environment.yml` and `requirements.txt`.
