# Data Layout

Place datasets under this directory using the scene layout expected by the
CLIP and SAM lifting pipelines:

```text
data/
  lerf_ovs/
    <scene>/
      images/
      train_list.txt
      test_list.txt
      clip/
        gt_clip/        # required for CLIP evaluation
      sam/
        gt_sam/         # required for SAM evaluation
  3D_OVS/
    <scene>/
      images/
      train_list.txt
      test_list.txt
      clip/
        gt_clip/
      sam/
        gt_sam/
```

The pipeline writes generated outputs inside each scene directory:

```text
vggt_results/
clip/
sam/
mesh/
```

These generated files are ignored by Git.
