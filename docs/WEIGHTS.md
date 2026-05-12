# Checkpoints

Large model checkpoints are intentionally not tracked by Git.

## VGGT

`run_inference.py` downloads VGGT weights automatically from:

```text
https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
```

The file is loaded through `torch.hub.load_state_dict_from_url`, so it will be cached by PyTorch after the first run.

## DEVA and SAM

The SAM lifting branch expects checkpoints under:

```text
submodules/Tracking-Anything-with-DEVA/saves/
```

Expected files:

```text
DEVA-propagation.pth
mobile_sam.pt
sam_vit_h_4b8939.pth
```

The original DEVA helper script can download these in a full DEVA checkout:

```bash
cd submodules/Tracking-Anything-with-DEVA
bash scripts/download_models.sh
```

This cleaned repository vendors only the DEVA code needed by the pipeline, so you may also place the checkpoint files manually in `saves/`.

## MaskCLIP and MobileSAMV2

The CLIP lifting branch uses `maskclip_onnx` and MobileSAMV2 through Torch Hub. The first run may download model assets into the local Torch cache:

```text
~/.cache/torch/
```

Network access is only required if the relevant assets are not already cached.
