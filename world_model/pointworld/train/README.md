# PointWorld training

English | [简体中文](README_zh.md)

Complete the [setup and three-update check](../README.md#run) first. Run
the trainer from the recipe directory with absolute paths to external inputs
and outputs. The launcher enters the PointWorld source tree so the released
robot assets and normalization paths resolve correctly.

```bash
python train/run.py --pointworld "$POINTWORLD_SRC" --device npu \
  --ascend-profile optimized --dinov3-repo "$DINOV3_SRC" \
  --domains droid --data_dirs "$DROID_WDS"
```

For fresh training, put the released DINOv3 ViT-L/16 weights under
`"$DINOV3_SRC/checkpoints"`. To resume from a complete PointWorld checkpoint,
add `--model_path "$CHECKPOINT" --dinov3-from-full-checkpoint`. The latter
loads the DINO weights from the full checkpoint. Keep the checkpoint's
normalization path and dataset domains when resuming.

The loader converts sparse weights and their AdamW moments to the DrivingSDK
layout. For the released optimizer state, it drops only empty legacy groups
and preserves the values of step counters when converting them to integers
for TorchNPU. See [validation](../common/docs/VALIDATION.md) for the checked
training and restore scope.

## Configuration sources

The trainer delegates to PointWorld's released `train.py` and `arguments.py`.
The resident-batch check reads the same learning rate, weight decay and
clipping defaults unless you override them.

| Setting | Released default | Checkpoint or recipe behavior |
| --- | --- | --- |
| AdamW learning rate / weight decay | `1e-4` / `0.01` | `base_lr` / `weight_decay` |
| Gradient clipping | L2, maximum `5.0` | `grad_clip_max_norm` |
| AdamW betas / epsilon / AMSGrad | `(0.9, 0.999)` / `1e-8` / `False` | TorchNPU public AdamW defaults |
| Huber delta / confidence threshold | `5.0` / `0.8` | Released parser |
| PTv3 size / predictor width | `base` / `256` | Small checkpoint uses `small` / `128` |
| PTv3 patch size / grid size | `256` / `0.015` | Restore checkpoint model contract |
| Maximum scene / robot points | `12000` / `500` | Restore checkpoint model contract |
| Batch size / epochs / workers | `22` / `200` / `16` | Set explicitly for the target machine |
| Normalization | `stats/droid` | Restore checkpoint model contract |

## Optimizer paths

Both profiles use `NpuFusedAdamW` and TorchNPU GradScaler. The optimized
profile adds a fused FP32 AdamW update and vector-norm clipping. It checks
the corresponding TorchNPU implementation independently for each path.
An unavailable path warns and uses the public TorchNPU operation.

With `--require-optimizer-fastpaths`, the resident training check requires
the fused AdamW and vector-norm paths on every update. The output reports
actual calls in `optimizer_fastpaths`.
