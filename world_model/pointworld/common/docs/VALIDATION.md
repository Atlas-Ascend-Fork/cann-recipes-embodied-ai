# PointWorld validation

English | [简体中文](VALIDATION_zh.md)

## DROID results

The runtime was rebuilt in a fresh Python environment using the pinned DrivingSDK
sources. The exported DROID batch completed two forwards and three training
updates using the commands in the [recipe README](../../README.md#run).

Both profiles used the released Small/DROID checkpoint on one Ascend 910B3
with CANN 9.1.0, PyTorch 2.7.1+cpu and TorchNPU 2.7.1.post8. Evaluation
used batch size 1, seed 42, no dataloader workers and compilation disabled.

| Released evaluator | Public NPU | Optimized NPU |
| --- | ---: | ---: |
| `full_eval/test/filtered_l2_moved/mean` | 0.0358254679 | 0.0358370109 |
| Test clips / frames | 49 / 539 | 49 / 539 |
| Confidence-kept / supervised predictions | 3,410,970 / 5,163,061 | 3,410,970 / 5,163,061 |

The test clips are all clips in DROID flow shard `000000` that match the
released test IDs and have expert confidence.

## Evaluate

Prepare a DROID WebDataset using the
[upstream data tools](https://github.com/NVlabs/PointWorld/tree/3872ec6ee73146aa671192ef79b5dfbedc0246e3).
Keep the released test split and place `expert_confidence-seed=42.h5` in
`"$DROID_WDS/test/"`. For a filtered subset evaluation, include only test
clips covered by that file. Set the paths from the [recipe README](../../README.md).
To reproduce the recorded subset, restore flow shard `000000`, cameras and
confidence from the DROID package. Run the upstream integrity check on the
flow directory using episode filenames with the `_flows` suffix removed.
Use the [subset manifest](../data/droid-shard-000000.json) with
`convert_wds.py --domain droid --manifest` to select the 16 train and 49 test
clips.

```bash
export WANDB_MODE=disabled

for profile in public optimized; do
  python common/eval_npu.py --pointworld "$POINTWORLD_SRC" --device npu \
    --ascend-profile "$profile" --dinov3-repo "$DINOV3_SRC" \
    --dinov3-from-full-checkpoint --model_path "$CHECKPOINT" \
    --domains droid --data_dirs "$DROID_WDS" \
    --batch_size 1 --num_workers 0 --eval_num_workers 0 --seed 42 --disable_compile true \
    --eval_num_batches -1 --eval_skip_viz true --exp_name "droid-$profile"
done
```

`-1` evaluates all batches in the supplied split. The released evaluator
writes metrics under `eval_logs/` in the PointWorld source tree.

## Component tests

From `common/`, use pristine checkouts of the locked versions for the two
reference paths. Use the checkouts produced by `prepare.py` for the two patched paths.

```bash
python -m pytest tests --require-complete --run-npu \
  --pointworld-reference "$POINTWORLD_REFERENCE" --pointworld-patched "$POINTWORLD_SRC" \
  --dinov3-reference "$DINOV3_REFERENCE" --dinov3-patched "$DINOV3_SRC"
```

Required mode checks the source revisions and requires the entire suite to
pass. For CPU development, omit `--require-complete --run-npu`. Reference
checks require the corresponding source paths.

## Resident-batch timing

A previous run on one Ascend 910B3 measured both profiles on the same
collated DROID batch (batch size 1) and released checkpoint.

| Median over 20 calls | Public NPU | Optimized NPU |
| --- | ---: | ---: |
| Full forward | 229.65 ms | 155.82 ms |
| Training update | 411.05 ms | 296.85 ms |

Use the [run commands](../../README.md#run) with `--warmup 5 --iterations 20
--threads 4 --seed 919` and separate outputs for each profile. Remove
`--require-optimizer-fastpaths` when measuring the public training profile.
Warmup absorbs first-call setup. Timing starts after model and batch placement
and includes device synchronization. A training update includes forward,
loss, backward, GradScaler, clipping and AdamW.

Add `--save-prediction` to each inference command to inspect prediction
differences on released supervision masks:

```bash
python common/compare.py --public inference-public.pt --optimized inference-optimized.pt \
  --batch "$BATCH" --output accuracy.json
```
