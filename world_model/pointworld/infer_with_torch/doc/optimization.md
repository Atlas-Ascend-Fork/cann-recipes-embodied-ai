# PointWorld on Ascend

English | [简体中文](optimization_zh.md)

Both profiles use the public DrivingSDK sparse convolution, scatter and Hilbert
implementations, TorchNPU fusion attention, and NpuFusedAdamW. The Ascend PTv3
M1 recipe groups points differently, so this recipe keeps PointWorld's M2
lexicographic pooling and serialized patch membership. The checkpoint loader
converts only sparse convolution weights to the DrivingSDK layout.

The optimized profile adds these changes:

- Prepare the attention padding maps once per point set. Reuse sparse neighbor
  maps when a block replaces features without changing indices or their order.
- Share the DINO rotary tables during evaluation. During training, share the
  coordinate grid and keep each block's independent augmentation draws.
- Project the DINO token grid before sampling it at each point. For the Small
  checkpoint this samples 128 channels instead of 4,096. Existing points unseen
  by every camera still receive the projection bias. Padded points stay zero.
- Use TorchNPU's fused AdamW update and combine repeated metric reads. Keep the
  released loss, optimizer state, and metrics so both profiles can use the same
  input and checkpoint.
- Evaluate the same Huber expression with device operations. In the validated
  TorchNPU 2.7.1.post8 environment, the public `HuberLoss` forward/backward falls
  back to CPU; the optimized path avoids that transfer. Component tests compare
  the expression's value and derivative with PyTorch.

Use the [run command](../../README.md#run) with both profiles on the same batch.
The runner times resident batches after warmup. See the [validation
record](../../common/docs/VALIDATION.md) for the checked scope.

The Hilbert wrapper retains the pinned DrivingSDK kernel and its 32–512 launch
block bounds. Serialization depth 1–16 follows the released Morton lookup-table
range; the batch prefix starts at `3 * depth` because each xyz coordinate uses
`depth` bits. Robot action projections retain the released FP32 computation
before combining their embeddings. These choices preserve upstream behavior;
they are not additional performance measurements.
