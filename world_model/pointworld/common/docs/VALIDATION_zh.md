# PointWorld 验证

[English](VALIDATION.md) | 简体中文

## DROID 结果

在新建的 Python 环境中从锁定版本源码编译了 DrivingSDK。使用[用例说明](../../README_zh.md#运行)
中的命令，导出的 DROID 批次完成两次前向和三次训练更新。

两个配置均在单张 Ascend 910B3 上使用官方 Small/DROID 检查点，环境为 CANN 9.1.0、
PyTorch 2.7.1+cpu 和 TorchNPU 2.7.1.post8。评估的批大小为 1，随机种子为 42，
数据加载进程数为 0，并关闭编译。

| 官方评估指标 | 公开 NPU 基线 | 优化配置 |
| --- | ---: | ---: |
| `full_eval/test/filtered_l2_moved/mean` | 0.0358254679 | 0.0358370109 |
| 测试片段 / 帧数 | 49 / 539 | 49 / 539 |
| 置信度筛选后 / 受监督的预测点数 | 3,410,970 / 5,163,061 | 3,410,970 / 5,163,061 |

测试片段为 DROID flow 分片 `000000` 中符合官方测试 ID 且具有专家置信度的全部片段。

## 评估

使用[上游数据工具](https://github.com/NVlabs/PointWorld/tree/3872ec6ee73146aa671192ef79b5dfbedc0246e3)
准备 DROID WebDataset。保留官方测试划分，将 `expert_confidence-seed=42.h5` 放在
`"$DROID_WDS/test/"` 下。计算子集的置信度筛选指标时，选择该文件覆盖的测试片段。
按[用例说明](../../README_zh.md)设置相关路径。
复现本次子集时，从 DROID 数据包恢复 flow 分片 `000000`、相机数据和置信度文件。
使用去掉 `_flows` 后缀的 episode 文件名，运行上游完整性检查。
将[子集清单](../data/droid-shard-000000.json)传给
`convert_wds.py --domain droid --manifest`，选取 16 个训练片段和 49 个测试片段。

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

`-1` 表示评估所提供划分中的全部批次。官方评估脚本将指标写入 PointWorld 源码目录下的
`eval_logs/`。

## 组件测试

在 `common/` 下执行。两个参考路径使用未修改的锁定版本检出目录，两个 patched 路径
使用 `prepare.py` 处理过的检出目录。

```bash
python -m pytest tests --require-complete --run-npu \
  --pointworld-reference "$POINTWORLD_REFERENCE" --pointworld-patched "$POINTWORLD_SRC" \
  --dinov3-reference "$DINOV3_REFERENCE" --dinov3-patched "$DINOV3_SRC"
```

必需模式检查源码版本并要求完整测试套件通过。CPU 开发可省略
`--require-complete --run-npu`。涉及上游对照的测试需要提供相应源码路径。

## 常驻批次时延

此前在单张 Ascend 910B3 上，使用同一个已整理的 DROID 批次（批大小 1）和官方
检查点测量了两个配置。

| 20 次调用的中位数 | 公开 NPU 基线 | 优化配置 |
| --- | ---: | ---: |
| 完整前向 | 229.65 ms | 155.82 ms |
| 训练更新 | 411.05 ms | 296.85 ms |

在[运行命令](../../README_zh.md#运行)中设置
`--warmup 5 --iterations 20 --threads 4 --seed 919`，并为两个配置使用不同的输出文件。
测量公开训练基线时去掉 `--require-optimizer-fastpaths`。预热排除首次调用的初始化开销。
模型和批次放入设备后开始计时，计时包含设备同步。训练更新包含前向、损失、反向、
GradScaler、梯度裁剪和 AdamW。

运行推理时使用 `--save-prediction` 保存各配置的预测，再比较官方监督掩码内的差异。

```bash
python common/compare.py --public inference-public.pt --optimized inference-optimized.pt \
  --batch "$BATCH" --output accuracy.json
```
