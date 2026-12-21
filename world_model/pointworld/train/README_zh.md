# PointWorld 训练

[English](README.md) | 简体中文

先完成[安装及三步训练检查](../README_zh.md#运行)。在本用例目录运行训练器，
数据、检查点和日志使用绝对路径。启动脚本进入 PointWorld 源码目录，以便解析
官方机器人资源和归一化文件的相对路径。

```bash
python train/run.py --pointworld "$POINTWORLD_SRC" --device npu \
  --ascend-profile optimized --dinov3-repo "$DINOV3_SRC" \
  --domains droid --data_dirs "$DROID_WDS"
```

开始新训练前，将官方 DINOv3 ViT-L/16 权重放在 `"$DINOV3_SRC/checkpoints"` 下。
从完整 PointWorld 检查点恢复时，添加
`--model_path "$CHECKPOINT" --dinov3-from-full-checkpoint`，从该检查点加载 DINO 权重，
并沿用其归一化路径和数据域。

加载器将稀疏权重及其 AdamW 矩转换为 DrivingSDK 布局。恢复官方优化器状态时，
仅移除旧版空参数组，步数计数器转换为 TorchNPU 所需的整数并保留原值。
已验证的训练和恢复范围见[验证说明](../common/docs/VALIDATION_zh.md)。

## 配置来源

训练器调用 PointWorld 官方 `train.py` 和 `arguments.py`。如无显式覆盖，
常驻批次检查也使用同一套学习率、权重衰减和裁剪默认值。

| 设置 | 官方默认值 | 检查点或用例的行为 |
| --- | --- | --- |
| AdamW 学习率 / 权重衰减 | `1e-4` / `0.01` | `base_lr` / `weight_decay` |
| 梯度裁剪 | L2，上限 `5.0` | `grad_clip_max_norm` |
| AdamW betas / epsilon / AMSGrad | `(0.9, 0.999)` / `1e-8` / `False` | TorchNPU 公开 AdamW 默认值 |
| PTv3 规模 / 预测器宽度 | `base` / `256` | Small 检查点使用 `small` / `128` |
| PTv3 patch / 网格大小 | `256` / `0.015` | 按检查点模型配置恢复 |
| 场景 / 机器人最大点数 | `12000` / `500` | 按检查点模型配置恢复 |
| 批大小 / 训练轮数 / 加载进程数 | `22` / `200` / `16` | 根据运行设备显式设置 |
| 归一化 | `stats/droid` | 按检查点模型配置恢复 |

## 优化器路径

两个配置均使用 `NpuFusedAdamW` 和 TorchNPU GradScaler。优化配置增加了 FP32
融合 AdamW 更新及向量范数裁剪，并分别检查两条路径对应的 TorchNPU 实现。
路径不可用时会提示原因，并调用公开的 TorchNPU 操作。

设置 `--require-optimizer-fastpaths` 后，常驻批次训练检查会要求每步均执行融合
AdamW 和向量范数裁剪。输出中的 `optimizer_fastpaths` 记录实际调用次数。
