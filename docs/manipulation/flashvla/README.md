# FlashVLA 加速算子与性能测试

[返回部署指南](../../../manipulation/flashvla/README.md)

默认推理启用 RoPE 优化。这里介绍如何在同一张 NPU 上关闭优化、比较数值和测量时延。仅验证默认输出时，按部署指南运行一次即可。

先在容器内按部署指南准备好模型和回放输入。以下命令沿用 `SAMPLE`、`WORK` 和 `PHYSICAL_NPU`，每次回放请使用新的输出目录。

## 功能适配

FlashVLA 源码按固定版本安装，适配代码在运行时增加 NPU 设备支持和可选算子替换，沿用发布 checkpoint 与流式解码方法。

- `npu_runtime.py` 为 LeRobot 的设备检查与 safe-dtype 工具增加 NPU 支持，关闭 HF32 matmul/conv。
- `common.py` 在 `npu:0` 加载原生 BF16/FP32 混合参数，检查源码版本、权重文件和各精度的参数数量，保留原有 FP32 归一化、旋转和动作路径。
- 固定配置采用 eager，关闭 compile、QKV 和 gate/up 融合；保留原有的视觉注意力实现、streaming buffer、reset 与动作队列。
- 预处理和动作反归一化复用 checkpoint 的官方 processor；`select_action()` 保留上游冷启动动作策略。接入示例见 [README](../../../manipulation/flashvla/README.md#接入自己的程序)。

## 算子配置

`baseline` 不替换模型算子。`rope` 与 `rms_rope` 在加载后、首次推理前替换指定模块的 forward，调用现有 torch-npu/CANN 算子，不新增底层算子。

### RoPE

原版通过多次 tensor 运算实现 RoPE。可选路径保留 `cos_sin_cache` 和 FP32 旋转语义，将 Q/K heads 合并后调用 `npu_rotary_mul`，再恢复各自 dtype 与布局。其目的是将旋转计算交给现有融合算子，保持缓存与位置索引行为。

### RMSNorm + RoPE

在 RoPE 路径上，将 RMS reduction 替换为 `npu_rms_norm`。输入先按上游行为转为 FP32，保留 Gemma 的 `1 + weight`、AdaRMS 条件 dense 及逐 token scale/shift/gate，最后恢复输入 dtype。

## 在同一张卡上比较输出

### 生成未替换算子的 FlashVLA 参考输出

这里的 `baseline` 是未替换算子的 FlashVLA，仍采用流式解码。`--physical-device` 记录容器启动时选择的物理卡，推理使用容器内的 `npu:0`。

```bash
: "${PHYSICAL_NPU:?请先按部署指南第 1 节启动单卡容器}"
# 在容器内使用逻辑卡 0。
export ASCEND_RT_VISIBLE_DEVICES=0
(
set -e
python "$SAMPLE/src/run_replay.py" \
  --checkpoint "$WORK/assets/checkpoint" --fixtures "$WORK/fixtures" \
  --variant baseline --physical-device "$PHYSICAL_NPU" --output "$WORK/baseline"

python - <<'PY'
import json, os
from pathlib import Path
result = json.loads((Path(os.environ["WORK"]) / "baseline/manifest.json").read_text())
print(result["status"], result["calls"])
PY
)
```

预期输出为 `complete {'continuous': 648, 'snapshot_local': 239}`。动作和 action buffer 保存在同目录的 `.safetensors` 文件中。

### 与默认 RoPE 配置比较

在同一张卡上执行以下命令，使用上一步的结果作为参考。

```bash
python "$SAMPLE/src/run_replay.py" \
  --checkpoint "$WORK/assets/checkpoint" --fixtures "$WORK/fixtures" \
  --variant rope --reference "$WORK/baseline" \
  --physical-device "$PHYSICAL_NPU" --output "$WORK/rope-comparison"
```

打开 `$WORK/rope-comparison/manifest.json`。当 `status` 为 `complete` 且 `numerical_gate_passed` 为 `true` 时，四项最大绝对差均不超过 `1e-5`。具体误差见 `max_abs_delta`。

`run_replay.py` 用两种方式检查同一模型的流式推理。`continuous` 让各配置沿用自己的 action buffer，观察差异如何随连续调用传播。`snapshot_local` 在选定的调用前恢复原版的 action buffer 和 step counter，比较同一起点下的单次推理结果。

### 记录 RMSNorm 与 RoPE 组合误差（可选）

组合配置在示例数据上超过了上述阈值。以下命令用于查看误差，`complete_comparison_only` 表示比较已完成。是否通过阈值请查看 `numerical_gate_passed`。

```bash
python "$SAMPLE/src/run_replay.py" \
  --checkpoint "$WORK/assets/checkpoint" --fixtures "$WORK/fixtures" \
  --variant rms_rope --reference "$WORK/baseline" --comparison-only \
  --physical-device "$PHYSICAL_NPU" --output "$WORK/rms-rope-diagnostic"
```

## 固定输入回放验证

`run_replay.py` 使用同一套推理逻辑，分别检查连续调用和单次调用的误差。

- `continuous` 沿用各配置上一步产生的 action buffer，观察误差如何随调用传播。
- `snapshot_local` 在指定步骤恢复原版的 action buffer 和 step counter，让各配置从相同状态开始计算。

在单张 Ascend 910B3 上使用 CANN 9.0.0、PyTorch 和 torch-npu 2.10.0。三种配置采用相同的模型权重、输入、噪声和初始 action buffer。每种配置覆盖 40 个任务，共 648 次连续调用、239 次快照调用。下表是相对原版的最大绝对差。

| 配置 | continuous 动作 | continuous buffer | snapshot_local 动作 | snapshot_local buffer | 回放状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | — | — | — | — | complete，生成参考 |
| rope | 0 | 0 | 0 | 0 | complete，与参考逐位一致 |
| rms_rope | 0.023979664 | 0.059482336 | 0.018503189 | 0.055217594 | complete_comparison_only，保留差异 |

表中的动作是归一化动作 `normalized_action`，buffer 是每次调用后的完整 `buffer_after`。四项最大绝对差均不超过 `1e-5` 才算通过。`--comparison-only` 允许脚本保存超出阈值的结果，实际判定见 `numerical_gate_passed`。这些数据只反映固定输入下的模型输出和状态，闭环任务成功率需要另行评估。

FlashVLA 源码版本为 `4848af839a7e7bca3c816aef6054127720bd03ab`，checkpoint SHA256 为 `695633ffe42309100111013d62b4053a1e5b1b4df5a809e883a0104340a06308`，回放输入清单 SHA256 为 `97bd46d39804b9206f32eb715dc38223c59c3b7d8c94b402911cdec7755640a8`。计时与数值回放均沿用原生 BF16/FP32 混合参数，关闭 HF32、compile、QKV 和 gate/up 融合。

## 比较两种配置的时延

以下命令在同一张卡上比较原版和 RoPE 的 `predict_action_chunk()` 时延。每轮启动两个进程，轮流让原版或 RoPE 先运行。尽量选择空闲的卡，运行期间避免启动其他计算任务。

每个进程执行 648 次调用，去掉 120 次冷启动和接下来 120 次非冷启动调用，统计剩余 408 次。输入已在 NPU 上，计时前后各同步一次设备。

```bash
: "${PHYSICAL_NPU:?请先按部署指南第 1 节启动单卡容器}"
export ASCEND_RT_VISIBLE_DEVICES=0
(
set -e
TIMING_DIR=$(mktemp -d "$WORK/timing.XXXXXX")
for i in $(seq 1 10); do
  if [ $((i % 2)) -eq 1 ]; then first=baseline; second=rope; else first=rope; second=baseline; fi
  for pos in 1 2; do
    [ "$pos" = 1 ] && variant="$first" || variant="$second"
    python "$SAMPLE/src/run_timing.py" \
      --checkpoint "$WORK/assets/checkpoint" --fixtures "$WORK/fixtures" \
      --variant "$variant" --physical-device "$PHYSICAL_NPU" \
      --round-label "r$(printf '%02d' "$i")" --position "$pos" \
      --output "$TIMING_DIR/r$(printf '%02d' "$i")-$variant"
  done
done

python "$SAMPLE/src/summarize_timing.py" \
  --runs "$TIMING_DIR"/r*-baseline "$TIMING_DIR"/r*-rope \
  --output "$TIMING_DIR/summary.json"
echo "$TIMING_DIR/summary.json"
)
```

打开最后打印的 `summary.json` 查看结果。

- `latency_reduction_percent` 为相对原版的平均时延降幅，正值表示更快。
- `pooled_latency` 给出各配置的样本数、P50 和 P95。逐次耗时见每个运行目录下的 `calls.json`。
- `separates_variants=false` 表示这几轮测量不足以区分两种配置的速度。输出精度请用上面的同卡回放检查。

## 模型调用时延

计时从输入和噪声已准备好、数据已在 NPU 上时开始。用 `perf_counter_ns` 记录一次 `predict_action_chunk()` 的耗时，调用前后都同步 NPU。文件读写、图像预处理、动作反归一化和仿真耗时另计。

每个进程运行 40 个 episode，共 648 次调用。每个 episode 前 3 次用于填充 action buffer，共排除 120 次。再跳过 120 次预热调用，统计后续 27 个 episode 的 408 次调用。每轮每种配置各用一个新进程，交替执行顺序。测试前后各观察至少 30 秒，只纳入两个时段平均 AI Core 占用率都不超过 5% 的记录。运行期间仍可能受到其他进程影响。

复现步骤见[比较两种配置的时延](#比较两种配置的时延)。以下两组测试分别使用同组原版耗时计算降幅。

### 原版与 RoPE 对比

2026-12-04 测试 10 轮，每种配置统计 4,080 次调用。

| 配置 | 均值 ms | P50 ms | P95 ms | 相对 baseline 时延下降 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 133.7062 | 131.9525 | 149.6205 | — |
| rope | 127.0344 | 125.4458 | 140.6308 | 4.9899% |

单次调用平均节省 6.67 ms。按完整配对轮次进行 20,000 次 bootstrap 重采样，原版与 RoPE 的平均时延比为 1.05252，95% 区间为 [1.02275, 1.08428]。

### 三种配置对比

2026-12-14 在相同设备上测试两轮。第一轮按表中顺序执行，第二轮反序。每种配置统计 816 次调用，单位为 ms。P50 取全部有效调用的中位数，P95 取升序第 `floor(0.95 × 样本数)` 个值。

| 配置 | 第一轮均值 | 第二轮均值 | 合并均值 | P50 | P95 | 均值较 baseline 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 125.9542 | 141.1206 | 133.5374 | 131.7191 | 148.0833 | — |
| rope | 124.3922 | 128.2044 | 126.2983 | 124.3058 | 144.8900 | 5.42% |
| rms_rope | 123.2184 | 131.2871 | 127.2528 | 125.7182 | 141.9649 | 4.71% |

在 RoPE 的基础上再替换 RMSNorm，第一轮快 1.17 ms，第二轮慢 3.08 ms，合并均值高 0.76%。两轮结果未显示稳定的额外收益。

## 单算子精度与性能参考

在一张 Ascend 910B3 上使用 CANN 9.2.1、PyTorch 2.14.0、torch-npu 2.14.0，对固定随机 BF16 输入分别运行原版与替换后的 forward。RoPE 的 Q/K 形状为 `[1,8,40,256]`、`[1,1,40,256]`，使用 FP32 旋转缓存。两种归一化的输入均为 `[1,40,1024]`，AdaRMS 的条件输入为 `[1,1024]`。分别比较 RoPE 的 Q/K、RMSNorm 输出、AdaRMS 输出及 gate 的最大绝对差。

| forward | 原版 (ms/次) | 替换后 (ms/次) | 最大绝对差 |
| --- | ---: | ---: | ---: |
| RoPE | 0.5505 | 0.4338 | Q、K 均为 0 |
| RMSNorm | 0.2625 | 0.2022 | 0 |
| AdaRMS | 0.4273 | 0.4023 | 输出、gate 均为 0 |

在准备好环境的容器内运行 `python "$SAMPLE/src/bench_operators.py"`。每个实现预热 20 次，再交替顺序测 10 组，每组连续调用 100 次，在组前后同步 NPU。表中为各组平均每次墙钟耗时的中位数，含 Python 调度与张量布局转换。这些数据仅覆盖给定输入形状和软件版本。模型整网流式推理时延需单独测量。

源码、模型和数据许可见 [third_party.md](third_party.md)。
