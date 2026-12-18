# Fast-VLA 昇腾训练与推理样例

Fast-VLA 是一种“一次思考”的视觉-语言-动作（VLA）模型：4B 视觉语言模型在每个回合只预填充一次，
其逐层 KV 缓存作为固定的任务记忆保留下来；之后每个动作块只运行一个轻量在线执行器，读取当前相机
视角与机器人状态、查询任务记忆并预测下一动作块。

- 论文：[Fast-VLA: You Only Think Once for Robot Manipulation](https://arxiv.org/abs/2610.21389)
- 代码：[Garfield-kh/FastVLA](https://github.com/Garfield-kh/FastVLA)
- 权重：[kehong/FastVLA-weights](https://huggingface.co/kehong/FastVLA-weights)

Fast-VLA 的昇腾实现已包含在上游仓库中。因此本样例不复制模型源码或补丁，只提供固定
版本的环境准备，以及训练、推理和 LIBERO 闭环评测的启动脚本。

## 固定版本

样例默认使用以下上游 commit，下文源码路径均相对该版本：

- [Garfield-kh/FastVLA](https://github.com/Garfield-kh/FastVLA)：`ad69ea0f32595801a015dfbd70fb77876d694752`
- [dexmal/opendm](https://github.com/dexmal/opendm)（DM0.5 模型类）：`e41e501`

## 模型流程

1. 冻结的 4B 视觉语言模型（DM0.5）读取任务指令与首帧多路相机图像，每回合预填充一次
   （`fastvla/vlm.py`）；逐层 KV 缓存经裁剪对齐后成为该回合的固定任务记忆
   （`fastvla/bank.py`，训练时离线预计算，LIBERO 为 bf16、RoboTwin 为 fp8），此后不再
   运行 VLM；
2. 每个动作块只运行在线执行器（`fastvla/model.py`）：DINOv2 编码当前各路视角，4 层解码器以
   cross-attention 查询任务记忆与视觉特征，一次前向回归出整个动作块（LIBERO 10 步、RoboTwin 2.0
   50 步，L1 回归，无去噪迭代），再按训练统计量反归一化下发。

训练只训练在线执行器（LIBERO 配置下可训练参数 184.7M），VLM 全程冻结，训练步读取预先构建好的
bank；发布的 checkpoint 可在昇腾上直接加载，无需转换。

## 昇腾执行路径

| 模块 | 昇腾上的实现 | 源码位置 |
|---|---|---|
| 语言塔注意力 | `flex_attention` 改为 `sdpa`（底层 `FlashAttentionScore`） | `fastvla/vlm.py` 的 `set_attention_implementation` |
| 视觉塔注意力 | `flash_attention_2` 改为 `sdpa` | `fastvla/vlm.py` |
| 任务记忆 cross-attention 的 mask | 物化为 `[B, 1, Sq, Skv]`，不使用 query 维广播 | `fastvla/model/cache_attn.py` |
| 设备与混合精度 | 检测到 `torch_npu` 时选择 `npu`，`torch.autocast(DEV_TYPE)` 下 bf16 | `fastvla/policy.py`、`scripts/train.py` |
| 多卡训练通信 | HCCL DistributedDataParallel | `scripts/train.py` |

## 环境准备

本样例在 Atlas A2（Ascend 910B3 64GB）单卡、CANN 8.5.2、Python 3.11、torch / torch_npu /
torchvision 2.10.0 / 2.10.0 / 0.25.0、transformers 5.3.0 下验证。torch 请使用 2.10.0：2.11.0 的
aarch64 wheel 是 CUDA 构建版本，导入时会报 `libcublasLt.so.*[0-9] not found`。

模型侧与仿真侧使用两个独立的 Python 环境，通过本地 TCP socket 通信。模型侧环境在 cann-recipes
仓库根目录执行：

```bash
conda create -n fastvla python=3.11 -y
conda activate fastvla
pip install torch==2.10.0 torch_npu==2.10.0 torchvision==0.25.0
source /usr/local/Ascend/ascend-toolkit/set_env.sh
./manipulation/fastvla/src/scripts/setup.sh
```

`setup.sh` clone 并固定两个上游仓库、安装平台无关依赖（含 `pyyaml`，`torch_npu` 在导入时需要
它但未声明为依赖），并检查 `torch`、`torch_npu` 和 OpenDM 的导入以及 NPU 设备是否可用（不可用时报错退出，需先 source CANN 的 `set_env.sh`）。上游仓库默认 clone 到
cann-recipes 仓库的同级目录（`workspace/{cann-recipes-embodied-ai,FastVLA,opendm}`），已有本地
checkout 时用 `FASTVLA_ROOT` 和 `OPENDM_ROOT` 指定，后续所有脚本同样接受 `FASTVLA_ROOT`。

仿真侧环境按 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 官方说明安装（无 GPU
图形栈的主机需要 `libosmesa6`），无需安装本仓库或 Fast-VLA 的任何内容。所有脚本都支持
`DRY_RUN=1`（含 `setup.sh`），只打印将要执行的命令而不实际执行；单卡任务用 `ASCEND_RT_VISIBLE_DEVICES` 指定昇腾设备。

## 数据与权重

按上游 [docs/TRAINING.md](https://github.com/Garfield-kh/FastVLA/blob/main/docs/TRAINING.md) 索引
示教数据，并在上游 `configs/libero.yaml`（或 `configs/robotwin.yaml`）中填写 `data_dir`、`bank`、
`backbone` 等路径。数据集以 LIBERO / RoboTwin 2.0 官方说明为准，本仓库不提供数据集。权重目录
默认为 `<FastVLA>/checkpoints`，可用 `CKPT_ROOT` 覆盖：

```bash
hf download kehong/FastVLA-weights --local-dir <FastVLA>/checkpoints
# 或只下载其中一个：--include "fastvla-libero/*"
```

- `fastvla-robotwin`：RoboTwin 2.0，27,500 条示教，272M；
- `fastvla-libero`：LIBERO Spatial / Object / Goal / Long，2,000 条示教，185M。

冻结的 DM0.5 视觉语言模型（`Dexmal/DM05-libero`、`Dexmal/DM05-robotwin2`）首次使用时从
Hugging Face Hub 下载，revision 固定在上游配置和各 checkpoint 的 `config.json` 中。

## 训练

`run_train.sh` 先构建任务记忆 bank（VLM 冻结，首帧缓存每条回合只需预计算一次）并做全量校验，再训练在线执行器：

```bash
CONFIG=<FastVLA>/configs/libero.yaml OUTPUT=<FastVLA>/runs/libero NPUS=1 \
  ./manipulation/fastvla/src/scripts/run_train.sh
```

bank 预期输出 `[bank] OK: <N> episodes, L=..., bf16, {...}`。分片规模与精度由上游 `scripts/build_bank.py` 决定（完整 LIBERO 为 2 片 × 1,000 回合，完整 RoboTwin 2.0 为 22 片 × 1,250 回合）。默认会按数据集实际回合数依次构建全部缺失分片（已存在的 `shard_*.pt` 由上游自动跳过），全部完成后再统一执行 `--check` 并启动训练；若只想先完成全部 bank 构建与校验，可传 `BANK_ONLY=1`。

如需多卡并行构建分片，请为每个分片分配一张昇腾卡并同时指定 `BANK_ONLY=1` 与 `SHARD=<id>`（只构建该分片后退出，不提前执行全量校验或训练），全部完成后再用 `SKIP_BANK=1` 统一校验并启动训练，例如 LIBERO 两卡并行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 CONFIG=<FastVLA>/configs/libero.yaml BANK_ONLY=1 SHARD=0 \
  ./manipulation/fastvla/src/scripts/run_train.sh &
ASCEND_RT_VISIBLE_DEVICES=1 CONFIG=<FastVLA>/configs/libero.yaml BANK_ONLY=1 SHARD=1 \
  ./manipulation/fastvla/src/scripts/run_train.sh &
wait
CONFIG=<FastVLA>/configs/libero.yaml OUTPUT=<FastVLA>/runs/libero NPUS=1 SKIP_BANK=1 \
  ./manipulation/fastvla/src/scripts/run_train.sh
```

RoboTwin 2.0 的 22 个分片（`0`–`21`）可按同样方式分批并行（每张卡同一时间构建一个分片）。`NPUS=1` 启动单进程训练，`NPUS>1` 用 `torchrun` 启动 HCCL DDP。上游配置项通过透传参数覆盖，例如 `--log-every 10 --set steps=200 warmup=20`。训练日志写入 `$OUTPUT/train.log`，checkpoint 按上游 `save_every` 以发布格式保存，可直接被策略服务加载。

## 推理

`run_infer.sh` 启动策略服务（默认加载 `fastvla-libero`，监听 `127.0.0.1:8765`）；`CHECK=1`
则改为运行上游 `tests/test_reference.py` 做安装自检：

```bash
CKPT_ROOT=<FastVLA>/checkpoints CHECK=1 ./manipulation/fastvla/src/scripts/run_infer.sh
MODEL=<FastVLA>/checkpoints/fastvla-libero PORT=8765 \
  ./manipulation/fastvla/src/scripts/run_infer.sh
```

自检打印每次调用的 `max|diff|` 与最后一行 `PASS`。服务就绪后打印一行
`[serve] {...} listening on 127.0.0.1:8765`，仿真器通过本地 socket 与之通信：`reset` 开始新回合，
`act` 返回一个动作块。模型侧环境里也可以直接调用 `fastvla.policy.FastVLAPolicy`。

## 评测

先按上一节启动策略服务，再在仿真侧环境中运行评测客户端。完整协议为 4 个 suite × 10 个任务 ×
50 个初始状态 = 2,000 个回合：

```bash
SUITES="libero_spatial libero_object libero_goal libero_10" TRIALS=50 PORT=8765 \
OUTPUT=<FastVLA>/results/libero ./manipulation/fastvla/src/scripts/run_eval.sh
```

结果写入 `$OUTPUT/result_<suite>.json` 和 `trials_<suite>.csv`。各 suite 的步数上限分别为
220 / 280 / 300 / 520，由上游客户端按协议设置。评测脚本会设置 `MUJOCO_GL=osmesa` 和
`PYOPENGL_PLATFORM=osmesa`；纯 CPU 软件渲染下耗时主要在渲染上，提高吞吐靠多进程并行。

## 实测性能

Ascend 910B3 单卡。数值一致性由上游 `tests/test_reference.py` 用真实观测与发布权重记录的
参考动作比对，判据为相对动作幅值 2e-2：`fastvla-libero` 两次调用的 `max|diff|` 为
3.24e-03 / 3.91e-03，`fastvla-robotwin` 为 9.21e-03 / 7.96e-03，结果 `PASS`。

推理（batch 1，计时前后 `torch.npu.synchronize()`，预热 10 次、计时 50 次，6 个独立进程均值的
平均；摊销值按 `(N_ep·prefill + Σ⌈s_i/exec⌉·actor) / Σs_i` 计算）：

| 指标 | RoboTwin 2.0（3 路相机，chunk 50） | LIBERO（2 路相机，chunk 10） |
|---|---:|---:|
| VLM 预填充（ms） | 262.03 | 246.05 |
| 执行器，每动作块（ms） | 97.38 | 74.74 |
| 摊销到每个环境步（ms/step） | 3.230 | 9.078 |
| 在线常驻显存（GiB） | 1.229 | 0.879 |

单路策略服务常驻显存约 18 GiB（4B VLM 以 bf16 全程留在卡上）。训练（LIBERO 配置，batch 32、k 4、
lr 3e-4、bf16 autocast）稳态 0.848 s/step（中位 0.861，p90 0.893），峰值显存 `max_allocated` /
`max_reserved` 为 23.6 / 26.5 GiB，bank 构建（50 条回合、L=571、bf16）22 s；200 步短跑中归一化
动作的 L1 loss 从 3.21 降到 0.25。

## 验证建议

1. 执行 `setup.sh`，确认 `torch`、`torch_npu` 和 OpenDM 均可导入且 NPU 设备可用；
2. 用 `CHECK=1 run_infer.sh` 做安装自检，确认 `max|diff|` 在判据内且结果为 `PASS`；
3. 各脚本先用 `DRY_RUN=1` 检查路径与最终命令；
4. 短跑训练（`--set steps=200`）确认 loss 稳定下降并保存 checkpoint，记录稳态 step 时间与峰值显存；
5. 以 `TRIALS=1` 跑少量回合打通闭环评测，再按完整协议统计成功率。

## 目录说明

```text
manipulation/fastvla/
├── README.md
└── src/scripts/
    ├── setup.sh       # clone 并固定上游、安装依赖、检查昇腾运行时
    ├── run_train.sh   # 构建/校验任务记忆 bank，单卡或 HCCL 多卡训练
    ├── run_infer.sh   # 策略服务，CHECK=1 为安装自检
    └── run_eval.sh    # LIBERO 闭环评测客户端
```
