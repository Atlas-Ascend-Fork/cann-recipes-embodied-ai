# 在昇腾 910B3 上运行 FlashVLA π0.5

给模型两路相机图像、机器人状态和一条任务指令，让它预测接下来 10 步的动作。这个样例使用录制好的 LIBERO 演示，一张 NPU 就能跑，无需机器人或仿真器。默认启用 RoPE 优化，推理结束后自动与参考动作对照。

## 为什么用 FlashVLA

如果机器人每执行 10 步就需要根据新画面调整动作，关键是**拿到下一段动作要等多久**。在 910B3 上，同样输出 10 步动作，π0.5 平均需要 580.58 ms，FlashVLA 填满 action buffer 后平均需要 134.25 ms。

常规 π0.5 从噪声开始，连续去噪多次，一次生成整段动作。[FlashVLA](https://z-lab.ai/projects/flashvla/) 把这些计算分摊到连续几次推理里。本样例同时维护 4 个处于不同去噪阶段的 action chunk，每个包含 10 步动作。每次调用利用新观测同时更新 4 个 chunk，action buffer 填满后，每轮只需一次去噪更新就能输出最早准备好的一段，再补入一段新噪声。

代价是启动时要填充 action buffer。重置后前 3 次 `predict_action_chunk()` 返回 `None`，第 4 次开始每次返回一段动作。频繁重置时，要把这段等待也算进去。下文给出[同卡实测](#和-π05-相比快多少)，帮助判断是否适合你的控制频率。

## 1. 准备主机

开始前请确认以下条件。

- 主机使用 Linux aarch64，已安装匹配的昇腾驱动和固件。执行 `npu-smi info` 能看到可用的 910B3，并且当前账号有 Docker 使用权限。
- 镜像包含 CANN 9.0.0 和 Python 3.11。另备一份完整的 aarch64 Python 3.12.15 安装目录，包含 `bin/python3.12` 和 `lib/`，下文将它挂载到容器的 `/opt/python312`。
- 主机已安装 Git，能访问 GitCode 并从 Quay 拉取容器镜像，容器可访问 GitHub、PyPI 和 Hugging Face。先在 [PaliGemma 页面](https://huggingface.co/google/paligemma-3b-pt-224)申请访问权限。这里只下载 tokenizer，无需下载 PaliGemma 权重。
- 在仓库外选择一个有足够空间的工作目录 `WORK`。虚拟环境、权重、演示数据和结果都会保存在这里。

模型参数约占 8.53 GB 显存，运行时还要预留计算和缓存空间。单独存放模型、演示数据、回放输入和虚拟环境约需 14 GiB 磁盘空间，建议为下载缓存和临时文件再留出余量。已验证的环境为 Ascend 910B3、CANN 9.0.0、Python 3.12、PyTorch 和 torch-npu 2.10.0。

### 在主机启动容器

以下命令在主机 Bash 中执行。已有样例代码时，直接进入包含 `manipulation/flashvla/` 的根目录，从 `export SAMPLE` 开始。先用 `npu-smi info` 选一张空闲卡，再把下方 `PHYSICAL_NPU` 和 `PYTHON312_ROOT` 改为实际值。

```bash
git clone --branch master --single-branch https://gitcode.com/cann/cann-recipes-embodied-ai.git
cd cann-recipes-embodied-ai
export SAMPLE="$PWD/manipulation/flashvla"
export WORK="$HOME/flashvla-npu-example"  # 选择仓库外的目录
export PHYSICAL_NPU=0  # 改为本机使用的物理卡编号
export PYTHON312_ROOT=/path/to/python-3.12.15
# 使用已验证的 CANN 9.0.0 镜像。
export IMAGE=quay.io/ascend/sglang@sha256:80b58058449c5a8e437e67cdff8e53cae0f7b8809ffd6125ea71e3faf5ccc3ea
export CONTAINER="${USER}-flashvla-replay-npu${PHYSICAL_NPU}"
(
set -e
test -f "$SAMPLE/src/rope_reference.json" || { echo "请确认当前目录包含 FlashVLA 样例"; exit 1; }
test -x "$PYTHON312_ROOT/bin/python3.12" || { echo "请检查 PYTHON312_ROOT"; exit 1; }
NPU_SMI=$(command -v npu-smi) || { echo "未找到 npu-smi"; exit 1; }
mkdir -p "$WORK/home" "$WORK/cache" "$WORK/log/ascend"
docker run -d --name "$CONTAINER" --user "$(id -u):$(id -g)" \
  --shm-size 8g --security-opt label=disable \
  --device "/dev/davinci${PHYSICAL_NPU}" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  --mount "type=bind,src=$PWD,dst=$PWD,readonly" \
  --mount "type=bind,src=$WORK,dst=$WORK" \
  --mount "type=bind,src=$PYTHON312_ROOT,dst=/opt/python312,readonly" \
  --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
  --mount "type=bind,src=$NPU_SMI,dst=/usr/local/bin/npu-smi,readonly" \
  -e SAMPLE -e WORK -e PHYSICAL_NPU \
  -e HOME="$WORK/home" -e USER -e LOGNAME="$USER" \
  -e XDG_CACHE_HOME="$WORK/cache" -e TORCHINDUCTOR_CACHE_DIR="$WORK/cache/torchinductor" \
  -e ASCEND_WORK_PATH="$WORK" -e ASCEND_PROCESS_LOG_PATH="$WORK/log/ascend" \
  -e ASCEND_VISIBLE_DEVICES="$PHYSICAL_NPU" -e ASCEND_RT_VISIBLE_DEVICES=0 \
  --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
docker exec -it "$CONTAINER" /bin/bash
)
```

容器内的 `npu:0` 对应主机的 `PHYSICAL_NPU`。仓库只读挂载，`WORK` 可读写，路径与主机一致。驱动安装在其他目录时，请同步调整挂载源路径。

## 2. 在容器内安装并检查环境

以下步骤都在刚打开的容器终端执行。首次安装只需一次。出现报错时先解决当前步骤，再继续执行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/opt/python312/bin/python3.12 -m venv "$WORK/.venv"
source "$WORK/.venv/bin/activate"

python -m pip install torch==2.10.0 torch-npu==2.10.0 torchvision==0.25.0 \
  -c "$SAMPLE/constraints.txt"
python -m pip install -r "$SAMPLE/requirements.txt" -c "$SAMPLE/constraints.txt"

git clone https://github.com/z-lab/flashvla.git "$WORK/flashvla"
git -C "$WORK/flashvla" checkout 4848af839a7e7bca3c816aef6054127720bd03ab
python -m pip install --no-deps -e "$WORK/flashvla" -c "$SAMPLE/constraints.txt"
PYTHONPATH= python -m pip check

# 检查单卡映射和 BF16 计算。
python - <<'PY'
import torch
import torch_npu
assert torch.npu.device_count() == 1, torch.npu.device_count()
x = torch.ones(4, dtype=torch.bfloat16, device='npu:0')
assert (x + x).cpu().tolist() == [2.0] * 4
print('single-card BF16 smoke: passed')
PY
```

确认 `pip check` 输出 `No broken requirements found.`，且最后打印 `single-card BF16 smoke: passed`。如果安装失败，请核对[昇腾 PyTorch 安装说明](https://gitcode.com/Ascend/pytorch)中的架构和版本。保留 CANN 环境变量，仅在执行 `pip check` 时临时清空 `PYTHONPATH`。

## 3. 下载模型并准备输入

### 3.1 下载权重、tokenizer 和演示数据

登录已获授权的 Hugging Face 账号。脚本默认下载[模型权重](https://huggingface.co/z-lab/flashvla-pi05-libero/tree/97e5b5d8079cd1fab40da5cb5cea2144f4bbad50)、[tokenizer](https://huggingface.co/google/paligemma-3b-pt-224/tree/35e4f46485b4d07967e7e9935bc3786aad50687c)和回放所需的 LIBERO 数据分片。

```bash
export HF_HOME="$WORK/cache/huggingface"
hf auth login

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$WORK/LIBERO"
git -C "$WORK/LIBERO" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
export TASK_MAP="$WORK/LIBERO/libero/libero/benchmark/libero_suite_task_map.py"

python "$SAMPLE/src/download_assets.py" \
  --assets "$WORK/assets" --cache "$HF_HOME" \
  --task-map "$TASK_MAP" \
  --tokenizer-revision 35e4f46485b4d07967e7e9935bc3786aad50687c
```

完成后，`$WORK/assets/` 下应有 `checkpoint/`、`tokenizer/`、`libero/` 和版本清单 `asset-versions.json`。

**已有本地文件时**，可在首次执行上面的下载命令前，在命令末尾追加 `--checkpoint-source "$WORK/models/flashvla-pi05-libero" --tokenizer-source "$WORK/models/paligemma-tokenizer"`。将示例路径改为容器内可访问的实际目录，且与下载目标分开。脚本会联网核对指定版本的文件，再通过符号链接引用原目录。模型目录需要包含完整模型仓库文件，包括预处理和后处理配置。

### 3.2 生成回放输入

仅接入自己的观测数据时，可跳到[接入自己的程序](#接入自己的程序)。要复现示例，先在 CPU 上将 40 个 LIBERO 任务的演示转换为固定输入。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python "$SAMPLE/src/prepare_replay.py" \
  --assets "$WORK/assets" --tokenizer "$WORK/assets/tokenizer" \
  --task-map "$TASK_MAP" --output "$WORK/fixtures"
```

确认输入准备完成后再启动 NPU 推理。以下命令应打印 `40 episodes, 648 calls`。

```bash
python - <<'PY'
import json
import os
from pathlib import Path

data = json.loads((Path(os.environ["WORK"]) / "fixtures/manifest.json").read_text())
assert data["status"] == "cpu_fixture_ready"
assert len(data["episodes"]) == 40 and data["total_invocations"] == 648
print("40 episodes, 648 calls")
PY
```

## 4. 运行 FlashVLA

下面的命令只跑一次默认配置。无需另跑 π0.5 或生成本机基线。每次运行请使用新目录，避免混入上一次的结果。

```bash
export RESULT="$WORK/flashvla-$(date +%Y%m%d-%H%M%S)"
python "$SAMPLE/src/run_replay.py" \
  --checkpoint "$WORK/assets/checkpoint" \
  --fixtures "$WORK/fixtures" \
  --physical-device "$PHYSICAL_NPU" \
  --output "$RESULT"
```

## 5. 检查动作是否与参考结果一致

成功复现时，日志末尾会看到：

```text
RoPE action match: 40/40 episodes
```

这个结果比较的是**模型预测的动作数值**。脚本对每个 episode 跳过前 3 次填充 action buffer 的调用，将后续归一化动作按小端 FP32 顺序计算 SHA256，与样例中 `src/rope_reference.json` 保存的 910B3 参考值逐条比较。参考值来自相同权重和固定噪声下的 FlashVLA 推理，不能用于判断机器人是否完成了任务。

```bash
python - <<'PY'
import json
import os
from pathlib import Path

result = json.loads((Path(os.environ["RESULT"]) / "manifest.json").read_text())
print("status:", result["status"])
if result["status"] == "complete":
    print("calls:", result["calls"]["continuous"])
    print("action chunks:", result["action_chunks"])
    print("reference:", result["reference_check"])
PY
```

| 检查项 | 参考值 | 含义 |
| --- | --- | --- |
| `status` | `complete` | 推理已结束，仍需看匹配数 |
| `calls` | 648 | 40 条演示的总调用次数 |
| `action chunks` | 528 | 排除 40 × 3 次冷启动，共输出 5,280 步动作 |
| `matched` / `total` | 40 / 40 | 全部 episode 的有效动作与参考值逐位一致 |
| `different_episodes` | `[]` | 所有 episode 均匹配 |

**匹配数不足 40 时**，先在 `$RESULT/manifest.json` 里查看 `different_episodes`，再核对输入及软件版本。即使只有一个浮点数的末位变化，整个 episode 的 SHA256 也会不同。需要查看最大绝对误差时，可按[加速算子说明](../../docs/manipulation/flashvla/README.md)在同卡比较优化前后的输出。该对照用于排查算子差异，无法从 SHA256 反推出与参考动作的误差。

### 查看第一段动作

```bash
python - <<'PY'
import json
import os
from pathlib import Path
from safetensors.torch import load_file

root = Path(os.environ["RESULT"])
episode = json.loads((root / "manifest.json").read_text())["episodes"][0]
actions = load_file(root / episode["files"][0]["path"])["normalized_action"]
print(actions[3].shape)  # torch.Size([10, 7])
print(actions[3, 0])      # 第一段动作中第一个控制步的 7 个归一化值
PY
```

文件中前 3 个位置是冷启动占位值。接入控制程序时，请使用下文的 `postprocessor` 将预测值恢复为实际动作。

## 和 π0.5 相比快多少

**每 10 步都要重新看图并更新动作时**，在同一张 Ascend 910B3 上，π0.5 生成 10 步动作平均需要 580.58 ms，FlashVLA 填满 action buffer 后平均需要 134.25 ms。生成同样长度的 action chunk，FlashVLA 的稳态时延降低约 76.9%，加速比为 **4.32×**。

下表单位为 ms。最后一列用平均调用时延除以输出步数，假设所有预测动作都被执行。

| 模型 | 每次输出步数 | 平均时延 | P50 | P95 | 摊到每步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| π0.5 | 10 | 580.58 | 567.96 | 660.41 | 58.06 |
| π0.5 | 50 | 569.10 | 553.37 | 644.30 | 11.38 |
| FlashVLA π0.5 | 10 | 134.25 | 132.58 | 153.80 | 13.42 |

- **如果能连续执行 50 步再更新**，π0.5 一次调用即可生成 50 步动作。全部用完时平均每步 11.38 ms，FlashVLA 则为 13.42 ms。一次生成更多步能降低每步的计算成本，但执行期间更新观测的频率也更低。
- **如果每次只运行很短的 episode**，FlashVLA 从重置后开始调用到拿到第一段预测动作，前 4 次模型调用合计平均 532.86 ms。这只累计模型计算，未计入等待新观测的时间。上面的倍数适用于 action buffer 填满之后。

### 怎么测的

在 40 个 LIBERO episode 上各取第 4 次调用的双相机观测、状态和指令，三种配置都使用相同的预处理输入。先用 4 个 episode 预热，再测两轮，第二轮对每个 episode 反转执行顺序。每种配置统计 80 次。FlashVLA 先用前 3 次观测填充 action buffer，首段耗时另列。

使用同一版 [FlashVLA 源码](https://github.com/z-lab/flashvla/tree/4848af839a7e7bca3c816aef6054127720bd03ab) 中的两种策略。π0.5 使用由 OpenPI 的 `pi05_base` 转换的 PyTorch 权重和 10 次去噪，FlashVLA 使用 `flashvla-pi05-libero` 权重，action buffer 包含 4 个 slot。两边都开启相同的 RoPE 优化，batch size 为 1。测试环境为 CANN 9.0.0、PyTorch / torch-npu 2.10.0，原生 BF16/FP32 混合精度，eager 模式。

计时前输入已在 NPU 上，在 `predict_action_chunk()` 调用前后同步设备。上述数据衡量真实 NPU 上的模型调用耗时，不含相机采集、预处理、动作反归一化、通信和执行器运动。两套权重的训练任务不同，本表不比较任务成功率，也不能直接推算机器人完成任务的时间。

## 接入自己的程序

在启动程序的容器终端中执行以下命令，让 Python 能导入样例模块。

```bash
export PYTHONPATH="$SAMPLE/src${PYTHONPATH:+:$PYTHONPATH}"
```

将以下代码加入推理程序。在每个 episode 开始时调用一次 `begin_episode()`，之后每个控制步用最新观测调用 `infer_step()`。

```python
import os
from pathlib import Path

import torch
from common import load_policy, load_processors

assets = Path(os.environ["WORK"]) / "assets"
checkpoint = assets / "checkpoint"
tokenizer = assets / "tokenizer"
policy, metadata = load_policy(checkpoint)
_, preprocessor, postprocessor = load_processors(checkpoint, tokenizer, device='npu:0')

def begin_episode():
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

@torch.inference_mode()
def infer_step(image, wrist_image, state, instruction):
    # image / wrist_image: CPU float32 Tensor [3, 256, 256]，RGB、范围 [0, 1]。
    # state: CPU float32 Tensor [8]；字段顺序遵循 LIBERO checkpoint。
    observation = {
        'observation.images.image': image,
        'observation.images.image2': wrist_image,
        'observation.state': state,
        'task': instruction,
    }
    prepared_batch = preprocessor(observation)
    normalized_action = policy.select_action(prepared_batch)
    # 官方后处理使用 checkpoint 统计量反归一化，并移到 CPU。
    action = postprocessor(normalized_action)
    return action.squeeze(0).detach().cpu().numpy()  # 单步 LIBERO 动作 [7]

```

`select_action()` 负责动作队列和启动阶段的动作。底层 `predict_action_chunk()` 前 3 次调用用于填充 action buffer，每次涉及 10 个控制步。请让模型自行处理这段时间的动作，无需手动填零或每步重置。返回的动作只需经过一次 `postprocessor`。

## 常见问题

- **重新进入容器**：在主机执行 `docker exec -it "$CONTAINER" /bin/bash`。新终端中可用 `docker ps` 查看容器名。进入后执行以下命令。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$WORK/.venv/bin/activate"
export HF_HOME="$WORK/cache/huggingface"
export TASK_MAP="$WORK/LIBERO/libero/libero/benchmark/libero_suite_task_map.py"
```

- **依赖无法安装**：这些 wheel 面向 aarch64 / Python 3.12 / glibc ≥ 2.28；指定镜像为 Ubuntu 22.04，已提供 Git、gcc 和 `/usr/include/linux/input.h` 等源码包构建依赖（如 evdev）。
- **401/403 授权错误**：确认容器内登录的 Hugging Face 账号已获得 tokenizer 仓库访问权限；主机的登录信息不会自动传入容器。
- **输出目录已存在**：如已生成回放输入，可直接复用。重新运行时，为 `--output` 指定新目录，并同步修改后续命令中指向它的路径。
- **NPU 不可见/多卡可见**：检查容器/调度器设备映射；确保容器内只能看到一张 NPU。
- **checkpoint/hash/config 不匹配**：核对固定 revision，必须使用原生 `bfloat16` 配置，不能整体 `.float()` 或 `.bfloat16()`。
- **模块数、dtype、HF32 检查失败**：检查源码版本和模型参数精度，勿开启 TorchAir 或投影/Attention 融合。
- **cold-start 为 None**：前 3 次是流式状态预填充，不能跳过 reset 或每帧 reset 来消除冷启动。
- **匹配数不足 40**：确认模型、数据和软件版本与下表一致。请使用原版 `preprocessor`，不要强制修改所有输入的 dtype。

### 参考环境与版本

| 项目 | 已验证配置 |
| --- | --- |
| NPU | Ascend 910B3 × 1，容器内为 `npu:0` |
| CANN | 9.0.0 |
| Python | 3.12 |
| 主机 CPU 架构 | aarch64 |
| PyTorch / torch-npu | 2.10.0 / 2.10.0 |
| torchvision / Transformers / LeRobot | 0.25.0 / 5.3.0 / 0.5.1 |
| 精度 | 原生 BF16/FP32 混合；HF32 matmul/conv 关闭 |
| 执行模式 | eager；compile、QKV、gate/up 融合关闭；原视觉 Attention backend |
| 源码 | [z-lab/flashvla](https://github.com/z-lab/flashvla)，`4848af839a7e7bca3c816aef6054127720bd03ab` |
| 权重 | [z-lab/flashvla-pi05-libero](https://huggingface.co/z-lab/flashvla-pi05-libero)，`97e5b5d8079cd1fab40da5cb5cea2144f4bbad50` |
| 回放数据 | [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)，`86958911c0f959db2bbbdb107eb3e17c5f9c798e` |

## 结束运行

完成所需步骤后，在容器中执行 `exit` 返回主机。如果不再需要该容器，可在主机执行以下命令。虚拟环境、模型和输出仍保存在 `$WORK` 中。

```bash
docker stop "$CONTAINER"
docker rm "$CONTAINER"
```

## 来源与许可

本样例代码采用 Apache-2.0 许可证。第三方代码、模型、tokenizer 和数据的来源及许可见 [third_party.md](../../docs/manipulation/flashvla/third_party.md)。
