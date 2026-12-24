# DreamX-World NPU 适配

基于固定版本 [AMAP-ML/DreamX-World](https://github.com/AMAP-ML/DreamX-World/tree/a1f4c6e5e45600718e5236955f2e0702e53fc275)，提供 Ascend 910B3 的安装、源码适配和原生推理入口。

| 功能 | DreamX-World-5B（AR） | DreamX-World-5B-Cam |
|---|---|---|
| 完整权重生成 | 单卡 | 单卡及 2/4 卡 |
| Attention / RoPE / DiT RMSNorm | NPU 原生算子 | NPU 原生算子 |
| 颜色后处理 | 块内 4 线程，块间顺序 | 保留 Cam 原生输出流程 |
| 可选模式 | 原生低内存策略 | Flow / UniPC / DPM++、TorchAir、模型/逐层卸载、Ulysses/Ring、DiT/T5 FSDP |

具体已测配置见 [验证说明](../../docs/world_model/dreamx-world/README.md#验证说明)。

## 目录结构

主要文件与目录如下；完整上游源码通过适配脚本部署到独立目录。

```text
dreamx-world/
├── README.md                 # 安装、快速运行、示例视频与耗时
├── LICENSE                   # Apache-2.0 许可证
├── install_npu.sh            # 环境安装入口
├── npu_adapt.sh              # 源码适配入口
├── adaptor_manifest.json    # 上游版本与部署文件校验
├── adaptor_patches/          # 最终补丁及应用程序
├── wan/                     # NPU 算子、编译与并行后端
├── utils/                   # 设备选择与 CPU 后处理
├── requirements-*.txt       # 基础框架与模型依赖
├── constraints-npu.txt      # 依赖版本约束
├── environment.json         # 环境要求
├── weights.json             # 权重来源与版本
├── examples/                # 示例输入、运行脚本与计时结果
├── scripts/                 # 部署、数值与功能检查
├── recipe-validation.json   # 机器可读验证记录
└── third_party_licenses/    # 第三方许可证
```

## 环境与安装

| 项目 | 验证配置 |
|---|---|
| 硬件 | Ascend 910B3，64 GiB/卡，aarch64 |
| CANN | 8.5.2 |
| Python | 3.12，独立 Conda 环境 |
| PyTorch / torch-npu | 2.9.1 / 2.9.1 |
| torchvision / torchaudio | 0.24.1 / 2.9.1 |

系统需预装 Git、Conda、匹配的驱动及 CANN Toolkit/Kernels。从样例仓获取本适配：

```bash
git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
cd cann-recipes-embodied-ai/world_model/dreamx-world
```

安装时需要仓库中的 [Wan 公共算子](../../module/wan_npu)。请在上述样例目录中执行以下命令。`RECIPE_DIR` 始终指向包含本 README 的目录。

```bash
export RECIPE_DIR="$(pwd)"
export WORKSPACE=/path/to/workspace
export CANN_ROOT=/path/to/cann
export SOURCE_DIR="$WORKSPACE/DreamX-World-upstream"
export ENV_PREFIX="$WORKSPACE/envs/dreamx-world-npu"

source "$CANN_ROOT/set_env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
npu-smi info
mkdir -p "$WORKSPACE"
git clone https://github.com/AMAP-ML/DreamX-World.git "$SOURCE_DIR"
git -C "$SOURCE_DIR" checkout --detach a1f4c6e5e45600718e5236955f2e0702e53fc275
bash "$RECIPE_DIR/install_npu.sh" --source "$SOURCE_DIR" --env-prefix "$ENV_PREFIX"
conda activate "$ENV_PREFIX"
```

`CANN_ROOT` 指向包含 `set_env.sh` 的目录；`SOURCE_DIR` 必须与适配目录分开。安装器支持 `--dry-run`，拒绝覆盖未知源码修改，重复应用同版本适配不会重复打补丁。依赖版本见 [constraints-npu.txt](constraints-npu.txt)，可查阅[分步安装](../../docs/world_model/dreamx-world/README.md#分步安装)和[故障排查](../../docs/world_model/dreamx-world/README.md#故障排查)。

## 权重

按下表的固定版本准备完整模型仓库；权重不随适配代码分发。设置根目录：

```bash
export MODEL_ROOT=/path/to/models
```

| 示例子目录 | 权重来源 | 仓库版本 |
|---|---|---|
| `DreamX-World-5B` | [GD-ML/DreamX-World-5B](https://huggingface.co/GD-ML/DreamX-World-5B/tree/67487c4a61466bb7166d30b7187dd465e0ac9f6c) | [`67487c4a`](https://huggingface.co/GD-ML/DreamX-World-5B/tree/67487c4a61466bb7166d30b7187dd465e0ac9f6c) |
| `DreamX-World-5B-Cam` | [GD-ML/DreamX-World-5B-Cam](https://huggingface.co/GD-ML/DreamX-World-5B-Cam/tree/a4379c7723f6ebd02139e2e8fd62d6ef523e86e3) | `a4379c77` |
| `DreamX-World-Components` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) | [`921dbaf3`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) |

`DreamX-World-5B/` 需要包含 `model.safetensors`。`DreamX-World-Components/` 需要包含 `models_t5_umt5-xxl-enc-bf16.pth`、`Wan2.2_VAE.pth` 和 `google/umt5-xxl/`。Transformer 配置使用上游 `configs/dreamx-ar/config.json`。

各模型目录需包含对应仓库的配置和完整权重文件。权重来源记录见 [weights.json](weights.json)。模型下载与输入准备可参考[固定版本的上游说明](https://github.com/AMAP-ML/DreamX-World/blob/a1f4c6e5e45600718e5236955f2e0702e53fc275/README.md)。

## 快速运行

在已激活的环境中，选择一张空闲 NPU，运行固定示例：

```bash
cd "$SOURCE_DIR"
export DREAMX_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
python "$RECIPE_DIR/examples/run_example.py" --variant ar --model-root "$MODEL_ROOT" --output outputs/example-ar
python "$RECIPE_DIR/examples/run_example.py" --variant cam --model-root "$MODEL_ROOT" --output outputs/example-cam
```

两条命令各生成一个 MP4 和 `timing.json`，输出目录不能含已有视频。示例脚本使用 4 个 PyTorch CPU 线程，固定输入见 [input.json](examples/input.json)。自定义图像、文本、相机动作和多卡运行见 [运行说明](../../docs/world_model/dreamx-world/README.md#运行说明)。

## 示例视频与耗时

单卡 Ascend 910B3，1280×704、81 帧、16 FPS，seed 42。两套模型使用同一输入图像、prompt 和相机动作 `wk`，速度 6；公共 T5/VAE 组件随各模型验证。

| 权重 | NPU 输出 | 生成设置 | 推理 / 视频编码 |
|---|---|---|---|
| DreamX-World-5B（AR） | ![AR GIF 预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/e80f70bc-083f-45aa-afc4-7fb2745df027/dreamx-world-5b-ar-ascend910b3-81frames-preview.gif) | 21 latent 帧、7 rollout、每轮 4 步；颜色强度 1.0 | **49.294 s** / 2.893 s |
| DreamX-World-5B-Cam | ![Cam GIF 预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/7fa73f5b-0fda-4c64-b8a1-463a6c1eadae/dreamx-world-5b-cam-ascend910b3-81frames-preview.gif) | Flow、50 步、CFG 3、shift 3、PRoPE | **699.821 s** / 4.845 s |

视频及计时对应 2026-10-23 的验证基线，版本摘要见 [timings.json](examples/timings.json)；当前代码的组件验证范围和命令见[验证说明](../../docs/world_model/dreamx-world/README.md#验证说明)，未重新采集整模型耗时。

计时使用加载后的首次请求，各一个样本，无 profiler 或额外预热；推理包含输入处理、编码、去噪、VAE 及原生后处理，模型准备和视频编码另计。完整时间表、峰值内存及测量边界见 [验证说明](../../docs/world_model/dreamx-world/README.md#示例计时)。GIF 为 256×141、6 FPS 的循环预览，通过 GitCode 附件托管。附件、复现配置及校验值见[示例资源](https://gitcode.com/Ea510chan/cann-recipes-embodied-ai/issues/1)。两种模型的采样设置不同，不据此评价同任务速度、稳定性或质量等价。

## 使用范围

- FP8 不支持此验证环境；AR 入口为单进程，Cam 仅支持已实现的 PRoPE 相机分支。
- RMSNorm 融合及 FP32 RoPE 存在数值差异。历史运行版本的 50 对 AR 视频 VBench 结果见[归档结果](../../docs/world_model/dreamx-world/README.md#历史性能与生成质量)，版本对应关系见 [版本与验证证据](../../docs/world_model/dreamx-world/README.md#版本与验证证据)。
- 其他硬件、跨节点运行和未列出的模式组合需要单独验证。此适配面向已发布的 5B 推理模型，不包含训练或未发布模型。

## 技术资料与来源

完整的[适配、优化与验证说明](../../docs/world_model/dreamx-world/README.md)包含运行参数、复核命令、历史评测及版本依据。

上游提交及部署校验见 [adaptor_manifest.json](adaptor_manifest.json)，权重来源及版本见 [weights.json](weights.json)。示例图像引用固定上游的 `demo/36_Tilt_Down.png`；GIF 来自对应 MP4 的缩放、降帧率和调色板量化。本样例使用 [Apache-2.0](LICENSE)，第三方代码保留原有版权和许可声明。第三方归属见 [开源软件声明](Third_Party_Open_Source_Software_Notice) 与 [许可证目录](third_party_licenses/)。权重的获取和使用遵循各权重仓库的授权条件。
