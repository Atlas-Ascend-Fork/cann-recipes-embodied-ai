# LingBot-World 昇腾 NPU 适配、优化与验证

LingBot-World 以图像、文本及相机轨迹或动作序列为输入，生成场景视频。首次运行先按[样例指南](../../../world_model/lingbot-world/README.md#环境与安装)安装环境，再按模型选择权重和推理入口。

| 模型 | 控制方式 | 运行入口 |
|---|---|---|
| Fast Cam | 相机轨迹，使用 KV cache 分块生成 | [双卡快速示例](../../../world_model/lingbot-world/README.md#快速运行) |
| Base Cam | 相机轨迹，也支持将动作转换为轨迹 | [Base Cam 推理](#base-cam) |
| Base Act Preview | 动作与相机朝向，使用独立 Act 权重 | [Base Act Preview 推理](#base-act-preview) |

[适配与优化](#适配与优化) · [运行说明](#运行说明) · [验证说明](#验证说明) · [历史性能与生成质量](#历史性能与生成质量) · [版本与验证证据](#版本与验证证据)

## 适配与优化

### 后端与部署

适配通过 `adaptor_patches/lingbot-npu.patch` 和 overlay 部署到固定上游，保持上游 Git HEAD 不变。`wan/runtime.py` 选择设备、AMP 和通信后端；`wan/npu_ops.py` 为模型提供算子接口，实现在 `wan/npu_backend/`。

| 模块 | 职责 |
|---|---|
| `attention.py` | BNSD 融合 Attention、有效长度与 mask |
| `normalization.py` | DiT RMSNorm、混合 dtype 兼容 |
| `rotary.py` | Base/Fast FP32 RoPE、频率缓存和序列分片坐标 |
| `precision.py` | FP32 时间步计算、FP64 转换和 complex 拼接 |
| `segment_rotary.py` | S2V/Motioner 分段、负时间与可学习频率 |
| `sam2.py` | SAM2 记忆注意力的实例级 RoPE |
| `preprocessing.py` | ONNX provider、CPU 连通域、PyAV 视频读写 |

检查脚本集中在 `scripts/`，通过 `PYTHONPATH` 导入已部署模型，不复制进模型源码。

模型补丁使用零上下文 diff；`adaptor_patches/overlays/` 提供三个完整文件替换，其原始上游和部署结果均受 SHA256 校验。新后端文件从 `wan/` 部署。`adaptor_manifest.json` 固定上游提交、补丁和部署文件摘要。应用器重放补丁并校验文件，支持重复部署，拒绝覆盖未知本地改动。依赖版本统一由 `constraints-npu.txt` 管理。

### Attention

接口使用 BSND，NPU 内部以 BNSD 调用 `torch_npu.npu_fusion_attention`。非空、batch=1、无显式长度且无 causal/window mask 时直接调用融合算子，减少逐 batch 循环、输出清零和切片回写。

其他输入保留有效长度裁剪、padding query 置零、右下 causal 对齐、局部窗口、全遮挡行及空序列处理。支持 dropout=0、deterministic=False 和相同 Q/K/V head 数；输出为连续 BSND。Base 和交叉注意力使用通用长度处理路径。

### RMSNorm 与 RoPE

DiT RMSNorm 的输入与 weight 同为 BF16、FP16 或 FP32 时调用 `torch_npu.npu_rms_norm`，沿用模型 epsilon 并保持输出 dtype。混合 dtype 使用 FP32 归一化，转回输入 dtype 后乘 weight，保留类型提升。T5、VAE 通道归一化和 LayerNorm 使用原公式。

Base/Fast RoPE 使用 `npu_rotary_mul` 的 interleave 模式，旋转在 FP32 中计算。complex 频率在 CPU 拆为 FP32 cos/sin 后传入 NPU，按源对象、版本和设备缓存；不复制激活到 CPU。Base 返回 FP32，Fast 恢复输入 dtype。Base 按 rank 的全局 token 偏移选择频率，Fast 使用 chunk/frame offset；padding 保持原语义。

FSDP 下的时间步嵌入与投影显式使用 FP32。FP64 转换通过 NPU 分配和复制完成，complex128 拼接使用实数视图，以兼容对应 NPU API 的 dtype 限制。

融合 RMSNorm 的舍入及 FP32 RoPE 与上游分步归一化、FP64/complex128 RoPE 存在数值差异，生成视频可能有像素差异。

### 通信与模型执行

`WAN_DEVICE=npu` 使用 HCCL，CUDA 使用 NCCL。DiT/T5 FSDP、Ulysses、KV cache、CPU offload、常驻缓存及采样器沿用上游接口。Base 保留高/低噪声双专家与 CFG；Fast 保留分块生成和对应采样配置。Act UI 使用原帧率动作数组，条件编码使用下采样数组，保证可视化帧数与生成帧数一致。

### 附带模块与预处理

- Animate 复用 Base RoPE 和时间步接口；S2V/Motioner 使用分段频率，支持负时间、可学习位置及各自的 padding 语义。频率在 CPU 构造，旋转在 NPU 以 FP32 执行。
- SAM2 使用实例级 RoPE 子类与 predictor 方法覆盖。文件和数组输入共用状态初始化，保留异步 loader、offload 和首帧特征预热。小孔填充在 CPU 执行 8 连通域处理，沿用面积阈值和 0.1 填充值。
- ONNX 姿态/检测优先使用 CANN provider，不可用时记录并使用 CPU provider。PyAV 提供 ARM64 视频编解码；生成视频使用 H.264 CRF 10，预处理视频使用 CRF 23。
- Diffusers 0.35.2 提供 `FluxKontextPipeline`。依赖补丁移除阻止 FLUX 构造的过期 NPU 弃用检查，保留 Attention processor 和计算逻辑；安装时校验版本与补丁前后摘要。

实测视频与生成耗时见 [样例指南](../../../world_model/lingbot-world/README.md)，测试范围见 [验证说明](#验证说明)。示例为单次测量，不提供未经同配置对照验证的加速比例。

## 运行说明

先按 [样例指南](../../../world_model/lingbot-world/README.md) 设置 `RECIPE_DIR`、`SOURCE_DIR`、`ENV_PREFIX` 和 `MODEL_ROOT`，加载 CANN 并激活环境。以下命令从上游源码目录执行。

### 权重准备

按固定版本下载权重，并建立 Fast 的 DiT 链接：

```bash
hf download robbyant/lingbot-world-fast \
  --revision b7a1db2da9bd3ba675ee01c228f41db0309b981e \
  --local-dir "$MODEL_ROOT/LingBot-World-Fast"
hf download robbyant/lingbot-world-base-cam \
  --revision 6fc824ffc338d64c97c77e2eb8c0f4cfc24d82bd \
  --local-dir "$MODEL_ROOT/lingbot-world-base-cam"
hf download robbyant/lingbot-world-base-act-preview \
  --revision 8eb7b95a69cd4c5b61ebb47840f697d2e153ceb7 \
  --local-dir "$MODEL_ROOT/lingbot-world-base-act-preview"
ln -s "$MODEL_ROOT/LingBot-World-Fast" "$MODEL_ROOT/lingbot-world-base-cam/lingbot_world_fast"
```

Fast 从 Base Cam 目录读取 `models_t5_umt5-xxl-enc-bf16.pth`、`Wan2.1_VAE.pth` 和 `google/umt5-xxl/`，DiT 来自链接目录。只运行 Fast 时可仅下载这些配套组件和 Fast 权重；运行 Base 必须有完整的 `high_noise_model/`、`low_noise_model/` 及共享组件。

Act Preview 目录名需保留 `act`，上游据此选择控制类型；不要将其改为不含 `act` 的名称。

### 运行环境

```bash
cd "$SOURCE_DIR"
export WAN_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

以下使用两卡 DiT/T5 FSDP 与 Ulysses。可见设备数、`--nproc_per_node` 和 `--ulysses_size` 必须匹配，注意力头数需能被 Ulysses 大小整除。单卡运行需移除两个 FSDP 参数并设置 Ulysses=1，完整权重是否可装入单卡需另行验证。

### Base Cam

从实测配置读取相同的 prompt，使用固定上游 `examples/03` 图像与相机轨迹：

```bash
mkdir -p outputs/base-cam
PROMPT="$(python -c 'import json,sys; print(next(x["arguments"]["prompt"] for x in json.load(open(sys.argv[1]))["runs"] if x["name"] == "Base Cam"))' "$RECIPE_DIR/example/results.json")"
torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/run_example.py" \
  --source "$SOURCE_DIR" --entry generate --metrics outputs/base-cam/metrics.json -- \
  --task i2v-A14B --size '480*832' \
  --ckpt_dir "$MODEL_ROOT/lingbot-world-base-cam" \
  --image examples/03/image.jpg --action_path examples/03 --prompt "$PROMPT" \
  --dit_fsdp --t5_fsdp --ulysses_size 2 --offload_model false \
  --frame_num 81 --sample_solver unipc --sample_steps 20 --base_seed 42 \
  --save_file outputs/base-cam/generated.mp4
```

20 步为本样例短程设置，Base Cam 上游默认为 70 步。`--sample_shift` 和 `--sample_guide_scale` 保留固定上游默认值，实测为 10 与双专家各 5。

### Base Act Preview

使用独立 Act 权重和固定上游 `examples/05` 的动作、图像与提示词：

```bash
mkdir -p outputs/base-act-preview
torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/run_example.py" \
  --source "$SOURCE_DIR" --entry generate --metrics outputs/base-act-preview/metrics.json -- \
  --task i2v-A14B --size '480*832' \
  --ckpt_dir "$MODEL_ROOT/lingbot-world-base-act-preview" \
  --image examples/05/image.jpg --action_path examples/05 \
  --prompt "$(cat examples/05/prompt.txt)" \
  --dit_fsdp --t5_fsdp --ulysses_size 2 --offload_model false \
  --frame_num 81 --sample_solver unipc --sample_steps 20 --base_seed 42 \
  --save_file outputs/base-act-preview/generated.mp4
```

Act Preview 不需要 `--allow_act2cam`。该参数用于 Base Cam 权重，将动作转换为相机轨迹。

### 自定义输入与可选模式

`--image`、`--prompt` 指定图像与文本，`--action_path` 指向相机/动作目录。相对路径从源码工作目录解析；数据格式见[固定上游说明](https://github.com/Robbyant/lingbot-world/tree/a43bec7f8091c83e9b30b16b912f6fc906236fa6)。

| 功能 | 参数或入口 | 说明 |
|---|---|---|
| Base 采样器 | `--sample_solver unipc` / `dpm++` | UniPC 小系数线性求解使用 CPU fallback |
| Base Cam 动作控制 | `--allow_act2cam --action_path examples/05` | 使用 Base Cam 权重和动作输入 |
| Base Cam 动作字符串 | `--action_string 'w-81'` | 仍需 `--action_path` 提供内参；自动启用 act2cam 并推导帧数 |
| 无相机条件 | 省略 `--action_path` | 保留原生无相机条件分支 |
| CPU 文本编码 | `--t5_cpu` | 与 `--t5_fsdp` 分开使用 |
| 模型卸载 | `--offload_model true` | 降低设备内存占用，增加主机与设备传输 |
| Fast cache | `--local_attn_size`、`--sink_size`、`--max_attention_size` | 沿用上游缓存语义，按输入与显存配置 |
| Fast 常驻 | `examples/persistent_inference.py` | 模型加载一次、prewarm 后处理多个 prompt；计时口径与首次请求不同 |

常驻脚本的参数可通过 `python examples/persistent_inference.py --help` 查看。`run_fast.sh` 与 `run_act2cam*.sh` 使用 `WAN_DEVICE`、`NPROC_PER_NODE` 选择设备和进程数。`run_fast.sh` 的两组示例输入保持上游取值，并在脚本开头集中定义，可用 `TASK`、`SIZE`、`CASE1_IMAGE`、`CASE1_ACTION_PATH`、`CASE1_PROMPT` 及对应的 `CASE2_*` 环境变量覆盖，无需改脚本；`run_act2cam*.sh` 仍需按脚本内注释修改输入路径。Animate 预处理入口为 `python -m wan.modules.animate.preprocess.preprocess_data --help`。已测组合见 [验证说明](#验证说明)。

计时脚本将 `--` 后参数直接透传原生 CLI，分别记录加载、生成和编码。只需原生推理时，使用 `generate_fast.py` 或 `generate.py` 替换计时脚本及其 `--source`、`--entry`、`--metrics` 参数和分隔符；模型参数保持相同。Base CLI 不接受 `--save_dir`。

### 分步安装

推荐使用 README 的安装器。需要分步执行时，在独立 Python 3.12 Conda 环境内运行：

```bash
python "$RECIPE_DIR/scripts/check_runtime.py" --cann-only
conda create --yes --no-default-packages --prefix "$ENV_PREFIX" python=3.12 pip
conda env config vars set --prefix "$ENV_PREFIX" PYTHONNOUSERSITE=1
conda activate "$ENV_PREFIX"
unset PYTHONHOME
python "$RECIPE_DIR/adaptor_patches/apply.py" --source "$SOURCE_DIR" --check
env -u PYTHONPATH python -m pip install -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-runtime.txt"
python "$RECIPE_DIR/scripts/check_runtime.py" --framework-only
bash "$RECIPE_DIR/npu_adapt.sh" --source "$SOURCE_DIR"
env -u PYTHONPATH SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-npu.txt"
python "$RECIPE_DIR/scripts/apply_dependency_patches.py"
env -u PYTHONPATH python -m pip check
python "$RECIPE_DIR/scripts/check_runtime.py"
env -u PYTHONPATH python -m pip freeze > "$CONDA_PREFIX/installed-packages.txt"
```

`--cann-only` 读取 `ASCEND_HOME_PATH` 下的 `ascend_toolkit_install.info`，与 `environment.json` 的 `cann` 字段比对；版本不一致或未加载 `set_env.sh` 时立即报错，不进入安装。安装器 `install_npu.sh` 在创建环境前执行同一检查。

已有同配置环境可跳过创建与安装步骤，应用源码及依赖补丁后复核。版本约束覆盖直接依赖，不是全部间接依赖的锁文件；以实际安装清单复核环境。

### 故障排查

| 问题 | 检查项 |
|---|---|
| 上游版本不匹配或本地修改冲突 | 核对 manifest 的上游提交，在独立、干净的固定版本源码应用适配 |
| CANN 版本与样例不一致 | `scripts/check_runtime.py --cann-only` 会报出实际版本与描述文件路径；加载匹配的 `set_env.sh` |
| NPU 不可见或框架导入失败 | 检查驱动、CANN 环境、设备权限及 `scripts/check_runtime.py` |
| 权重加载失败 | 核对固定 revision、完整分片、Fast 链接和 Act 目录命名 |
| 设备内存不足 | 检查可见卡数、FSDP/Ulysses、输入长度及 offload；内存需求随配置变化 |
| ONNX 使用 CPU | 默认 ARM64 ONNX 包没有 CANN provider，日志会明确记录回退 |

完成推理后检查退出码、视频完整解码、帧数和尺寸；复核命令见 [验证说明](#验证说明)。

## 验证说明

| 验证版本 | 覆盖范围 | 记录 |
|---|---|---|
| 当前集成版本 | 部署与补丁重放、CPU 数值对照、静态检查及单卡 NPU 预处理组已通过。 | [复核命令](#部署与环境) |
| 2026-10-23 完整生成基线 | Fast Cam、Base Cam 和 Base Act Preview 的双卡 81 帧输出及首次请求计时 | [示例记录](../../../world_model/lingbot-world/example/results.json) |
| Fast 历史评测 | 双卡 93 帧 Profile 与 50 对视频的 VBench 评分 | [对比结果](#历史性能与生成质量) · [版本对应](#版本与验证证据) |

本次在 Atlas A2 上复核了预处理组，SAM2 两帧跟踪在数组、同步和异步文件加载及 CPU/NPU 状态存储下的掩码逐元素一致。其余 NPU 组件及完整生成结果来自归档版本。

### 示例计时

完整权重示例、随机小模型回归和静态接入检查分别记录。各权重的视频、配置、推理耗时见 [样例指南](../../../world_model/lingbot-world/README.md) 与 [示例记录](../../../world_model/lingbot-world/example/results.json)。视频能够生成并完整解码不等同于 GPU/NPU 感知质量等价，也不替代 VBench。

| 权重 | 卡数 | 加载 | 生成 | 视频编码 |
|---|---:|---:|---:|---:|
| Fast Cam | 2 | 148.485 s | 69.609 s | 2.071 s |
| Base Cam | 2 | 270.685 s | 355.808 s | 4.191 s |
| Base Act Preview | 2 | 271.721 s | 352.657 s | 4.194 s |

真实耗时采用 `scripts/run_example.py`：每个示例仅生成一次，不预热，不开启 profiler、shape/memory/FLOPs 采集或逐层 hooks。只在加载、生成、编码边界同步；生成开始前对齐 rank。`generation_s` 覆盖文本/图像/控制条件编码、DiT、VAE 和返回输出，排除输入图片文件读取、权重加载、视频编码。各 rank 独立记录，汇报最大生成耗时；加载、编码和 CLI 总时间分别记录。CLI 时间包括分布式初始化、结果校验及退出，不含 Python 导入。输出有限值检查在生成计时结束后执行。首次编译包含在生成时间内。

每项为单次短程示例、共享服务器环境，不报告稳定性、P95/P99 或跨输入的提速比例。输出帧数以 MP4 完整解码检查为准。原生 RMSNorm 和 FP32 RoPE 允许相对上游分步 BF16/FP64 计算产生像素差异。

### 模型与入口

| 功能 | NPU 支持 | 验证范围 |
|---|---|---|
| Fast Cam / `generate_fast.py` | 融合 Attention、原生 RMSNorm、FP32 RoPE、HCCL/FSDP/Ulysses | 两卡完整权重 81 帧；KV eviction 小骨干检查 |
| Base Cam / `generate.py` | 双专家、CFG、相机条件、UniPC/DPM++ | 两卡完整权重 81 帧；两种采样器和分布式小模型 |
| Base Act Preview / `generate.py` | 独立 Act 权重、动作与相机朝向条件 | 两卡完整权重 81 帧；动作条件与 UI 帧数检查 |
| Base Cam + act2cam / action string | 动作文件或字符串转换为相机条件 | 原生 pipeline 与小 DiT，含 UI 输出帧数 |
| 无相机条件、T5 CPU、offload | 保留 Base/Fast 选项与设备切换 | pipeline 小模型检查 |
| Fast 常驻、prewarm、cache | 重复请求、CPU offload 后恢复、文本缓存复用与清空 | pipeline 小模型检查；`persistent_inference.py` 静态检查 |
| `run_fast.sh`、`run_act2cam*.sh` | `WAN_DEVICE` 和 `NPROC_PER_NODE` 选择设备及卡数 | Shell 语法与参数检查 |
| Animate / CLIP / XLM-R | DiT、图像/姿态/脸部条件、Ulysses | FP32/BF16 小模型及两卡前向对照 |
| S2V / Motioner / FramePack | 音频、参考/历史帧、负时间/学习位置、时间注意力 | FP32/BF16 小模型、各条件分支及两卡前向对照 |
| VAE 2.1 / VAE 2.2 / T5 | 统一设备和 AMP，保留归一化与缓存 | 2.1/T5 随完整权重示例运行；2.2 小模型编解码 |

固定上游仅注册 `i2v-A14B` CLI task。Animate/S2V 通过上游 Python 类调用，没有对应的 LingBot 完整生成 CLI 或发布权重索引。

### 预处理与工具

| 功能 | 执行方式 | 验证范围 |
|---|---|---|
| 姿态/人体检测 ONNX | 优先 CANN provider，否则 CPU | CPU provider 与合成模型；真实 pose/det 权重未测 |
| SAM2 | 网络和 RoPE 在 NPU；小孔填充在 CPU；支持状态 offload | 随机组件、文件/数组/异步加载、记忆跟踪与 reset；完整权重未测 |
| FLUX Kontext | Diffusers NPU 网络与 RoPE | 小型 FluxTransformer；完整 Kontext 权重未测 |
| 姿态重定向、裁剪、背景/遮罩 | NumPy/OpenCV CPU | 合成输入；流程中的 Pose/FLUX/mask 调用使用 fixture |
| 视频与音频读写 | PyAV，H.264/AAC | 解码帧数、RGB、重复采样索引、音轨与短流截断 |
| 相机/动作/UI/Qwen 工具 | 保留 CPU 处理或显式设备参数 | 静态设备检查；相机/动作与 UI 随 pipeline 验证 |
| CosyVoice 下载辅助函数 | GitPython / ModelScope | 导入检查；无完整语音生成验收 |

### 部署与环境

按 [样例指南](../../../world_model/lingbot-world/README.md) 安装并设置路径，加载 CANN、激活环境。应用器校验固定上游、补丁重放和文件摘要；重复部署幂等，拒绝未知改动。依赖版本只有 `constraints-npu.txt` 一个来源。

```bash
cd "$SOURCE_DIR"
export WAN_DEVICE=npu
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
python "$RECIPE_DIR/scripts/check_recipe.py" --source "$SOURCE_DIR" --cpu
python "$RECIPE_DIR/scripts/check_runtime.py"
python "$RECIPE_DIR/scripts/apply_dependency_patches.py" --check
env -u PYTHONPATH python -m pip check
```

### 算子与模块

选择空闲 NPU。以下检查使用随机小模型和合成数据，不下载完整权重。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
mkdir -p checks
python "$RECIPE_DIR/scripts/check_attention_npu.py" --output checks/attention.json
python "$RECIPE_DIR/scripts/check_rmsnorm_npu.py" --source "$SOURCE_DIR" --output checks/rmsnorm.json
python "$RECIPE_DIR/scripts/check_native_rope_npu.py" --source "$SOURCE_DIR" --output checks/rope.json
python "$RECIPE_DIR/scripts/check_t5_npu.py"
python "$RECIPE_DIR/scripts/check_pipeline_paths_npu.py" --output checks/pipeline.json
python "$RECIPE_DIR/scripts/check_extended_modules_npu.py" --group operators --group models --group checkpoints --output checks/modules.json
python "$RECIPE_DIR/scripts/check_extended_modules_npu.py" --group preprocessing --output checks/preprocessing.json
```

| 检查 | 覆盖行为 |
|---|---|
| Attention | 连续/非连续输入、有效长度、右下 causal、窗口、空序列、全遮挡和输出布局 |
| RMSNorm/RoPE/T5 | dtype、混合精度、CPU 对照；offset/padding、频率缓存失效；T5 前向 |
| Base/Fast pipeline | 双专家/CFG、UniPC/DPM++、相机/动作文件/字符串/无条件、T5 CPU、offload/reload、prewarm 与缓存；T5/VAE 使用 fixture |
| Animate/S2V/Motioner | FP32/BF16 小 DiT、各条件、负时间/学习位置、AdaIN、三类时间 attention、TSM、FramePack |
| 其他骨干 | VAE 2.2 编解码、CLIP/XLM-R、Wav2Vec2 本地小 checkpoint、Flux Transformer |
| 预处理 | ONNX CPU provider、SAM2 两帧记忆/孔填充、数组/文件/异步加载、状态 offload 和 reset；视频读写及 AAC 合并 |
| 控制流与序列化 | 四种预处理流程（Pose/FLUX/mask 为 fixture）；Base/Fast/Animate/S2V 小 checkpoint 保存加载 |

预处理流程中的 fixture 不算完整网络验收。UniPC 小系数线性求解仍使用 torch-npu 的 CPU fallback；不将其计作原生 NPU 算子。

### 分布式

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
for test in check_npu_distributed check_backbone_npu check_base_npu; do
  torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/$test.py"
done
torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/check_extended_distributed_npu.py" --output checks/distributed.json
```

覆盖 HCCL、Ulysses、DiT/T5 FSDP、Base Cam/Act 条件及 padding、Fast 四个含 KV eviction 的 chunk，以及 Animate/S2V 普通与并行前向对照。这些检查不代表任意卡数或多机验收。

### 支持边界

完整权重示例为两卡短程；其他卡数、长程、多机及全部参数组合未做完整权重验收。组件检查使用随机小模型和合成数据，不能代替真实外部权重的端到端质量验收。默认 ONNX 环境使用 CPU provider，尚无 CANN ONNX 性能结果。适配不包含训练、LingBot-World v2 或独立 Diffusers 格式权重的加载接口。

### 提交前检查

向 `world_model/lingbot-world/` 集成时，仅包含样例代码、文档和配置记录。GIF 通过 GitCode Issue 附件托管，README 使用匿名可访问的链接；示例记录保留预览和原始视频的 SHA256。媒体二进制不随贡献分支分发。

在目标仓库使用其原有 hooks：

```bash
pre-commit run --files $(git ls-files world_model/lingbot-world docs/world_model/lingbot-world) README.md
git diff --check
```

提交内容须通过未放宽规则的 pre-commit 及目标仓库云端 CodeCheck；本地检查通过不代表云端流水线已通过。应用器同时校验上游、补丁、完整文件替换及部署结果，拒绝未知源码改动。原始执行日志与视频由维护者归档，不随代码分发。

## 历史性能与生成质量

### Profile

以下为 2026-10-23 归档的 LingBot-World-Fast classroom 短程结果。两端均为两卡、Ulysses=2、DiT/T5 FSDP，输出 800×480、93 帧、16 FPS 播放，seed 42。原生尺寸参数为 `480*832`，实际尺寸按输入宽高比和模型网格对齐；8 个 rollout，每轮 4 次去噪和 1 次完整 KV 更新 forward。93 帧均计为新增帧。

| 指标 | Atlas A2 × 2 | NVIDIA H200 × 2 |
|---|---:|---:|
| 生成耗时（s） | 79.148351 | 21.047213 |
| 新增帧吞吐（FPS） | 1.175009 | 4.418637 |
| 每新增帧摊销（ms） | 851.057543 | 226.314118 |
| rank 0 allocated 峰值显存（GiB） | 47.764820 | 47.820717 |
| rank 0 reserved 峰值显存（GiB） | 53.833984 | 54.210938 |
| rank 1 allocated 峰值显存（GiB） | 42.291711 | 42.065219 |
| rank 1 reserved 峰值显存（GiB） | 44.675781 | 44.728516 |
| DiT forward 次数 / rank | 40 | 40 |
| Profile 总生成时间（s） | 79.455657 | 22.205132 |

生成耗时包含图片读取及模型加载后至全部 CPU RGB 就绪的请求，排除模型加载、视频编码和 trace 导出。数值按《LingBot1 两卡短程性能报告》与《LingBot1-H200-report》的归档统计列示；显存按各 rank 列出，H200 采用正式基线的中位值。Profile 总时间来自各自采集记录，不与无 profiler 的基线混算。

### 生成质量对比

LingBot-World-Fast 使用同一固定 50 图子集，覆盖室内、街景、自然、人/动物和复杂纹理五类，每类 10 图。两端各生成 50 个视频，配置为 81 帧、16 FPS、seed 42、原生 `480*832` 面积约束，输出尺寸随输入宽高比及网格对齐变化；7 个 chunk，每个 chunk 4 次去噪。相机条件采用固定上游 `examples/03` 的 poses/intrinsics，输入图片 SHA-256、prompt 和 24 项权重文件收据已核对。

质量视频的 H200 端使用单卡、Ulysses=1、无 FSDP 并启用 CPU offload；NPU 端使用两卡、Ulysses=2、DiT/T5 FSDP、offload=false。评分采用官方 VBench `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`、`custom_input` 模式，在同一 H200 环境评估两端视频。表中为 0–100 刻度，差值为 NPU − H200，单位为百分点（pp）。

| 指标 | H200 | NPU | 差值（pp） |
|---|---:|---:|---:|
| 图像→视频背景保持 | 93.740 | 93.322 | -0.418 |
| 背景时间一致性 | 89.686 | 89.933 | +0.247 |
| 成像质量 | 69.363 | 70.040 | +0.677 |
| 图像→视频主体保持 | 90.806 | 90.354 | -0.452 |
| 主体时间一致性 | 86.235 | 86.280 | +0.045 |
| 运动平滑度 | 94.245 | 94.094 | -0.151 |
| 动态程度 | 100.000 | 100.000 | +0.000 |
| 美学质量 | 59.466 | 59.765 | +0.299 |

数据来源为 2026-10-23《DreamX与LingBot：NPU对比H200八项指标报告》的 LingBot 部分。该子集中，七项质量类指标有四项 NPU 均值较高；图像到视频背景保持低 0.418 pp，主体保持低 0.452 pp，运动平滑度低 0.151 pp。动态程度表示有足够运动的视频比例。八项分别汇报，不合成为总分；相同 seed 未共享跨设备初始噪声。

### GIF 对比

左侧为 H200，右侧为 Atlas A2。固定展示五类场景各第一个样本；由原始 81 帧视频同步抽帧、按比例缩放及 GIF 量化生成，完整帧序列评分见上述质量表。

**室内 · indoor_01**

![LingBot Fast indoor_01 左 H200 右 Atlas A2](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/93aca300-028d-4556-9ee7-52ccbc6e2b50/lingbot-fast-h200-vs-npu-indoor_01-preview.gif)

**街景 · street_01**

![LingBot Fast street_01 左 H200 右 Atlas A2](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/1f0ee503-8bf1-4cdb-befa-e2d9759fb391/lingbot-fast-h200-vs-npu-street_01-preview.gif)

**自然 · nature_01**

![LingBot Fast nature_01 左 H200 右 Atlas A2](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/02edbd6c-1470-496f-ba4b-9ea5eed20f29/lingbot-fast-h200-vs-npu-nature_01-preview.gif)

**人与动物 · people_animals_01**

![LingBot Fast people_animals_01 左 H200 右 Atlas A2](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/5eea4c0b-3f94-4c39-a53f-92161484382a/lingbot-fast-h200-vs-npu-people_animals_01-preview.gif)

**复杂纹理 · complex_texture_01**

![LingBot Fast complex_texture_01 左 H200 右 Atlas A2](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/a4436745-3236-4636-89f8-85394e67f599/lingbot-fast-h200-vs-npu-complex_texture_01-preview.gif)

Profile 与质量结果对应 2026-10-23 归档中的运行版本；其运行文件摘要与当前接入分支存在差异，各版本的 manifest 摘要见[版本对应说明](#版本与验证证据)。上述两张表对应 Fast 模型。Base Cam 与 Act Preview 的完整权重生成结果见[示例计时](#示例计时)。

来源：[RFC #170](https://gitcode.com/cann/cann-recipes-embodied-ai/issues/170) 中的归档报告。当前提交不重新测量这些指标。

## 版本与验证证据

### 当前样例

适配代码在维护者自有开发库中完成，源版本提交为 `938e68038f25c1aa08682cc4d8442670ec1360c5`；该库非公开，不作为溯源依据。溯源以固定模型上游 [Robbyant/lingbot-world](https://github.com/Robbyant/lingbot-world) 的提交 `a43bec7f8091c83e9b30b16b912f6fc906236fa6` 为准，该提交为其 `main` 分支 HEAD；manifest 中 36 个具有上游对应关系的文件 SHA-256 已逐一对官方仓重算且全部一致，另 10 个为本适配新增文件。

当前部署 manifest SHA-256：`4cb75299deab6aaa3d4f36cd68fdda850c4d5d1a2092997ebad6299949d3005d`。全部 46 个部署文件的摘要见 [manifest](../../../world_model/lingbot-world/adaptor_manifest.json)。集成复核范围与命令见 [验证说明](#验证说明)。

### 完整生成示例

Fast Cam、Base Cam 和 Base Act Preview 的 81 帧视频及首次请求耗时来自 2026-10-23 验证，原始部署 manifest 为 `1f242b3758762a7ff899d92c3923ee91863937faaf831067e4c0b55638a4913a`。配置、权重版本和输出摘要见 [示例记录](../../../world_model/lingbot-world/example/results.json)。组件验证范围见[模型与入口](#模型与入口)及[预处理与工具](#预处理与工具)。

当前提交不重新测量整模型性能，不将历史完整生成结果表述为当前代码的新测量。原始日志与视频由维护者归档，可通过项目 Issues 联系维护者获取，并注明上游版本和 manifest 摘要。

### Profile 与质量对比

[RFC #170](https://gitcode.com/cann/cann-recipes-embodied-ai/issues/170) 中的两卡 93 帧 Profile 和 50 图 Fast 质量对比，对应 NPU manifest `df500c710a1d20909660b5f1d5b694517ead38950a6825e253d678a2dff60e5b`。指标、测量边界、评分设置和 GPU/NPU 配置差异见 [历史性能与生成质量](#历史性能与生成质量)。

历史性能和质量数据仅适用于对应版本及配置。Base Cam 与 Act Preview 不使用 Fast 的质量结果作为等价验收。

### SAM2 来源与许可

`sam_utils.py` 和 `video_predictor.py` 沿用[固定上游](https://github.com/Robbyant/lingbot-world/tree/a43bec7f8091c83e9b30b16b912f6fc906236fa6/wan/modules/animate/preprocess)的版权行，保留 Meta 声明和 Apache-2.0 许可副本。`sam2==1.1.0` 是 PyPI 分发包，其维护者主页与 Meta 原始仓库不同，来源及 SHA-256 见 [开源软件声明](../../../world_model/lingbot-world/Third_Party_Open_Source_Software_Notice)。

已核对该分发包的 `sam2_video_predictor.py` 与 [Meta 固定版本源码](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/sam2_video_predictor.py) 逐字节一致，两份 LICENSE 也一致。适配直接复用 SAM2 的构建和单帧推理方法。子类在 `track_step` 完成记忆编码后、掩码转存前执行填洞，关闭父类的 CUDA 填洞，避免重复处理。
