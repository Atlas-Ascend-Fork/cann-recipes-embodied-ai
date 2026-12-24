# DreamX-World 昇腾 NPU 适配、优化与验证

DreamX-World 根据输入图像、文本和相机动作生成视频。以下两个示例来自 2026-10-23 的单卡 Ascend 910B3 验证基线，均生成 1280 × 704 的 81 帧视频。

| DreamX-World-5B（AR） | DreamX-World-5B-Cam |
|:---:|:---:|
| ![AR 自回归生成的视频预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/e80f70bc-083f-45aa-afc4-7fb2745df027/dreamx-world-5b-ar-ascend910b3-81frames-preview.gif) | ![Cam 相机控制生成的视频预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/7fa73f5b-0fda-4c64-b8a1-463a6c1eadae/dreamx-world-5b-cam-ascend910b3-81frames-preview.gif) |
| 单卡自回归推理 · [运行命令](#ar-单卡) | 单卡或 2 / 4 卡推理 · [单卡命令](#cam-单卡) · [多卡配置](#cam-多卡) |

**首次运行**　[安装环境](../../../world_model/dreamx-world/README.md#环境与安装) → [准备权重](../../../world_model/dreamx-world/README.md#权重) → [生成示例视频](../../../world_model/dreamx-world/README.md#快速运行)

**技术资料**　[适配与优化](#适配与优化) · [运行说明](#运行说明) · [验证说明](#验证说明) · [历史性能与生成质量](#历史性能与生成质量) · [版本与验证证据](#版本与验证证据)

## 适配与优化

适配基于 `AMAP-ML/DreamX-World` 的 `a1f4c6e5e45600718e5236955f2e0702e53fc275`。部署的文件及补丁摘要见 [adaptor_manifest.json](../../../world_model/dreamx-world/adaptor_manifest.json)。

### 优化依据与实测收益

AR 颜色校正在同一块内并行处理各帧，DiT RMSNorm 通过算子融合减少中间张量和算子提交。下表比较两项组件与各自上游实现的耗时。

| 检查与输入 | 参考实现 | 最终实现 | 耗时减少 |
|---|---:|---:|---:|
| CPU 颜色校正，1×33×704×1280×3，FP32 | 11.282 s | 4.233 s | 62.5% |
| AR RMSNorm，BF16，1×2640×3072 | 0.1275 ms | 0.0755 ms | 40.8% |
| AR RMSNorm，BF16，1×2640×768 | 0.1074 ms | 0.0755 ms | 29.7% |
| AR RMSNorm，BF16，1×512×3072 | 0.1069 ms | 0.0740 ms | 30.8% |

**CPU 颜色校正**使用 4 个工作线程，输出与参考实现逐位相同。表中是顺序测量的单次样本，OpenCV 线程数为 192。

**AR RMSNorm** 每种实现预热 10 次，随后交替测量 6 对样本，每个样本调用 30 次，取各样本平均耗时的中位数。测量首尾同步 NPU，包含 CPU 提交开销。BF16 融合会改变中间舍入。

组件原始数值见[验证摘要](../../../world_model/dreamx-world/recipe-validation.json)的 `numerical_summary`，复现见[复核命令](#复核命令)。整模型首次请求的测量见[示例计时](#示例计时)。

### Attention

使用 `torch_npu.npu_fusion_attention`，算子输入为 BNSD，对外保持连续 BSND 和原 query dtype。单 batch、非空、无显式长度及 causal/window mask 的输入直接返回转换后的算子结果，省去零输出分配和切片写回。

JSON 列表和 Python 元组的相同窗口参数先统一为元组，避免 `[-1, -1]` 被误判为需要构造 mask。其余输入使用通用路径，保留有效长度、padding、右下对齐 causal/window mask 及全 mask 行的行为。mask 分块大小为 512；KV 淘汰由上游模型控制。dropout、deterministic 和 GQA 等未支持参数仍显式报错。

### RoPE 与精度兼容

两套模型都用 `npu_rotary_mul(rotary_mode="interleave")` 在 FP32 下旋转，再转回输入 dtype。验证时分别与各自的上游表达式对照。

| 模型 | 位置索引 | 频率表与精度 |
|---|---|---|
| AR | 使用相对帧索引和时间偏移，跳过 padding | 将上游 complex128 频率表一次转换为 FP32 实数视图并缓存到 NPU。上游采用 FP64 复数运算。 |
| Cam | 使用整段视频的位置索引 | 按设备缓存 FP32 实数视图，保留 CPU/CUDA 使用的复数表。缓存独立于模型 buffer，避免随模型转为 BF16。上游先将激活转为 FP32，再与复数表计算。 |

时间步与 flow 转换保留 FP64。`to_fp64` 在同一设备分配并复制数据，复数拼接和索引通过实数视图完成。Cam 的 NPU 时间步投影使用 FP32。

### DiT RMSNorm

AR 与 Cam 的 `WanRMSNorm.forward` 在 NPU 上直接返回公共 `rms_norm` 的张量结果。输入与 weight 同设备、同 dtype（BF16/FP32），输入为 2–8 维非空张量、weight 匹配最后一维且无需 autograd 时调用 `npu_rms_norm`。其他输入继续执行各自的上游表达式；算子执行错误向调用方传播。

融合归一化及 affine 会改变 BF16 中间舍入。Cam 原表达式先 FP32 归约、转回输入 dtype 后乘权重，回退路径仍保持该顺序；AR 的回退保持输入 dtype 归约表达式。T5 和 VAE 不替换。数值测试与视频差异分别记录，不将执行成功等同于质量等价。

### CPU 颜色后处理

保持 OpenCV Lab 转换、NumPy mean/std、FP64 混合、FP32 写回和裁剪顺序。符合条件的 CPU FP32 输入一次复制为连续 HWC 输出，固定 4 个工作线程处理同一块内的不同帧。

首块为 9 帧，之后每块 12 帧。同块共享只读参考统计；消费全部任务结果并传播线程异常后，读取已校正末帧作为下一块参考。因此块间顺序、输入存储独立性和边界依赖保持不变。单帧、空帧、颜色强度为零、其他 dtype/device 等输入继续使用上游路径。

### Cam 原生推理模式

`wan/npu_backend/parallel.py` 为原生 Cam 序列并行提供 HCCL 进程组。Ulysses 通过 all-to-all 交换头维和序列维；Ring 逐轮传递 KV 块，按融合 Attention 的 softmax max/sum 合并输出，不全量聚合 KV。RoPE 使用各 rank 的全局 token 偏移，padding 保持恒等旋转。相机 PRoPE 继续使用上游的 head-parallel 或 all-gather 分支。

`wan/npu_backend/compilation.py` 接入 [TorchAir get_npu_backend](https://github.com/Ascend/torchair/blob/master/docs/zh/ascend_ir/api/torchair/get_npu_backend.md)。只在原生 `--compile_dit` 开启时编译 block；相机 PRoPE 在该模式下保留 eager，以满足数值精度要求。RoPE 延续其显式图边界。编译模式的首次请求包含图编译开销。

逐层卸载时，模型使用实际输入的 NPU 设备构造位置表，避免从 meta 权重推断执行设备。时间条件的两个模块保存为 FP32，并通过 Linear 的 Accelerate hook 加载参数；保留原有 FP32 时间条件计算。默认常驻模式的时间条件表达式不变。

Shell 入口在 `DREAMX_DEVICE=npu` 时使用 `ASCEND_RT_VISIBLE_DEVICES`；CUDA 分支仍使用原生变量。支持范围见 [样例快速入门](../../../world_model/dreamx-world/README.md#使用范围)。

### 执行范围

原生采样参数、rolling KV cache、相机 PRoPE、模型放置和低内存策略保持不变。AR 保留单设备推理。Cam 的 Ulysses/Ring 使用 HCCL；编译使用 TorchAir，逐层卸载使用 Accelerate 原生 hooks。FP8 在当前验证硬件上仍明确拒绝。设备选择与模型原生参数仍可设置，算子和后处理不提供实验实现切换。

Cam 只替换其已有算子的 NPU 执行实现，不增加 AR 颜色校正、chunk 划分、rolling KV 或自回归采样。Cam 的入口仅接入设备及原生运行模式；采样算法、VAE 解码和视频输出算法保持上游逻辑。

<details>
<summary>查看适配文件、补丁与部署校验</summary>

| 文件 | 职责 |
|---|---|
| `utils/runtime.py` | 显式选择 CUDA/NPU；NPU 使用 eager ACLNN（`jit_compile=False`） |
| `wan/npu_ops.py` | 上游适配调用的导出接口 |
| `wan/npu_backend/attention.py` | BNSD 融合 Attention、长度与 mask 处理 |
| `wan/npu_backend/rotary.py` | AR/Cam FP32 interleave 原生 RoPE |
| `wan/npu_backend/normalization.py` | AR/Cam 推理的原生 RMSNorm 条件派发 |
| `wan/npu_backend/frequency.py` | FP64 转换与复数频率拼接 |
| `wan/npu_backend/precision.py` | 复数索引、Cam 时间步精度与卸载兼容 |
| `utils/cpu_postprocess.py` | 保持颜色算法的块内逐帧并行 |
| `wan/npu_backend/parallel.py` | HCCL Ulysses/Ring 和分片 RoPE |
| `wan/npu_backend/compilation.py` | TorchAir 编译及必要的 eager 边界 |
| `adaptor_patches/apply.py` | 固定上游部署、摘要校验及写入回滚 |
| `scripts/check_*.py` | 独立运行的部署、数值与功能检查 |

`adaptor_patches/0001-npu-compatibility.patch` 直接描述固定上游到最终适配的差异；新增后端通过 overlay 安装。使用零上下文 diff，避免上游空白上下文与目标仓的空白清理检查冲突；应用前后仍逐文件校验 SHA-256。检查脚本位于样例的 `scripts/`，不部署进模型运行目录。

Attention、RMSNorm、复数频率拼接和 FP64 转换的源码位于仓库的 [module/wan_npu](../../../module/wan_npu)。安装器根据 manifest 的 `module_source` 校验并复制到上游 checkout 的 `wan/npu_backend/`。RoPE 的位置索引、Cam 卸载和并行逻辑由样例实现。

`adaptor_manifest.json` 记录固定上游、补丁摘要和部署文件摘要。安装器校验源码版本、拒绝覆盖未知修改；支持首次安装和当前版本重复应用，写入失败时恢复原文件。其他适配版本应使用新的固定上游 checkout。

</details>

## 运行说明

先按 [样例快速入门](../../../world_model/dreamx-world/README.md) 设置 `RECIPE_DIR`、`SOURCE_DIR`、`ENV_PREFIX` 和 `MODEL_ROOT`，加载 CANN 并激活环境。

```bash
cd "$SOURCE_DIR"
export DREAMX_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

### 自定义输入

AR 的 `--data_path` 和 Cam 的 `--input_dir` 均指向 JSON 数组。图像可使用绝对路径；相对路径从源码工作目录解析。

```json
[
  {
    "image_path": "/path/to/image.jpg",
    "caption": "A quiet room.",
    "action_seq": ["w"],
    "action_speed_list": [4]
  }
]
```

固定示例的文本和动作见 [input.json](../../../world_model/dreamx-world/examples/input.json)。更完整的输入约定见[固定上游说明](https://github.com/AMAP-ML/DreamX-World/blob/a1f4c6e5e45600718e5236955f2e0702e53fc275/README.md)。

### AR 单卡

```bash
python inference_ar_forcing.py \
  --config_path configs/dreamx-ar/causal_camera_forcing_5b.yaml \
  --model_name "$MODEL_ROOT/DreamX-World-Components" \
  --transformer_path configs/dreamx-ar \
  --base_checkpoint_path "$MODEL_ROOT/DreamX-World-5B/model.safetensors" \
  --data_path /path/to/inputs.json --output_folder outputs/ar \
  --num_output_frames 21 --chunk_relative \
  --color_correction_strength 1.0 --fps 16 --seed 42
```

`--num_output_frames` 是 latent 帧数，21 对应 81 个输出帧。AR 按可用内存放置模型，保留 rolling KV cache；CPU 颜色后处理固定块内 4 线程、块间顺序，不改变调用方的 PyTorch/OpenCV 全局线程设置。入口只使用一个进程。

### Cam 单卡

```bash
python inference_dreamx5b.py \
  --config_path configs/wan2.2/wan_ti2v_5b.yaml \
  --model_name "$MODEL_ROOT/DreamX-World-Components" \
  --transformer_path "$MODEL_ROOT/DreamX-World-5B-Cam" \
  --input_dir /path/to/inputs.json --output_dir outputs/cam \
  --cam_method prope --add_control_adapter \
  --sample_size 704 1280 --video_length 81 --fps 16 \
  --sampler_name Flow --guidance_scale 3.0 --shift 3 \
  --num_inference_steps 50 --seed 42 --weight_dtype bfloat16 \
  --ulysses_degree 1 --ring_degree 1
```

Cam 使用独立 Cam 权重，默认单设备 eager；保留原生双向去噪、CFG、相机和输出流程。

### Cam 可选模式

在上述命令中选择对应参数；原生参数名 `GPU_memory_mode` 同样用于 NPU。

| 功能 | 参数 | 使用说明 |
|---|---|---|
| 采样器 | `--sampler_name Flow` / `Flow_Unipc` / `Flow_DPM++` | UniPC 小矩阵求解回退 CPU |
| DiT 编译 | `--compile_dit` | TorchAir；RoPE/PRoPE 保留 eager，首次调用包含编译开销 |
| 模型卸载 | `--GPU_memory_mode model_cpu_offload` | 降低设备内存占用，增加主机与设备传输 |
| 逐层卸载 | `--GPU_memory_mode sequential_cpu_offload` | 保持 FP32 时间条件计算，增加主机与设备传输 |
| LoRA | `--lora_path /path/to/adapter.safetensors --lora_weight 0.55` | 已测合成适配器；外部适配器质量需单独验证 |
| FSDP | `--fsdp_dit --fsdp_text_encoder` | 与多卡启动结合；已测两卡 Ulysses 组合 |

### Cam 多卡

多卡将入口替换为 `torchrun --standalone --nproc_per_node=N inference_dreamx5b.py`，并配置：

| 模式 | N | `ASCEND_RT_VISIBLE_DEVICES` 示例 | `--ulysses_degree` | `--ring_degree` |
|---|---:|---|---:|---:|
| Ulysses | 2 | `0,1` | 2 | 1 |
| Ring | 2 | `0,1` | 1 | 2 |
| 混合 | 4 | `0,1,2,3` | 2 | 2 |

使用实际分配的空闲卡；进程数必须等于两个 degree 的乘积，头数需被 Ulysses degree 整除。并发分布式作业应隔离设备和 HCCL 端口范围，参见 [HCCL_IF_BASE_PORT](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0074.html)。已测组合见 [验证说明](#验证说明)，单项通过不表示任意组合均通过。

FP8 和未实现的 Plücker 控制在 NPU 入口明确报错。完成推理后检查退出码、视频解码、帧数和尺寸。

### 分步安装

创建并激活独立环境；如果已按本指南创建该环境，跳过创建命令：

```bash
conda create --yes --no-default-packages --prefix "$ENV_PREFIX" python=3.12 pip
conda env config vars set --prefix "$ENV_PREFIX" PYTHONNOUSERSITE=1
conda activate "$ENV_PREFIX"
unset PYTHONHOME
```

检查源码适配条件，安装基础框架并检查运行环境：

```bash
python "$RECIPE_DIR/adaptor_patches/apply.py" --source "$SOURCE_DIR" --check
env -u PYTHONPATH python -m pip install -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-runtime.txt"
python "$RECIPE_DIR/scripts/check_runtime.py" --framework-only
```

应用补丁并安装模型依赖：

```bash
python "$RECIPE_DIR/adaptor_patches/apply.py" --source "$SOURCE_DIR"
env -u PYTHONPATH python -m pip install -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-npu.txt"
```

检查依赖关系、固定包版本和 NPU 可用性，并记录安装结果：

```bash
env -u PYTHONPATH python -m pip check
python "$RECIPE_DIR/scripts/check_runtime.py"
env -u PYTHONPATH python -m pip freeze > "$CONDA_PREFIX/installed-packages.txt"
```

<details>
<summary>查看依赖版本、运行环境检查和重复安装行为</summary>

`requirements-runtime.txt` 列出基础框架及 CANN 所需的 Python 依赖，`requirements-npu.txt` 列出模型直接依赖；两者均加载 `constraints-npu.txt` 中的固定版本。`check_runtime.py` 根据该约束文件核对版本，默认检查全部受约束软件包；`--framework-only` 检查基础框架及 CANN 所需的 Python 依赖。两种模式均检查 Python、Conda 环境、框架导入和 NPU 可见性。pip 命令仅在执行期间移除 `PYTHONPATH`，使依赖安装与 `pip check` 限定在 Conda 环境中；运行时检查保留 CANN 导出的路径。

这些文件不构成全部间接依赖的完整锁文件，运行时检查不替代模型推理或驱动与 CANN 的兼容性验证。安装使用当前配置的软件源。

源码补丁及新增文件由 `adaptor_manifest.json` 管理。应用程序校验上游提交和文件摘要，拒绝不兼容的本地修改。对于已完整应用且文件内容未被修改的源码，重复执行不会重复打补丁。应用完成后，在源码目录生成 `.npu-adaptation.json`；Git HEAD 保持为固定上游提交。

</details>

### 故障排查

后端检查命令、测试对象及已执行的检查项目见 [验证说明](#验证说明)。

| 问题 | 检查项 |
|---|---|
| 上游提交不匹配 | 核对 `git -C "$SOURCE_DIR" rev-parse HEAD` 与 `adaptor_manifest.json`；在指定提交的独立源码目录应用适配。 |
| 文件冲突或部分补丁已应用 | 保存本地修改，检查冲突文件；重新准备指定版本源码后再应用完整适配包。 |
| NPU 不可见或框架加载失败 | 检查驱动、CANN 环境变量、设备权限及基础框架版本。 |
| Python 依赖冲突 | 使用本指南的基础环境、依赖清单和版本约束；核对 `installed-packages.txt`。 |
| 权重缺失或加载失败 | 核对模型版本、文件完整性和[权重目录布局](../../../world_model/dreamx-world/README.md#权重)。 |
| 设备内存不足 | 核对可见设备数、并行配置、模型放置及视频长度；设备需求随输入和配置变化。 |

上游面向 CUDA 的安装命令可能包含不适用的软件包版本；NPU 环境依赖以本指南为准。

## 验证说明

**验证环境**　Ascend 910B3（64 GiB） · aarch64 · CANN 8.5.2 · Python 3.12 · PyTorch / torch-npu 2.9.1

| 验证版本 | 已测内容 | 记录 |
|---|---|---|
| 公共算子接入后 | 部署与补丁重放、CPU Attention 与 RMSNorm、AR/Cam 单卡组件 | [复核命令](#复核命令) |
| 公共算子接入前（manifest `35034d34…`） | 编译、卸载、LoRA、VAE 及多卡回归 | [检查项目](#改动与检查的对应关系) |
| 完整生成基线（2026-10-23） | AR/Cam 完整权重生成、视频校验及 81 帧示例耗时 | [生成验证](../../../world_model/dreamx-world/recipe-validation.json) · [示例计时](#示例计时) |
| RFC 历史评测 | AR 的 93 帧 Profile 和 50 对视频的 VBench 评测 | [对比结果](#历史性能与生成质量) · [版本对应](#版本与验证证据) |

### 完整权重验证（2026-10-23 基线）

输入使用 [input.json](../../../world_model/dreamx-world/examples/input.json) 和固定上游的 `demo/36_Tilt_Down.png`，1280×704、16 FPS、seed 42、BF16；Cam 使用 PRoPE、CFG 3、shift 3。下列输出均通过完整解码、帧数、尺寸和非恒定画面检查。

| 模型与模式 | 卡数 | 输出帧数 / 去噪步数 |
|---|---:|---|
| AR 原生示例 | 1 | 81 帧，7 rollout × 4 步 |
| Cam Flow 示例 | 1 | 81 / 50 |
| Cam UniPC、DPM++ | 1 | 各 13 / 4 |
| Cam TorchAir | 1 | 13 / 4 |
| Cam model / sequential offload | 1 | 各 5 / 2 |
| Cam Ring | 2 | 13 / 4 |
| Cam Ulysses＋DiT/T5 FSDP | 2 | 13 / 4 |
| Cam Ulysses 2 × Ring 2 | 4 | 13 / 4 |

示例复现使用 [样例快速入门](../../../world_model/dreamx-world/README.md#快速运行) 的两条命令。其他功能配置使用 [Cam 单卡](#cam-单卡)一节的原生入口，输入设为 `$RECIPE_DIR/examples/input.json`，帧数和步数按上表替换；对应采样器、编译、卸载和并行参数见 [Cam 可选模式](#cam-可选模式)。每个输出目录应独立。

单卡采样器、编译和卸载的完整权重验收使用加载后复用模型的请求；表中模式可通过原生 CLI 独立复核，功能测试时间不作为首次请求性能基线。组件检查的 LoRA 使用合成适配器，独立 VAE 使用完整权重。

### 示例计时

两套模型均使用加载后的首次请求，各一个样本，PyTorch CPU 线程数 4。计时期间没有并发的本适配验证任务；主机不保证独占，不提供稳定性或 P95/P99 结论。原始数值、峰值分配内存与视频摘要见 [timings.json](../../../world_model/dreamx-world/examples/timings.json)。

单位为秒，生成 FPS 为输出总帧数除以推理耗时。

| 权重 | 模型准备 | 推理 | 视频编码 | 请求至 MP4 完成 | 生成 FPS | 平均秒/帧 |
|---|---:|---:|---:|---:|---:|---:|
| DreamX-World-5B（AR） | 371.643 | **49.294** | 2.893 | 52.187 | 1.643 | 0.609 |
| DreamX-World-5B-Cam | 199.806 | **699.821** | 4.845 | 704.665 | 0.116 | 8.640 |

- 模型准备：进入原生 `main` 到输入 JSON 读取之前，包含配置、权重加载和设备放置，不包含 Python 导入启动时间。
- 推理：读取输入 JSON 到输出交给原生视频写入器，包含图像、文本、相机输入处理、去噪、VAE 解码及模型原生后处理；AR 包含 CPU 颜色校正。
- 视频编码：原生写入器调用的墙钟时间；与推理分别记录。
- 仅在请求开始和输出就绪同步 NPU；无 profiler、逐层 hooks、在线 FLOPs、额外预热。同步后的结果使用 `perf_counter` 计时。
- 81 帧包含参考首帧；“平均秒/帧”是总耗时均摊，不能当作流式逐帧延迟。16 FPS 是视频播放速率，不是推理速度。

这两套模型的采样算法和去噪步数不同，表格不构成同任务速度或质量排名。完整解码、尺寸、帧数及非恒定画面检查通过；尚无 GPU/NPU 感知质量等价结论。

### 改动与检查的对应关系

| 改动 | 可复核检查 | 验收内容 |
|---|---|---|
| 补丁、overlay、安装事务 | `check_deployment.py`、`check_recipe.py` | 固定版本、全部部署哈希、首次安装、幂等、拒绝未知修改、HEAD/index 保留、写入失败回滚、shell 的 NPU/CUDA 设备派发（模拟解释器） |
| 依赖与设备选择 | `check_runtime.py`、`check_auxiliary_npu.py` | Python/框架/依赖版本、NPU 可见性、内存查询与模型移入移出、动态参数卸载、随机种子 |
| Attention | `check_attention_npu.py`、`check_recipe.py --cpu` | 融合/通用路径、连续性、BF16/FP16/FP32、变长、因果/窗口、空输入和全 mask 行；JSON 列表/元组等价且全局窗口不构造 mask |
| AR RoPE、RMSNorm、精度与 cache | `check_ar_rope_npu.py`、`check_rmsnorm_npu.py`、`check_ar_backbone_npu.py` | 生产形状、相对索引、padding、回退及梯度、四个 chunk 和 rolling KV 淘汰、flow 转换 |
| Cam RoPE、RMSNorm、时间条件与 PRoPE | `check_cam_npu.py` | 18480 token 形状、非零相机分支、batch 1/2、逐 token 时间步、频率缓存和数值回退 |
| CPU 颜色后处理 | `check_cpu_postprocess.py` | 与上游串行算法逐位一致；块边界、多 batch、布局、dtype、参考帧、输入所有权及线程异常 |
| Ulysses、Ring、混合并行与 FSDP | `check_parallel_npu.py` | 2/4 卡 Attention、真实两层骨干、非零相机控制、分片位置及 padding；DiT/T5 分片 |
| 编译、两种卸载、采样器 | `check_modes_npu.py` | 实际 TorchAir 计算图、重复及改变输入、连续卸载调用；Flow/UniPC/DPM++ CPU/NPU 数值对照 |
| LoRA | `check_lora_npu.py` | Cam 加载/合并/解除合并；AR 的实际 PEFT 目标模块。使用合成适配器 |
| 独立 VAE 和精度工具 | `check_auxiliary_npu.py` | 完整 VAE 权重编码/解码、FP64 扩展、复数索引/拼接、autocast、计时同步；提前拒绝不支持的入口 |
| 完整模型与输出 | 原生入口和 `examples/run_example.py` | 两套独立权重、原生输入/相机/文本编码、DiT、VAE、后处理、视频写入及完整解码 |

逐文件覆盖由 JSON 的 `file_coverage` 给出。测试覆盖适配改动及声明支持的执行路径，不等于穷举上游全部参数组合。

### 复核命令

按[环境与安装](../../../world_model/dreamx-world/README.md#环境与安装)完成安装，并按[权重说明](../../../world_model/dreamx-world/README.md#权重)准备模型。确认 `RECIPE_DIR`、`SOURCE_DIR` 和 `MODEL_ROOT` 指向相应目录后，在已激活的环境中依次执行以下检查。

#### 部署与 CPU

```bash
python "$RECIPE_DIR/scripts/check_deployment.py" --source "$SOURCE_DIR"
python "$RECIPE_DIR/scripts/check_recipe.py" --source "$SOURCE_DIR" --cpu
python "$RECIPE_DIR/scripts/check_cpu_postprocess.py" --source "$SOURCE_DIR"
```

#### 单卡 NPU

加载 CANN，选择一张空闲 NPU。

```bash
cd "$SOURCE_DIR"
export DREAMX_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
python "$RECIPE_DIR/scripts/check_runtime.py"
mkdir -p outputs/checks
python "$RECIPE_DIR/scripts/check_attention_npu.py" --output outputs/checks/attention.json
python "$RECIPE_DIR/scripts/check_rmsnorm_npu.py"
python "$RECIPE_DIR/scripts/check_ar_rope_npu.py"
python "$RECIPE_DIR/scripts/check_ar_backbone_npu.py"
python "$RECIPE_DIR/scripts/check_cam_npu.py"
python "$RECIPE_DIR/scripts/check_modes_npu.py" --output outputs/checks/modes.json
python "$RECIPE_DIR/scripts/check_lora_npu.py" --output outputs/checks/lora.json
python "$RECIPE_DIR/scripts/check_auxiliary_npu.py" --vae-path "$MODEL_ROOT/DreamX-World-Components/Wan2.2_VAE.pth" --output outputs/checks/auxiliary.json
```

#### 双卡与四卡并行

按实际分配修改设备编号，依次运行以下命令。每个 rank 单独输出结果。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
mkdir -p outputs/checks
torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/check_parallel_npu.py" --ulysses 2 --ring 1 --fsdp --output outputs/checks/fsdp2
torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/check_parallel_npu.py" --ulysses 1 --ring 2 --output outputs/checks/ring2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
torchrun --standalone --nproc_per_node=4 "$RECIPE_DIR/scripts/check_parallel_npu.py" --ulysses 2 --ring 2 --output outputs/checks/hybrid4
```

多个分布式作业同时运行时，需要独立的设备及 HCCL 端口范围；仅改变 torchrun 的 rendezvous 端口不足以隔离 HCCL。端口设置参见 [HCCL_IF_BASE_PORT](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0074.html)。

### 数值与支持边界

- 原生 RMSNorm 会改变 BF16 中间舍入；AR/Cam 各自保留未融合输入的原表达式。RoPE 使用 FP32 interleave。通过标准见检查脚本中的断言；JSON 中的误差最大值为观测结果。
- TorchAir 编译普通 DiT block，RoPE/PRoPE 使用 eager 以满足精度要求。UniPC 的小矩阵求解回退 CPU。
- FP8 不支持验证环境；固定上游 AR 入口没有分布式切分，Cam 没有实现 Plücker 控制分支，NPU 入口明确拒绝。
- Shell 设备派发使用模拟解释器验证，完整推理通过 Python 入口运行。可选 Excel 写入仅检查计时调用边界。
- 本页记录 NPU 与 CPU 数值参考验证；AR 视频的 VBench 归档结果及对应版本见 [历史性能与生成质量](#历史性能与生成质量) 和 [版本与验证证据](#版本与验证证据)。验证范围以本页列出的 dtype、分辨率、模式和拓扑为准。
- 使用已安装的独立 Conda 环境验证；安装器执行 dry-run，并验证补丁事务，未重新创建完整环境。

### 提交与证据

部署校验覆盖固定版本、摘要、幂等应用、未知修改拒绝及失败回滚。合入样例仓时需遵循其贡献指南，通过未放宽规则的 pre-commit 及云端 CodeCheck；本地检查通过不代表云端流水线已通过。

仓库提供验证摘要、复核脚本、输入和示例输出。原始执行日志与逐例数据由维护者归档，不随代码分发；可通过项目 Issues 联系维护者获取，并注明上游提交与 manifest SHA-256。

### 本地代码检查

在仓库根目录执行原始 pre-commit 配置，并检查样例的格式和常见静态问题：

```bash
pre-commit run --files $(git ls-files module/wan_npu world_model/dreamx-world docs/world_model/dreamx-world) README.md
ruff check --preview --line-length 120 --select E,F,I,B023,S101 --ignore E402,F401 module/wan_npu world_model/dreamx-world
```

这里保留延迟加载与框架注册所需的导入，不修改目标仓库门禁配置。Attention 保留原生位置参数与关键字参数的调用方式，并检查重复或未知参数。上述本地检查不能替代云端 `Turing_python_1024` 规则集。

## 历史性能与生成质量

以下为 [RFC #169](https://gitcode.com/cann/cann-recipes-embodied-ai/issues/169) 使用的归档结果，运行版本与当前部署 manifest 不同；版本对应及复核范围见 [版本与验证证据](#版本与验证证据)。2026-10-23 基线的 81 帧示例计时见[示例计时](#示例计时)。

### Profile

以下为 2026-10-23 归档的 DreamX-World-5B AR classroom 短程结果。两端均为单卡、1280×704、93 帧输出（92 个新增帧）、16 FPS 播放、seed 42；24 latent 帧、8 个 rollout，每轮 4 次去噪和 1 次 KV 更新 forward。

| 指标 | Ascend 910B3 | NVIDIA H200 |
|---|---:|---:|
| 生成耗时（s） | 54.657898 | 20.652421 |
| 新增帧吞吐（FPS） | 1.683197 | 4.454684 |
| 每新增帧摊销（ms） | 594.107589 | 224.482837 |
| allocated 峰值显存（GiB） | 42.816172 | 42.839569 |
| reserved 峰值显存（GiB） | 50.833984 | 48.464844 |
| DiT forward 次数 | 40 | 40 |
| Profile 总生成时间（s） | 56.451581 | 25.300535 |
| Profile 初始 VAE 编码 Host（s） | 0.462719 | 0.312543 |
| Profile VAE 解码 Host（s） | 8.124672 | 4.869523 |
| Profile CPU RGB 后处理 Host（s） | 11.537390 | 8.759664 |

生成耗时覆盖输入图像预处理至最终 CPU RGB 就绪，排除模型加载、视频编码及 trace 导出。Profile 的 Host 区间包含框架提交和等待；各阶段与设备计算存在重叠。数值按归档《DreamX 完整性能报告》及《DreamX-H200-report》的原统计结果列示。

### 生成质量对比

DreamX-World-5B AR 使用同一固定 50 图子集，覆盖室内、街景、自然、人/动物和复杂纹理五类，每类 10 图。两端各生成 50 个视频，配置为 1280×704、81 帧、16 FPS、seed 42、相机动作 `wk`、速度 6、chunk-relative 和颜色校正强度 1.0；输入图片 SHA-256、prompt 和权重收据已核对。

评分采用官方 VBench `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`、`custom_input` 模式，在同一 H200 环境评估两端视频。表中为 0–100 刻度，差值为 NPU − H200，单位为百分点（pp）。

| 指标 | H200 | NPU | 差值（pp） |
|---|---:|---:|---:|
| 图像→视频背景保持 | 96.670 | 96.654 | -0.016 |
| 背景时间一致性 | 90.527 | 90.834 | +0.307 |
| 成像质量 | 65.431 | 66.514 | +1.083 |
| 图像→视频主体保持 | 93.303 | 93.379 | +0.076 |
| 主体时间一致性 | 87.133 | 87.664 | +0.531 |
| 运动平滑度 | 97.335 | 97.241 | -0.093 |
| 动态程度 | 100.000 | 100.000 | +0.000 |
| 美学质量 | 54.918 | 55.906 | +0.988 |

数据来源为 2026-10-23《DreamX与LingBot：NPU对比H200八项指标报告》的 DreamX 部分。该子集中，七项质量类指标有五项 NPU 均值较高；运动平滑度低 0.093 pp，图像到视频背景保持低 0.016 pp。动态程度表示有足够运动的视频比例。八项分别汇报，不合成为总分；相同 seed 未共享跨设备初始噪声。

### 对比视频

五类固定样本的 H200/NPU 并排 GIF 及附件校验记录见[资源 Issue](https://gitcode.com/Ea510chan/cann-recipes-embodied-ai/issues/1)和 [RFC #169](https://gitcode.com/cann/cann-recipes-embodied-ai/issues/169)。模型权重、数据集及媒体二进制不随样例分发。

## 版本与验证证据

### 当前部署版本

适配代码在维护者的非公开仓库中完成，源提交为 `9c787a102e65ce9b433a10bf643d8a2bce711b49`。公开溯源以 [AMAP-ML/DreamX-World 的固定提交](https://github.com/AMAP-ML/DreamX-World/tree/a1f4c6e5e45600718e5236955f2e0702e53fc275) `a1f4c6e5e45600718e5236955f2e0702e53fc275` 为准。

当前部署 manifest 的 SHA-256 为 `39f6f771d0e978d8319de062c3b5be5e36a5e6f5a937f2c474bd304e817671b2`，33 个部署文件的摘要见 [manifest](../../../world_model/dreamx-world/adaptor_manifest.json)。各版本的实测范围见[验证说明](#验证说明)，命令见[复核命令](#复核命令)。

81 帧 AR/Cam 示例与完整生成验证对应 manifest `120d77429552b26ec45143f02f950775a95588392bc7440799d5714a9cae18af`，数据分别见 [examples/timings.json](../../../world_model/dreamx-world/examples/timings.json) 和 [recipe-validation.json](../../../world_model/dreamx-world/recipe-validation.json)。当前代码保留模型权重、采样配置和原生接口，但未重新采集整模型性能。AR 的 49.294 s 与历史 Profile 的 54.658 s 使用不同帧数和输入，不能当作前后优化测量。

### 历史 Profile 与质量结果

[RFC #169](https://gitcode.com/cann/cann-recipes-embodied-ai/issues/169) 使用 2026-10-23 的 `DreamX 详细报告与数据归档.zip`、`DreamX-H200-report.html` 和 `八项指标完整报告与明细.zip`。结果摘录见 [历史性能与生成质量](#历史性能与生成质量)。

历史 NPU Profile 与质量归档的适配 manifest 摘要均为 `e5ce50165b6e873c82831886b254f6e0a5a8c24247da551bdbd1e6e679a2f1f4`。其固定模型上游与当前版本相同，但部署文件集合不同。

<details>
<summary>查看影响历史结果复现的代码差异</summary>

以下列出与数值、执行路径和支持模式有关的变化。

- `rms_norm` 的回退计算移入公共模块。AR 在输入 dtype 下归约，Cam 在 FP32 下归约，两者都在乘权重前转回输入 dtype。
- `wan/npu_backend/attention.py` 将 `window_size` 统一为 tuple，处理 checkpoint JSON 的 list 表示，使等价的全局窗口进入融合路径。该分支可能影响执行性能；当前版本的列表/元组一致性覆盖见 `check_attention_npu.py` 与既有验证记录。
- `inference_ar_forcing.py` 新增 NPU 多进程提前拒绝；归档 AR 使用单进程。
- `wan/npu_backend/precision.py` 为带 Accelerate hook 的 Linear 保留模块调用，支持 Cam sequential offload 的参数装载；无 hook 的 FP32 Linear 公式保留。
- `dist/fuser.py`、`dist/wan_xfuser.py` 从单卡占位接口扩展为 NPU Ulysses/Ring 及分片 RoPE，并统一 autocast 入口。
- `inference_dreamx5b.py` 增加 Cam TorchAir、sequential offload 的 FP32 条件模块设置，以及未实现相机分支的提前拒绝。
- `models/wan_transformer3d.py` 接入 Cam 融合 RMSNorm、FP32 RoPE 与频率缓存，并兼容卸载时的 meta 参数和设备选择。

当前部署还包含两个 shell 入口、计时工具、VAE 2.2、公共频率函数和 Cam 并行及编译后端。历史独有的两个 `deployment/test_*.py` 不随样例部署，当前检查集中在 `scripts/`。

</details>

### 本次目录集成复核

复核基于目标仓库 master 提交 `21a5ed789ceb2a4b72277573f5ec5ec531b92ee1`，在独立固定上游副本中执行：

```bash
python world_model/dreamx-world/adaptor_patches/apply.py --source "$SOURCE_DIR"
python world_model/dreamx-world/scripts/check_recipe.py --source "$SOURCE_DIR"
python world_model/dreamx-world/scripts/check_deployment.py --source "$SOURCE_DIR"
```

部署摘要、Python 语法、补丁重放、首次应用、幂等、未知改动拒绝、故障回滚及 HEAD/index 保留检查通过；shell 的 NPU/CUDA 派发通过模拟解释器检查。代码风格使用目标仓库原始 `.pre-commit-config.yaml`，不放宽规则。云端 CodeCheck 与 CLA 结果以 PR 检查为准。
