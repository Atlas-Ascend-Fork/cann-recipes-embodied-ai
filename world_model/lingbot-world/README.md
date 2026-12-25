# LingBot-World NPU 适配

基于固定版本 [Robbyant/LingBot-World](https://github.com/Robbyant/lingbot-world/tree/a43bec7f8091c83e9b30b16b912f6fc906236fa6)，提供 Atlas A2 的环境安装、源码适配和原生推理入口。

LingBot-World 根据图像、文本及相机或动作条件生成场景视频，面向可交互世界模拟。本样例覆盖 Fast 分块生成、Base 相机控制和独立 Act 权重推理。

| 功能 | Fast Cam | Base Cam | Base Act Preview |
|---|---|---|---|
| 完整权重生成 | 两卡实测 | 两卡实测 | 两卡实测 |
| 控制条件 | 相机轨迹 | 相机轨迹、act2cam | 动作与相机朝向 |
| 生成方式 | 分块生成、KV cache | 双专家、CFG、整段去噪 | 双专家、CFG、整段去噪 |
| NPU 算子 | 融合 Attention、RMSNorm、FP32 RoPE | 同左 | 同左 |
| 并行 | HCCL、FSDP、Ulysses | 同左 | 同左 |

保留上游采样器、offload、常驻缓存及附带 Python 模块。完整权重、组件与静态检查的范围见 [验证说明](../../docs/world_model/lingbot-world/README.md#验证说明)。

## 目录结构

适配代码与完整上游源码分开存放；检查脚本留在样例目录。

```text
lingbot-world/
├── README.md                 # 安装、快速运行与示例结果
├── LICENSE                   # Apache-2.0 许可证
├── install_npu.sh            # 环境安装入口
├── npu_adapt.sh              # 源码适配入口
├── adaptor_manifest.json     # 上游版本与部署文件校验
├── adaptor_patches/          # 上游补丁与应用器
├── dependency_patches/       # 固定依赖的兼容补丁
├── wan/                      # 设备选择、算子接口与 NPU 后端
├── requirements-*.txt        # 基础框架与模型依赖
├── constraints-npu.txt       # 依赖版本约束
├── environment.json          # 环境要求
├── weights.json              # 权重来源与版本
├── scripts/                  # 部署、数值、模型检查与示例计时
├── example/                  # 示例配置、计时与附件校验值
└── third_party_licenses/     # 第三方许可证
```

详细说明见[适配、优化与验证指南](../../docs/world_model/lingbot-world/README.md)。

## 环境与安装

| 项目 | 验证配置 |
|---|---|
| 硬件 | Atlas A2，64 GiB/卡，aarch64 |
| CANN / Python | 8.5.2 / 3.12，独立 Conda 环境 |
| PyTorch / torch-npu | 2.9.1 / 2.9.1 |
| 推理精度 | BF16 权重与激活，FP32 RoPE 和时间步 |

系统需预装 Git、Conda、匹配的驱动和 CANN Toolkit/Kernels。安装器在创建环境前校验 `ASCEND_HOME_PATH` 下的实际 CANN 版本是否与 `environment.json` 的 `cann` 字段一致，不一致即报错退出。从样例仓获取本适配：

```bash
git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
cd cann-recipes-embodied-ai/world_model/lingbot-world
```

进入本样例目录后执行。`RECIPE_DIR` 始终指向包含本 README 的目录。

```bash
export RECIPE_DIR="$(pwd)"
export WORKSPACE=/path/to/workspace
export SOURCE_DIR="$WORKSPACE/LingBot-World-upstream"
export ENV_PREFIX="$WORKSPACE/envs/lingbot-world-npu"
export CANN_ROOT=/path/to/cann

source "$CANN_ROOT/set_env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
npu-smi info
mkdir -p "$WORKSPACE"
git clone https://github.com/Robbyant/lingbot-world.git "$SOURCE_DIR"
git -C "$SOURCE_DIR" checkout --detach a43bec7f8091c83e9b30b16b912f6fc906236fa6
bash "$RECIPE_DIR/install_npu.sh" --source "$SOURCE_DIR" --env-prefix "$ENV_PREFIX"
conda activate "$ENV_PREFIX"
```

`SOURCE_DIR` 必须与适配目录分开。安装器支持 `--dry-run`（只预览，不创建环境、不写入源码；但 CANN 版本校验在预览前执行，因此仍需先加载匹配的 `set_env.sh`），拒绝覆盖未知源码修改，重复应用同版本适配幂等；权重需单独下载。依赖版本见 [constraints-npu.txt](constraints-npu.txt)，分步安装与故障排查见 [运行说明](../../docs/world_model/lingbot-world/README.md#运行说明)。

## 权重与输入

```bash
export MODEL_ROOT=/path/to/models
```

| 模型目录 | 权重来源 | 固定版本 |
|---|---|---|
| `LingBot-World-Fast` | [robbyant/lingbot-world-fast](https://huggingface.co/robbyant/lingbot-world-fast) | `b7a1db2d` |
| `lingbot-world-base-cam` | [robbyant/lingbot-world-base-cam](https://huggingface.co/robbyant/lingbot-world-base-cam) | `6fc824ff` |
| `lingbot-world-base-act-preview` | [robbyant/lingbot-world-base-act-preview](https://huggingface.co/robbyant/lingbot-world-base-act-preview) | `8eb7b95a` |

Fast 使用 Base Cam 目录中的 T5、VAE 和 tokenizer，DiT 从其 `lingbot_world_fast/` 链接加载。Base Cam 与 Act Preview 各自需要完整的高/低噪声专家权重；act2cam 使用 Base Cam 权重。下载命令及目录布局见 [运行说明](../../docs/world_model/lingbot-world/README.md#权重准备)，完整版本见 [weights.json](weights.json)。

示例输入来自固定上游 `examples/03` 和 `examples/05`，配置见 [example/results.json](example/results.json)。

## 快速运行

在已激活的环境中选择两张空闲 NPU，运行一次 Fast Cam 短程请求：

```bash
cd "$SOURCE_DIR"
export WAN_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs/fast

torchrun --standalone --nproc_per_node=2 "$RECIPE_DIR/scripts/run_example.py" \
  --source "$SOURCE_DIR" --entry generate_fast --metrics outputs/fast/metrics.json -- \
  --task i2v-A14B --size '480*832' \
  --ckpt_dir "$MODEL_ROOT/lingbot-world-base-cam" \
  --image examples/03/image.jpg --action_path examples/03 \
  --dit_fsdp --t5_fsdp --ulysses_size 2 --offload_model false \
  --frame_num 81 --base_seed 42 \
  --prompt "A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere." \
  --save_dir outputs/fast --save_file outputs/fast/generated.mp4
```

输出 `generated.mp4` 和各 rank 的 `metrics.rank*.json`。Base Cam、Act Preview、自定义输入及常驻运行见 [运行说明](../../docs/world_model/lingbot-world/README.md#运行说明)。

## 示例视频与耗时

以下为 2026-10-23 的完整生成基线；当前集成验证和历史运行版本的对应关系见[版本说明](../../docs/world_model/lingbot-world/README.md#版本与验证证据)。

两卡 Atlas A2，832×464、81 帧、16 FPS，seed 42，DiT/T5 FSDP 与 Ulysses=2。`480*832` 是原生 CLI 尺寸参数，实际输出按输入宽高比和模型网格对齐。

<!-- EXAMPLE_RESULTS -->

| 权重 | NPU 输出 | 生成设置 | 推理 / 视频编码 |
|---|---|---|---|
| Fast Cam | ![Fast Cam GIF 预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/2fb80497-1601-4de6-b897-15fd4234e367/lingbot-world-fast-ascend910b3-81frames-preview.gif) | 7 rollout，每轮 4 步 | **69.609 s** / 2.071 s |
| Base Cam | ![Base Cam GIF 预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/ad27a705-5261-4dfb-98c7-d2a8600c3b6a/lingbot-world-base-cam-ascend910b3-81frames-preview.gif) | UniPC，20 步，CFG 5，shift 10 | **355.808 s** / 4.191 s |
| Base Act Preview | ![Base Act Preview GIF 预览](https://raw.gitcode.com/Ea510chan/cann-recipes-embodied-ai/attachment/uploads/603a1a75-54a0-497a-adb7-845b040a3c13/lingbot-world-base-act-preview-ascend910b3-81frames-preview.gif) | UniPC，20 步，CFG 5，shift 10 | **352.657 s** / 4.194 s |

<!-- /EXAMPLE_RESULTS -->

计时取加载后的首次请求、各 rank 最大 `generate()` 耗时，无 profiler 或额外预热，包含条件编码、DiT、VAE 和返回输出；不含权重加载、输入图片读取和 MP4 编码。Fast 与 Base 的采样设置不同，不能直接据此评价同任务速度或质量。完整参数见 [example/results.json](example/results.json)，计时边界见 [验证说明](../../docs/world_model/lingbot-world/README.md#示例计时)。GIF 为 6 FPS、最大宽度 256 的循环预览，通过 GitCode 附件托管。附件、复现配置及校验值见[示例资源](https://gitcode.com/Ea510chan/cann-recipes-embodied-ai/issues/2)。

## 使用范围

- 完整权重示例使用两张 Atlas A2；单卡入口保留，但未验证完整权重的单卡内存需求。其他卡数、长程、多机及未列出的组合需单独验证。
- 融合 RMSNorm 与 FP32 RoPE 可能产生像素差异；这些示例不证明 GPU/NPU 感知质量等价，也不替代 VBench。
- Animate/S2V 和预处理提供上游 Python 接口，验证以组件为主。适配面向固定 LingBot1 推理源码，不包含训练、LingBot-World v2 或独立 Diffusers 格式权重的加载接口。

## 技术资料与来源

上游提交及部署校验见 [adaptor_manifest.json](adaptor_manifest.json)，权重来源见 [weights.json](weights.json)。适配代码采用 [Apache-2.0](LICENSE)。第三方归属和许可见 [开源软件声明](Third_Party_Open_Source_Software_Notice) 与 [许可证目录](third_party_licenses/)。模型权重及输入数据从原作者仓库获取并遵循对应许可。

## Citation

研究中使用 LingBot-World 时，请引用上游论文 [Advancing Open-source World Models](https://arxiv.org/abs/2601.20540)。

```bibtex
@article{lingbot-world,
      title={Advancing Open-source World Models},
      author={Robbyant Team and Zelin Gao and Qiuyu Wang and Yanhong Zeng and Jiapeng Zhu and Ka Leong Cheng and Yixuan Li and Hanlin Wang and Yinghao Xu and Shuailei Ma and Yihang Chen and Jie Liu and Yansong Cheng and Yao Yao and Jiayi Zhu and Yihao Meng and Kecheng Zheng and Qingyan Bai and Jingye Chen and Zehong Shen and Yue Yu and Xing Zhu and Yujun Shen and Hao Ouyang},
      journal={arXiv preprint arXiv:2601.20540},
      year={2026}
}
```
