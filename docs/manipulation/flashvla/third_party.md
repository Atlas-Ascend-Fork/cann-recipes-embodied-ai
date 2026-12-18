# 第三方来源、许可与修改说明

本样例依赖的源码、模型、tokenizer 和数据分别适用下列许可及访问条件。

| 来源 | 固定版本 / 范围 | 上游声明 | 本样例如何使用 |
| --- | --- | --- | --- |
| [FlashVLA 源码](https://github.com/z-lab/flashvla/tree/4848af839a7e7bca3c816aef6054127720bd03ab) | `4848af839a7e7bca3c816aef6054127720bd03ab` | [Apache-2.0](https://github.com/z-lab/flashvla/blob/4848af839a7e7bca3c816aef6054127720bd03ab/LICENSE) | 从上游克隆源码并以可编辑模式安装；不内嵌完整源码、不修改上游文件；运行时替换 RMSNorm/RoPE forward，保留原有的流式推理行为 |
| [FlashVLA pi0.5 LIBERO 权重](https://huggingface.co/z-lab/flashvla-pi05-libero/tree/97e5b5d8079cd1fab40da5cb5cea2144f4bbad50) | `97e5b5d8079cd1fab40da5cb5cea2144f4bbad50` | 模型卡标记 **Gemma**；说明从 `lerobot/pi05_base` 派生，适用 [Gemma Terms of Use](https://ai.google.dev/gemma/terms) 和 [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) | 用户自行下载并遵守条款；权重不修改、不转换、不纳入本仓；不能将权重标为 Apache-2.0 |
| [PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224/tree/35e4f46485b4d07967e7e9935bc3786aad50687c) | `35e4f46485b4d07967e7e9935bc3786aad50687c` | 模型页标记 **Gemma**，按其访问条件和条款取得 | 只下载 tokenizer 文件；不随本仓再分发、不下载其额外模型权重、不绕过授权 |
| [HuggingFaceVLA/libero 数据](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) | `86958911c0f959db2bbbdb107eb3e17c5f9c798e` | 数据卡标记 **Apache-2.0** | 下载演示数据并在本地生成回放输入；数据、图像和派生原始输出不纳入本仓 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | [MIT](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/LICENSE)，Copyright (c) 2023 Lifelong Robot Learning | 从外部 checkout 只读解析官方任务名映射；不复制任务映射源码、不运行仿真 |
| [LeRobot](https://github.com/huggingface/lerobot/tree/v0.5.1) | 0.5.1；PiGemma、processor 和配置 API | [Apache-2.0](https://github.com/huggingface/lerobot/blob/v0.5.1/LICENSE)，Copyright 2024 The Hugging Face team | 外部安装；NPU runtime 对设备工具增加兼容分支；保留 AdaRMS scale/shift/gate 语义 |
| [Transformers](https://github.com/huggingface/transformers/tree/v5.3.0) | 5.3.0 | [Apache-2.0](https://github.com/huggingface/transformers/blob/v5.3.0/LICENSE) | 外部依赖，不内嵌其源码 |
| [PyTorch](https://github.com/pytorch/pytorch/tree/v2.10.0)、[torch-npu](https://github.com/Ascend/pytorch/tree/v2.10.0) | 2.10.0 / 2.10.0 | 各自仓库的 [LICENSE](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE) / [LICENSE](https://github.com/Ascend/pytorch/blob/v2.10.0/LICENSE)，包含多方版权及第三方说明 | 外部匹配安装，调用 `npu_rms_norm` / `npu_rotary_mul`，不新增或修改算子源码 |
| [CANN pi0 recipe](https://gitcode.com/cann/cann-recipes-embodied-ai/tree/a06b9ab057eaa4f083651eca5c086e190f71ec2e/manipulation/pi0/infer_with_torch) | 参考时 revision `a06b9ab057eaa4f083651eca5c086e190f71ec2e` | 本仓 Apache-2.0 及原文件声明 | 参考 RMSNorm/RoPE 融合方向，重新适配 FlashVLA，不将不同模型样例的代码或指标直接替代本模型 |

## 样例代码与依赖

NPU 适配器、下载工具和回放脚本采用 Apache-2.0，源码文件包含版权和许可头。

样例在运行时适配 NPU 设备，保留模型的 BF16/FP32 混合精度。回放脚本使用固定噪声和初始缓存以便比较各配置，接入自己的推理程序时沿用模型原有的采样方式。

`constraints.txt` 固定依赖版本。102 个 Python 软件包 的许可声明字段、分类和许可文件名见 [dependency_licenses.json](dependency_licenses.json)，其中较长字段以摘要和 SHA256 记录；完整声明见原安装包和上游许可文件。

该清单包含 NumPy、h5py、Pillow、PyArrow、safetensors 和 huggingface-hub 等依赖。CANN toolkit、驱动及容器镜像适用各自分发条款。

## 获取模型与数据

模型、tokenizer 和演示数据由用户从对应上游获取。受访问权限限制的文件须先在上游完成访问申请，再使用下载工具。

仓库整体许可和声明见根目录 `LICENSE` 与 `DISCLAIMER.md`。
