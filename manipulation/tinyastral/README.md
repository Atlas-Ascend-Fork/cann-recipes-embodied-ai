# TinyAstral 昇腾推理样例

TinyAstral 是一个“大模型进化、小模型部署”的具身操作智能体：约 180B 的开源大模型权重保持冻结，只改进它所在的运行框架（harness，包括工具、反馈、记忆和失败恢复）；随后把进化后的能力连同推理过程蒸馏给 0.8B–4B 的学生模型，学生模型在同一套 harness 中接替大模型，看图、思考、调用感知与运动工具，并根据执行反馈纠错。

- 论文：[TinyAstral: Transferring Self-Evolving Harnesses to Tiny Generalist Manipulation Agents](https://arxiv.org/abs/2610.41216)
- 代码：[Garfield-kh/TinyAstral](https://github.com/Garfield-kh/TinyAstral)
- 主页：[garfield-kh.github.io/TinyAstral](https://garfield-kh.github.io/TinyAstral/)
- 权重：[kehong/TinyAstral-weights](https://huggingface.co/kehong/TinyAstral-weights)（`4b/`、`2b/`、`0.8b/`）

TinyAstral 的昇腾推理实现已包含在上游仓库中。因此本样例不复制模型源码或补丁，只提供固定版本的环境准备，以及规划模型服务、SAM3 感知服务和服务自检的启动脚本。

## 固定版本

样例默认使用以下版本，下文源码路径均相对上游 TinyAstral 的该 commit：

| 组件 | 固定版本 |
|---|---|
| [Garfield-kh/TinyAstral](https://github.com/Garfield-kh/TinyAstral) | commit `e2c64d95f74fe6bfebf4895a2d8d25f5396a8141` |
| SGLang 昇腾镜像 | `quay.io/ascend/sglang:v0.5.19-cann9.0.0-910b@sha256:19beb175fe8b5a636a14c0f8a95aa92686a36e09b826f214be476b2ae22e7188`（SGLang v0.5.19，CANN 9.0.0） |
| [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | commit `967fdd651f71ca14949122fed4c918a778ca9334` |
| SAM3 conda 环境 | Python 3.11，torch 2.10.0，torch_npu 2.10.0，torchvision 0.25.0 |

`main-cann9.0.0-910b` 是随主线滚动更新的标签，不同时间拉取得到的镜像内容不同，因此样例改用发布版标签并附带 digest 固定镜像。v0.5.19 是包含 SGLang revision `20a491d1d311553bbab3f22e19bbafb86ef3c0cc` 的首个发布版；下文“参考精度与性能”中有一部分数据测于 `main-cann9.0.0-910b` 在该 revision 时的构建（该构建已不再由 quay.io 提供），其余在本样例固定的 v0.5.19 镜像上测得，表中逐项注明。

## 推理流程

TinyAstral 在 Huawei Ascend Atlas A2 上由三类进程组成，harness 只通过两个 HTTP 接口与昇腾侧交互：

1. 规划模型服务：TinyAstral-0.8B / 2B / 4B 由 SGLang 昇腾后端在容器中部署，提供 OpenAI 兼容接口；每一步接收相机图像与历史反馈，输出思考过程和一次工具调用；
2. 感知服务：SAM3 基于 `torch_npu` 运行，提供 `/seg` 开放词汇分割接口，供 harness 的感知工具调用；
3. harness 与仿真器（或真机）：与模型和芯片解耦，按上游文档接入 RoboTwin、Guava、LIBERO-PRO 等评测或真机闭环控制，无需修改。

发布的学生模型 checkpoint 可在昇腾上直接加载，无需转换。

## 昇腾执行路径

| 模块 | 昇腾上的实现 | 源码位置 |
|---|---|---|
| 规划模型 | SGLang 昇腾后端，启动参数 `--device npu --attention-backend ascend --mm-attention-backend ascend_attn`，bf16，上下文 32768 | `serving/npu/npu_start_server.sh` |
| 推理容器 | SGLang 昇腾镜像，容器内只映射一张 NPU，`ASCEND_RT_VISIBLE_DEVICES` 恒为 0 | `serving/npu/npu_create_container.sh` |
| SAM3 设备与注意力 | 检测到 `torch.npu` 时选择 `npu`，跳过 `sdpa_kernel` 后端选择，由 `torch_npu` 选用融合算子 | 上游 `docs/npu.md` 的 “SAM3 on Ascend” |
| SAM3 服务 | `torch_npu` 下的 `/seg` 接口，同时返回服务端耗时 | `perception/sam3_srv_npu.py`、`serving/sam3/sam3_npu.sh` |

## 参考精度与性能

以下数据在 Huawei Ascend Atlas A2 单卡上实测，规划模型为 Hugging Face 发布的 TinyAstral-4B 权重（bf16），服务方式与本样例相同（SGLang 昇腾后端 + `torch_npu` 版 SAM3），LIBERO-PRO 仿真运行在同一服务器的鲲鹏 CPU 上。

| 项目 | 实测值 | 测量条件 |
|---|---|---|
| LIBERO-PRO 严格成功率 | 77.7%（233/300） | 全协议 300 局，8 局并发，单局墙钟上限 450 s；其中 243 局使用 `main-cann9.0.0-910b`（revision `20a491d`）构建，57 局使用 v0.5.19 镜像 |
| 单路解码速度 | 79.0–81.1 tok/s | v0.5.19 镜像，单请求回放 6 条带图像的录制请求 |
| 一次模型调用耗时 | 8.26 s | 上述 300 局中全部模型调用的平均值，含思考文本与工具调用的完整生成 |
| 一局耗时 | 60.1 s | 上述 300 局中模型自主结束的局（246 局）的中位数，含模型思考与仿真执行，不含录像 |
| 前缀缓存命中率 | 60.8% | v0.5.19 镜像上 57 局评测期间的服务端日志统计 |

在 v0.5.19 镜像上，服务从启动到就绪（权重加载与 NPU 图捕获）约 5 分钟；第一个带图像的请求首 token 时延约 11 s，之后首 token 时延约 0.5 s。验证部署时若单路解码明显低于约 80 tok/s，请先检查模型是否按 bf16 加载。

## 环境准备

规划模型运行在 SGLang 昇腾镜像创建的容器中（默认使用上表固定的镜像），宿主机需要 docker 和昇腾驱动、固件；SAM3 运行在独立的 conda 环境中（版本见上表）。在 cann-recipes 仓库根目录执行：

```bash
./manipulation/tinyastral/src/scripts/setup.sh
```

`setup.sh` clone 并固定上游仓库，不安装 Python 包。上游仓库默认 clone 到 cann-recipes 仓库的同级目录（`workspace/{cann-recipes-embodied-ai,TinyAstral}`），已有本地 checkout 时用 `TINYASTRAL_ROOT` 指定，后续所有脚本同样接受 `TINYASTRAL_ROOT`。所有脚本都支持 `DRY_RUN=1`，只打印将要执行的命令而不实际执行。

## 权重与许可证

```bash
hf download kehong/TinyAstral-weights --include "4b/*" --local-dir <TinyAstral>/weights
```

`2b/`、`0.8b/` 同理。

- 本样例的脚本与上游 TinyAstral 代码均为 Apache-2.0 许可。
- TinyAstral 学生权重采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) 许可（仅限非商业用途，署名，相同方式共享）；本样例不分发权重，使用者从 Hugging Face 自行下载。
- SAM3 的代码与权重适用 Meta 的 [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE)。SAM3 权重是受限（gated）模型：需先在 Hugging Face 的 [facebook/sam3](https://huggingface.co/facebook/sam3) 页面申请访问并获批，再下载 `sam3.pt`。本样例不分发 SAM3 的代码或权重。
- SGLang 昇腾镜像中的 SGLang 为 Apache-2.0 许可，镜像内其他组件以各自许可为准。

上述第三方组件同时登记在仓库根目录的 `Third_Party_Open_Source_Software_Notice` 中。

## 规划模型服务

```bash
# 首次（以及节点重启后）加 CREATE_CONTAINER=1 创建容器
CREATE_CONTAINER=1 NPU_DEVICE=davinci0 ./manipulation/tinyastral/src/scripts/run_infer.sh

# 之后只需启动服务
MODEL=<TinyAstral>/weights/4b PORT=8000 ./manipulation/tinyastral/src/scripts/run_infer.sh
```

脚本在宿主机上执行，内部通过 `docker exec` 在容器中启动 SGLang。`MODEL` 默认为 `<TinyAstral>/weights/4b`，必须位于挂载进容器的目录 `TA_WORK` 之下。`TA_WORK` 默认取 cann-recipes 仓库的上级目录；当 `TINYASTRAL_ROOT` 指向该目录之外的 checkout 时，默认改取 `TINYASTRAL_ROOT` 的上级目录，也可以显式设置。上游脚本读取的其余变量：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `TA_CONTAINER` | `tinyastral` | 容器名 |
| `TA_IMAGE` | `quay.io/ascend/sglang:v0.5.19-cann9.0.0-910b@sha256:19beb175fe8b5a636a14c0f8a95aa92686a36e09b826f214be476b2ae22e7188` | SGLang 昇腾镜像（见“固定版本”） |
| `TA_WORK` | 见上文 | 以相同路径挂载进容器的目录 |
| `TA_SERVED_NAME` | `qwen` | 服务模型名，与 harness 默认的 `--model qwen` 一致 |
| `TA_LOG` | `$HOME/sglang_<PORT>.log` | 服务日志 |

停止服务用上游 `serving/npu/npu_stop_server.sh`：它只列出确切的进程号，由使用者逐个停止，不按名称匹配结束进程。

## SAM3 感知服务

先获取 SAM3 源码并固定到上表的 commit：

```bash
git clone https://github.com/facebookresearch/sam3.git <workspace>/sam3
git -C <workspace>/sam3 checkout 967fdd651f71ca14949122fed4c918a778ca9334
```

SAM3 在昇腾上运行前，需要对 `sam3/model/` 下三个文件做少量修改（设备常量、注意力后端选择、延迟导入 triton），具体内容见上游 [docs/npu.md](https://github.com/Garfield-kh/TinyAstral/blob/e2c64d95f74fe6bfebf4895a2d8d25f5396a8141/docs/npu.md) 的 “SAM3 on Ascend”。若环境中的 setuptools 已不再提供 `pkg_resources`，还需把 `sam3/model_builder.py` 中的 `pkg_resources.resource_filename("sam3", ...)` 改为 `importlib.resources.files("sam3") / ...`。修改后：

```bash
# 首次加 BUILD_ENV=1 创建 conda 环境（此步不需要 SAM3_CKPT）
BUILD_ENV=1 SAM3_SRC=<workspace>/sam3 ./manipulation/tinyastral/src/scripts/run_sam3.sh

# 启动服务
SAM3_CKPT=<sam3.pt> ASCEND_RT_VISIBLE_DEVICES=1 PORT=8134 ./manipulation/tinyastral/src/scripts/run_sam3.sh
```

`BUILD_ENV=1` 且未设置 `SAM3_CKPT` 时，脚本只创建环境后退出；同时设置两者时，创建环境后直接启动服务。

## 服务自检

```bash
./manipulation/tinyastral/src/scripts/run_check.sh
```

`run_check.sh` 等待规划模型服务的 `/health` 返回成功（权重加载与图捕获需要一段时间），再发送一次对话请求并确认返回了结果。请求使用的模型名与 `run_infer.sh` 一致，读取 `TA_SERVED_NAME`（默认 `qwen`）。可选项：

- `REQUESTS=<reqs.jsonl>`：用上游 `serving/npu/smoke_service.py` 回放录制的 harness 请求（带图像的多轮请求），报告首 token 时延与解码速率，并检查输出是可解析的工具调用；请求文件的格式见上游 `docs/npu.md`；
- `SAM3_PORT=8134`：同时检查 SAM3 服务的 `/health`，未返回成功时脚本报错退出。

服务就绪后，按上游 [docs/serving.md](https://github.com/Garfield-kh/TinyAstral/blob/e2c64d95f74fe6bfebf4895a2d8d25f5396a8141/docs/serving.md) 和 `docs/benchmarks/` 把 harness 指向这两个接口（`TINYASTRAL_URL=http://127.0.0.1:8000/v1`），即可运行各评测或真机闭环控制。

## 验证建议

1. 各脚本先用 `DRY_RUN=1` 检查路径与最终命令；
2. 执行 `setup.sh`，确认上游仓库固定在上述 commit；
3. 用 `CREATE_CONTAINER=1 run_infer.sh` 启动规划模型服务，`run_check.sh` 返回 `Chat request OK`；
4. 启动 SAM3 服务，`SAM3_PORT=8134 run_check.sh` 确认两个服务均就绪；
5. 用 `REQUESTS=<reqs.jsonl> run_check.sh` 回放带图像的请求，确认输出为可解析的工具调用，单路解码速率与“参考精度与性能”一致后再接入评测。

## 目录说明

```text
manipulation/tinyastral/
├── README.md
└── src/scripts/
    ├── setup.sh       # clone 并固定上游版本
    ├── run_infer.sh   # 规划模型服务（SGLang 昇腾后端），CREATE_CONTAINER=1 时先创建容器
    ├── run_sam3.sh    # SAM3 感知服务，BUILD_ENV=1 时先创建 conda 环境
    └── run_check.sh   # 服务健康检查、对话请求与录制请求回放
```
