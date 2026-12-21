# 昇腾 PointWorld

[English](README.md) | 简体中文

[PointWorld](https://github.com/NVlabs/PointWorld) 根据 RGB-D 观测和机器人动作预测未来的
三维点运动。本用例在昇腾上运行官方 Small/DROID 检查点，使用 DrivingSDK 的稀疏卷积与
scatter 算子，以及 TorchNPU 的注意力与 AdamW。对 PointWorld 和 DINOv3 的修改见
[优化说明](infer_with_torch/doc/optimization_zh.md)。

## 安装

使用 Linux AArch64、Ascend 910B3、配套驱动和算子包的 CANN 9.1.0，以及具备开发头文件和
venv 支持的 Python 3.10。编译 DrivingSDK 需要 Git、C++ 编译器、Make 和 CMake 3.19 或更新版本。
Triton 首次运行时会编译启动模块，因此运行环境也需要 Python 头文件。Ubuntu 22.04
对应的软件包为 `python3.10-dev`。

在本用例目录执行以下命令。将 `CANN_HOME` 设为 CANN 9.1.0 的安装目录。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
source "$CANN_HOME/set_env.sh"

python -m pip install setuptools==76.0.0 wheel packaging
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1+cpu torchvision==0.22.1
python -m pip install torch-npu==2.7.1.post8 -r common/requirements.txt
python -m pip install --no-deps urdfpy==0.0.22
python -m pip install --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
  triton-ascend==3.2.1
```

`urdfpy` 的旧依赖限定了 NetworkX 版本。这里沿用
[上游运行依赖的安装方式](https://github.com/NVlabs/PointWorld/blob/3872ec6ee73146aa671192ef79b5dfbedc0246e3/environments/requirements_urdfpy_runtime.txt)，
由本用例安装其运行依赖及 NetworkX 3.4.2。

按[源码版本锁定文件](common/sources.lock.json)编译 DrivingSDK。构建补丁选取本用例在
Ascend 910B 上使用的算子，并从当前环境读取 CANN 路径。

```bash
git clone https://gitcode.com/Ascend/DrivingSDK.git sources/DrivingSDK
git -C sources/DrivingSDK checkout --detach bf81d6e9a41ff7be701be3475d4360e12f3bf4d7
git -C sources/DrivingSDK apply "$PWD/common/patches/drivingsdk-ascend910b.patch"
(
  cd sources/DrivingSDK
  MAX_JOBS=4 python setup.py bdist_wheel
)
python -m pip install --no-deps sources/DrivingSDK/dist/mx_driving-*.whl
```

## 准备源码和数据

```bash
export POINTWORLD_SRC="$PWD/sources/PointWorld"
export DINOV3_SRC="$PWD/sources/dinov3"

git clone https://github.com/NVlabs/PointWorld.git "$POINTWORLD_SRC"
git -C "$POINTWORLD_SRC" checkout --detach 05484826dfef74cbe278a3974179a5a16705d35d
git clone https://github.com/facebookresearch/dinov3.git "$DINOV3_SRC"
git -C "$DINOV3_SRC" checkout --detach cb054165e9ec6bd86dbae674416eb36c8349adcb
python common/prepare.py --pointworld "$POINTWORLD_SRC" --dinov3 "$DINOV3_SRC" \
  --drivingsdk sources/DrivingSDK
```

准备脚本从同一锁定版本的 DrivingSDK 检出目录提取公开 PTv3 示例中的 Hilbert 编码器，
并安装到 PointWorld 检出目录。请保留 DrivingSDK 检出目录直到准备完成。

从[官方检查点](https://huggingface.co/nvidia/PointWorld_models)下载
`small-droid/model-best.pt`，将 `CHECKPOINT` 设为文件的绝对路径。此文件已包含冻结的
DINO 权重。恢复 [DROID 数据包](https://huggingface.co/datasets/nvidia/PointWorld-DROID/tree/dd9aaeec94bb14e27ab6b16b6e4aa0dbcf3ef56f)，
使用[上游数据工具](https://github.com/NVlabs/PointWorld/tree/3872ec6ee73146aa671192ef79b5dfbedc0246e3)转换为 WebDataset。
将 `DROID_WDS` 设为生成的 WebDataset 根目录。
使用 `"$POINTWORLD_SRC/stats/droid"` 下的官方归一化文件。

## 运行

通过 `ASCEND_RT_VISIBLE_DEVICES` 选择一张可用设备。脚本使用可见设备中的 `npu:0`。
使用官方 DROID collator 导出一个批次，执行两次前向和三次训练更新。

```bash
BATCH="$PWD/droid-batch.pt"
python common/export_batch.py --pointworld "$POINTWORLD_SRC" \
  --checkpoint "$CHECKPOINT" --data-dir "$DROID_WDS" --output "$BATCH"

python infer_with_torch/run.py --pointworld "$POINTWORLD_SRC" --dinov3 "$DINOV3_SRC" \
  --checkpoint "$CHECKPOINT" --batch "$BATCH" --profile optimized \
  --warmup 0 --iterations 2 --output inference.json

python common/run.py --pointworld "$POINTWORLD_SRC" --dinov3 "$DINOV3_SRC" \
  --checkpoint "$CHECKPOINT" --batch "$BATCH" --profile optimized --mode train \
  --warmup 0 --iterations 3 --require-optimizer-fastpaths --output training.json
```

默认从测试集导出批次。只有训练集时可指定 `--split train`。
使用 `--profile public` 可运行公开 NPU 基线。

DROID 评估、组件测试和时延结果见[验证说明](common/docs/VALIDATION_zh.md)。
官方训练器、断点恢复及配置默认值见[训练说明](train/README_zh.md)。
参见[第三方声明](common/docs/THIRD_PARTY.md)。
