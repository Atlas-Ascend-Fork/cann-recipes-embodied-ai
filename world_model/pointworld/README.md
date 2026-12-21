# PointWorld on Ascend

English | [简体中文](README_zh.md)

[PointWorld](https://github.com/NVlabs/PointWorld) predicts future 3D point motion
from RGB-D observations and robot actions. This recipe runs the released
Small/DROID checkpoint on Ascend. It uses DrivingSDK for sparse convolution
and scatter, and TorchNPU for attention and AdamW. See the
[optimization notes](infer_with_torch/doc/optimization.md) for the changes to
PointWorld and DINOv3.

## Install

Use Linux AArch64, an Ascend 910B3, CANN 9.1.0 with its driver and operator
package, and Python 3.10 with development headers and venv support. Building
DrivingSDK requires Git, a C++ compiler, Make and CMake 3.19 or newer. Install
the Python headers in the execution environment as well, since Triton compiles
its launcher on first use. On Ubuntu 22.04 these are in `python3.10-dev`.

Run the commands from this recipe directory. Set `CANN_HOME` to the installed
CANN 9.1.0 directory.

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

The separate `urdfpy` install follows the
[upstream runtime requirements](https://github.com/NVlabs/PointWorld/blob/3872ec6ee73146aa671192ef79b5dfbedc0246e3/environments/requirements_urdfpy_runtime.txt)
workaround for its obsolete NetworkX pin. The recipe installs its runtime
dependencies with NetworkX 3.4.2.

Build the DrivingSDK wheel from the revision in
[the source lock](common/sources.lock.json). The build patch selects the
Ascend 910B operator subset for this recipe and uses the sourced CANN toolkit.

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

## Prepare sources and data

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

Preparation uses the same pinned DrivingSDK checkout to install the Hilbert
encoder from its public PTv3 example into the PointWorld checkout. Keep the
SDK checkout available until preparation finishes.

Set `CHECKPOINT` to the absolute path to `small-droid/model-best.pt` from the
[released checkpoints](https://huggingface.co/nvidia/PointWorld_models). This
file includes the frozen DINO weights. Restore the
[DROID package](https://huggingface.co/datasets/nvidia/PointWorld-DROID/tree/dd9aaeec94bb14e27ab6b16b6e4aa0dbcf3ef56f) and convert it with the
[upstream data tools](https://github.com/NVlabs/PointWorld/tree/3872ec6ee73146aa671192ef79b5dfbedc0246e3).
Set `DROID_WDS` to the generated WebDataset root. Keep the released
normalization files in `"$POINTWORLD_SRC/stats/droid"`.

## Run

Select one available device using `ASCEND_RT_VISIBLE_DEVICES`. The runner
uses `npu:0` within the visible device set. Export a batch with the released
DROID collator, then run two forwards and a three-update training check.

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

The exporter defaults to the test split. Use `--split train` if only the train
split is available. `--profile public` provides the public NPU baseline.

See [validation](common/docs/VALIDATION.md) for the DROID evaluator, component
tests and timing results. See [training](train/README.md) for the released
trainer, checkpoint resume and configuration defaults.
[Third-party notices](common/docs/THIRD_PARTY.md) apply.
