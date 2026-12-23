# 在昇腾Atlas A2/A3环境上适配VGGT模型的推理
本样例基于[VGGT开源模型](https://github.com/facebookresearch/vggt)完成其在NPU上的推理适配，并提供其在相机位姿估计、点云重建、深度估计三个任务上的精度评测脚本 `accuracy_evaluation.sh`。详细内容可至[精度评测](#精度评测)章节查看。

此外，本样例基于VGGT模型在NPU进行了性能优化，目前VGGT模型在25张图片输入下，推理时间下降至1.12秒。详细内容可至[性能优化章节](https://gitcode.com/cann/cann-recipes-embodied-ai/blob/master/docs/3d_vision/vggt/vggt_optimization.md)查看。

本样例支持昇腾Atlas A2/A3环境的单机单卡推理与单机多卡序列并行推理。
> 使用一站式平台的用户可直接跳转 [「一站式平台的快速启动」](#一站式平台的快速启动)章节。
---
## 执行样例
### CANN环境准备
1. 本样例的执行依赖CANN开发套件包（cann-toolkit）与CANN二进制算子包（cann-kernels），目前使用CANN软件版本为`CANN.8.5.0`。
请从[CANN软件包下载地址](https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.5.0)下载`Ascend-cann-toolkit_${version}_linux-${arch}.run`与`Ascend-cann-${chip_type}-ops_linux-${arch}.run`软件包，并参考[CANN安装文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/quickstart/instg_quick.html)进行安装。

2. 本样例依赖的torch以及torch_npu版本为2.7.1。
请从[Ascend Extension for PyTorch插件](https://www.hiascend.com/document/detail/zh/Pytorch/730/configandinstg/instg/docs/zh/installation_guide/installation_via_binary_package.md)下载torch与torch_npu安装包，本样例依赖的torch与torch_npu版本分别为2.7.1和2.7.1.post2。
    ```shell
    conda create -n vggt python==3.11.13
    conda activate vggt
    pip3 install torch==2.7.1
    pip3 install torch_npu==2.7.1.post2
    ```
### 网络模型代码准备
- 本仓库依赖[VGGT](https://github.com/facebookresearch/vggt/tree/main)的开源仓库代码。
- 进入VGGT的官方仓库，下载VGGT模型网络结构代码：
  ```shell
  git clone https://github.com/facebookresearch/vggt.git
  ```
- 下载本仓库代码：
  ```shell
  git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
  ```
- 通过 HuggingFace 下载 VGGT 模型权重 `model.pt`（权重来源：[VGGT model checkpoint](https://huggingface.co/facebook/VGGT-1B)），并将权重文件放到项目 `ckpt` 目录下，按以下步骤操作：
  ```shell
  pip install -U huggingface_hub
  export HF_ENDPOINT=https://hf-mirror.com
  hf download facebook/VGGT-1B model.pt --local-dir vggt
  mkdir -p cann-recipes-embodied-ai/3d_vision/vggt/ckpt
  mv vggt/model.pt cann-recipes-embodied-ai/3d_vision/vggt/ckpt/
  ```
- 将VGGT仓库的网络模型文件以**非覆盖模式**复制到本项目目录下：
  ```shell
  cp vggt/visual_util.py cann-recipes-embodied-ai/3d_vision/vggt/
  cp -r vggt/examples cann-recipes-embodied-ai/3d_vision/vggt/
  cp -rn vggt/vggt/dependency cann-recipes-embodied-ai/3d_vision/vggt/vggt/dependency
  cp -rn vggt/vggt/heads cann-recipes-embodied-ai/3d_vision/vggt/vggt/
  cp -rn vggt/vggt/layers cann-recipes-embodied-ai/3d_vision/vggt/vggt/
  cp -rn vggt/vggt/utils cann-recipes-embodied-ai/3d_vision/vggt/vggt/ 
  ```
- 安装Python依赖：
  ```shell
  cd cann-recipes-embodied-ai/3d_vision/vggt/
  pip3 install -r requirements.txt
  ```
- 模型权重与模型结构在文件目录中罗列如下：
  ```
  VGGT
    +--- accuracy_evaluation.sh
    +--- examples
    +--- demo_infer.py
    +--- eval
    +--- ckpt
          +--- model.pt
    +--- config
    +--- quant
    +--- vggt
          +--- dependency
          +--- heads
          +--- layers
          +--- models
          +--- utils
          +--- sp
  ```

### 快速启动

本样例使用 YAML 配置文件管理参数，支持多配置场景切换，详细的参数说明和约束条件请参考 [YAML配置文件说明](config/README.md)。

执行脚本前，请参考[Ascend社区](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/quickstart/instg_quick.html)中的CANN安装软件教程，配置环境变量：

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh 
```

#### **单卡/多卡推理**

- 启动方式一：Python 直接启动（仅单卡推理）

```bash
# 默认使用 single.yaml 配置（单卡推理）
python demo_infer.py

# 指定配置文件（单卡推理）
python demo_infer.py --config config/single.yaml
```

- 启动方式二：Shell 脚本启动（支持单卡和多卡）

```bash
# 单卡推理（默认使用 single.yaml）
bash infer_test.sh

# 多卡推理（2卡并行，内部调用torchrun）
bash infer_test.sh sp2.yaml

# 多卡推理（4卡并行）
bash infer_test.sh sp4.yaml

# 多卡推理（8卡并行）
bash infer_test.sh sp8.yaml
```

#### **int8量化模型推理**

需要先生成 int8 模型（当前实现中，只将 VGGT 模型中 K=4096 的 Linear 层进行了 8bit 量化）：

**步骤1：生成 int8 量化模型**

修改build配置为true以构建量化模型：

```yaml
optimization:
  quantization:
    int8-w8a8:
      enable: false
      build: true
```

然后运行（yaml文件名需替换为实际配置文件）：

```bash
python demo_infer.py --config config/xxx.yaml
```

int8 模型会生成在当前路径（文件名：`VGGT_model_W8A8.pt`）。

**步骤2：使用 int8 量化模型推理**

使用 `config/single_w8a8.yaml` 配置文件：

```bash
python demo_infer.py --config config/single_w8a8.yaml
```

### 精度评测

由于原论文并未提供全部的精度评测脚本，本样例中的相关评测脚本基于论文介绍、其他基于VGGT的论文开源代码以及相关开发人员的理解进行实现。

精度评测流程封装在 `accuracy_evaluation.sh` 脚本中，支持相机位姿估计、点云三维重建和深度估计三个任务，执行时可在任意目录下调用该脚本，脚本会自动切换到对应的评测子目录并基于脚本所在目录解析数据集与权重路径。

#### 数据集准备

- 论文在相机位姿估计、点云三维重建和深度估计这三个任务上分别使用了Co3D数据集、ETH3D数据集和DTU数据集，按照下列数据集链接下载对应数据集：
  - Co3D 数据集下载链接：[Co3D](https://ai.meta.com/datasets/co3d-downloads/)
    - 考虑到Co3D数据集规模庞大，可按需下载。请将[SEEN_CATEGORIES](https://gitcode.com/cann/cann-recipes-embodied-ai/blob/master/3d_vision/vggt/eval/pose_evaluation/dataset_prepare/categories.py)中的类别列表调整为实际下载的类别，否则 `pose_prepare` 会尝试处理未下载类别而失败。
  - ETH3D 数据集下载链接：[ETH3D](https://www.eth3d.net/datasets)
    1. 下载High-res multi-view下Training data中的[multi_view_training_dslr_jpg](https://www.eth3d.net/data/multi_view_training_dslr_jpg.7z)。
    2. 下载High-res multi-view下Training data中**各类别**的真值深度值数据，如courtyard类别下载[courtyard_dslr_depth](https://www.eth3d.net/data/courtyard_dslr_depth.7z)。
  - DTU 数据集下载链接：[1. 原始DTU数据集](https://roboimagedata.compute.dtu.dk/?page_id=36) 、 [2. 预处理过的DTU数据](https://aistudio.baidu.com/datasetdetail/129222)、[3. Depths_raw数据](https://aistudio.baidu.com/datasetdetail/207802)
    - 从链接1中下载[Points](http://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip)和[SampleSet](http://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip)，解压SampleSet中数据，提取ObsMask。
    - 从链接2中下载`dtu_testing.zip`。
    - 从链接3中下载`Depths.zip`，解压后重命名为Depths_raw。
- 下载好的数据集分别放至VGGT目录下的`datasets`目录。
- 对于Co3D数据集，将各类别压缩包解压到`datasets/co3d/co3d_data/`，确保每个类别形成一个子目录（例如`co3d_data/apple/`）。执行`pose_prepare`后，标注文件会生成到`datasets/co3d/co3d_anno/`下。
- 完整目录结构如下：

  ```text
  VGGT
    +--- datasets
          +--- co3d
                +--- co3d_data
                |     +--- apple
                |     |     +--- frame_annotations.jgz
                |     |     +--- sequence_annotations.jgz
                |     |     +--- set_lists
                |     +--- ...
                +--- co3d_anno
                |     +--- apple_train.jgz
                |     +--- apple_test.jgz
                ...
          +--- multi_view_training_dslr_jpg
                +--- courtyard
                      +--- dslr_calibration_jpg
                      +--- images
                      +--- ground_truth_depth
                +--- delivery_area
                ...
          +--- dtu_testing
                +--- Depths_raw
                +--- Points
                +--- ObsMask
                +--- scan1
                ...
    +--- eval
    +--- accuracy_evaluation.sh
    +--- demo_gradio.py
    +--- demo_infer.py
    +--- ckpt
    +--- vggt
  ```

#### 运行评测

```bash
# 相机位姿估计：CO3D数据预处理（为各类别数据生成annotation文件）
bash accuracy_evaluation.sh pose_prepare

# 相机位姿估计评测
bash accuracy_evaluation.sh pose bf16       # bf16模型
bash accuracy_evaluation.sh pose bf16_sp    # 序列并行模型
bash accuracy_evaluation.sh pose int8       # int8量化模型

# 点云三维重建评测
bash accuracy_evaluation.sh point_map bf16
bash accuracy_evaluation.sh point_map bf16_sp
bash accuracy_evaluation.sh point_map int8

# 深度估计评测（依次完成深度图生成、深度图数值分布对齐、点云生成和精度计算）
bash accuracy_evaluation.sh depth bf16
bash accuracy_evaluation.sh depth bf16_sp
bash accuracy_evaluation.sh depth int8

# 依次执行全部评测任务（默认bf16模型）
bash accuracy_evaluation.sh all bf16
```

说明：

- 脚本可在任意目录下执行，上述示例在VGGT样例目录下调用；脚本参数依次为任务类型和模型类型，模型类型默认为`bf16`。
- `int8`模型需按[int8量化模型推理](#int8量化模型推理)章节生成`VGGT_model_W8A8.pt`；`bf16_sp`为序列并行模式，使用`torchrun`启动，暂不支持与int8组合。
- 深度估计评测默认使用全量数据集`dataset_utils/lists/test.txt`，如需使用部分数据集，可通过环境变量`VGGT_TESTLIST=dataset_utils/lists/sub_test.txt`指定。
- 评测输出默认保存在VGGT目录下的`outputs`目录中。

#### 精度测量结果

下文分别给出原始VGGT模型在GPU上和优化后的VGGT模型在NPU上的任务精度结果。

**相机位姿估计**

- 论文中采用**AUC@30**指标来衡量相机位姿的估计结果。
  - **AUC@30**是相机位姿误差 $\leq$ 30°的累积准确率，AUC@30越大，说明在0~30°误差范围内，模型正确估计相机位姿的累积准确率越高。
- 实验结果表明，VGGT模型在NPU上进行相机位姿估计的精度结果与论文结果基本一致。

  | |AUC@30|
  |:---:|:---:|
  |论文实验数据|88.2|
  |NPU运行结果|91.1|
  |GPU运行结果|90.5|
  <!-- |NPU运行结果|91.3|85.3 -->

**点云三维重建**

- 论文中采用**Accuracy (Acc)、Completeness（Comp）、Average Overall**三项指标衡量点云三维重建的精度结果。
  - **Acc**指的是预测点云中所有点到真值点云上最近邻的平均距离。
  - **Comp**指的是真值点云中所有点到预测点云上最近邻的平均距离。
  - **Overall**则是通过 (Acc+Comp)/2进行计算。
  - 这三项指标的数值越低，说明重建精度越高。
- 实验结果表明，本评测程序在GPU和NPU设备上输出的重建精度基本一致。

  | |Acc|Comp|Overall|
  |:---:|:---:|:---:|:---:|
  |论文实验数据|0.873|0.482|0.677|
  |NPU实验数据|0.491|0.422|0.456|
  |GPU实验数据|0.498|0.429|0.464|
  <!-- |NPU实验数据|0.485|0.443|0.464| -->

**深度估计**

- 论文对该任务的精度评测是将场景下多视角的深度图进行融合，得到重建点云。通过比较重建点云与真实点云之间的距离衡量深度估计的精度结果。因此这里用到的依旧是**Accuracy (Acc)、Completeness（Comp）、Average Overall**三项指标。这三项指标的数值越低，说明重建精度越高。
- 实验结果表明，本评测程序在GPU和NPU设备上输出的重建精度基本一致。

  | |Acc|Comp|Overall|
  |:---:|:---:|:---:|:---:|
  |论文实验数据|0.389|0.374|0.382|
  |NPU实验数据|1.4669|0.5475|1.0072|
  |GPU实验数据|1.4675|0.5813|1.0244|
  <!-- |NPU实验数据|1.4702|0.5823|1.0262| -->

- **已知问题**：由于论文官方仓库中未开源相关评测代码，复现过程主要参考官方仓库相关[issue](https://github.com/facebookresearch/vggt/issues/208)，目前在该任务上的精度复现结果与论文结果存在一定差异，而与官方仓库相关讨论中其他人复现的结果接近（[结果讨论1](https://github.com/facebookresearch/vggt/issues/208#issuecomment-3172136901)，[结果讨论2](https://github.com/facebookresearch/vggt/issues/208#issuecomment-3128037216)）。其原因在于复现过程和论文实验设置上存在细微区别，后续会继续根据作者公布的细节或代码进一步调整该任务的评测程序。

## 一站式平台的快速启动

本章节面向使用一站式平台的用户，平台已预置完整的 CANN 环境，按以下步骤即可在单卡上完成 VGGT 的三维重建推理。

> 使用一站式平台的用户请选择A2/A3上的python3.11相关的实例进行创建。

### 修改文件中变量

修改 infer\_platform\_env\_prepare.sh 中 WORKSPACE\_DIR 变量指代的路径，如 `cann_recipes`

### 代码与权重准备

运行下列命令，一键拉起脚本，进行代码与权重的准备：

```bash
cd cann-recipes-embodied-ai/3d_vision/vggt
bash infer_platform_env_prepare.sh
```

### 推理脚本运行

推理 bf16 模型单卡运行：

```bash
python demo_infer.py --config config/single.yaml
```

***

## Citation

```bibtex
@inproceedings{wang2025vggt,
  title={VGGT: Visual Geometry Grounded Transformer},
  author={Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```
