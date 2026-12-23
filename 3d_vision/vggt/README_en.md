# VGGT Model Inference Adaptation on Ascend Atlas A2/A3

This sample completes the inference adaptation of the VGGT model on NPU based on the [VGGT open-source model](https://github.com/facebookresearch/vggt), and provides an accuracy evaluation script `accuracy_evaluation.sh` for three tasks: camera pose estimation, point cloud reconstruction, and depth estimation. For detailed information, please refer to the [Accuracy Evaluation](#accuracy-evaluation) chapter.

Additionally, this sample has optimized the VGGT model performance on NPU. Currently, with 25 images as input, the inference time has been reduced to 1.12 seconds. For detailed information, please refer to the [Performance Optimization Chapter](https://gitcode.com/cann/cann-recipes-embodied-ai/blob/master/docs/3d_vision/vggt/vggt_optimization.md).

This sample supports single-card inference and multi-card sequence parallel inference on Ascend Atlas A2/A3 environment.

> Users using the one-stop platform can directly jump to the [「One-stop Platform Quick Start」](#one-stop-platform-quick-start) chapter.

***

## Running the Sample

### CANN Environment Preparation

1. This sample depends on the CANN development toolkit package (cann-toolkit) and CANN binary operator package (cann-kernels). Currently, the CANN software version used is `CANN.8.5.0`.
   Please download `Ascend-cann-toolkit_${version}_linux-${arch}.run` and `Ascend-cann-${chip_type}-ops_linux-${arch}.run` packages from [CANN Software Download](https://www.hiascend.com/developer/download/community/result?module=cann\&cann=8.5.0), and refer to [CANN Installation Documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/quickstart/instg_quick.html) for installation.

2. The torch and torch_npu versions required by this sample are 2.7.1.
   Please download torch and torch_npu installation packages from [Ascend Extension for PyTorch Plugin](https://www.hiascend.com/document/detail/zh/Pytorch/730/configandinstg/instg/docs/zh/installation_guide/installation_via_binary_package.md). The torch and torch_npu versions required are 2.7.1 and 2.7.1.post2 respectively.
   ```shell
   conda create -n vggt python==3.11.13
   conda activate vggt
   pip3 install torch==2.7.1
   pip3 install torch_npu==2.7.1.post2
   ```

### Network Model Code Preparation

- This repository depends on the open-source repository code from [VGGT](https://github.com/facebookresearch/vggt/tree/main).
- Navigate to the official VGGT repository and download the VGGT model network code:
  ```shell
  git clone https://github.com/facebookresearch/vggt.git
  ```
- Download this repository code:
  ```shell
  git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
  ```
- Download the VGGT model weights `model.pt` via HuggingFace (weights source: [VGGT model checkpoint](https://huggingface.co/facebook/VGGT-1B)), and place the weights file into the project `ckpt` directory. Follow these steps:
  ```shell
  pip install -U huggingface_hub
  export HF_ENDPOINT=https://hf-mirror.com
  hf download facebook/VGGT-1B model.pt --local-dir vggt
  mkdir -p cann-recipes-embodied-ai/3d_vision/vggt/ckpt
  mv vggt/model.pt cann-recipes-embodied-ai/3d_vision/vggt/ckpt/
  ```
- Copy the VGGT repository network model files to this project directory in **non-overwrite mode**:
  ```shell
  cp vggt/visual_util.py cann-recipes-embodied-ai/3d_vision/vggt/
  cp -r vggt/examples cann-recipes-embodied-ai/3d_vision/vggt/
  cp -rn vggt/vggt/dependency cann-recipes-embodied-ai/3d_vision/vggt/vggt/dependency
  cp -rn vggt/vggt/heads cann-recipes-embodied-ai/3d_vision/vggt/vggt/
  cp -rn vggt/vggt/layers cann-recipes-embodied-ai/3d_vision/vggt/vggt/
  cp -rn vggt/vggt/utils cann-recipes-embodied-ai/3d_vision/vggt/vggt/
  ```
- Install Python dependencies:
  ```shell
  cd cann-recipes-embodied-ai/3d_vision/vggt/
  pip3 install -r requirements.txt
  ```
- The model weights and model structure are listed in the file directory as follows:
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

### Quick Start

This sample uses YAML configuration files to manage parameters, supporting multi-configuration scenario switching. For detailed parameter descriptions and constraint conditions, please refer to [YAML Configuration File Description](config/README.md).

Before executing the script, please refer to the CANN installation tutorial in [Ascend Community](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/quickstart/instg_quick.html) to configure environment variables:

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

#### **Single-card/Multi-card Inference**

- Method 1: Python direct execution (single-card inference only)

```bash
# Use single.yaml configuration by default (single-card inference)
python demo_infer.py

# Specify configuration file (single-card inference)
python demo_infer.py --config config/single.yaml
```

- Method 2: Shell script execution (supports single-card and multi-card)

```bash
# Single-card inference (uses single.yaml by default)
bash infer_test.sh

# Multi-card inference (2-card parallel, internally calls torchrun)
bash infer_test.sh sp2.yaml

# Multi-card inference (4-card parallel)
bash infer_test.sh sp4.yaml

# Multi-card inference (8-card parallel)
bash infer_test.sh sp8.yaml
```

#### **int8 Quantized Model Inference**

You need to generate the int8 model first (in the current implementation, only the Linear layers with K=4096 in the VGGT model are quantized to 8bit).

**Step 1: Generate int8 Quantized Model**

Modify the `build` parameter in the YAML configuration file to true to build the quantized model:

```yaml
optimization:
  quantization:
    int8-w8a8:
      enable: false
      build: true
```

Then run (replace the yaml filename with actual configuration file):

```bash
python demo_infer.py --config config/xxx.yaml
```

The int8 model will be generated in the current path (filename: `VGGT_model_W8A8.pt`).

**Step 2: Use int8 Quantized Model for Inference**

Use the `config/single_w8a8.yaml` configuration file:

```bash
python demo_infer.py --config config/single_w8a8.yaml
```

### Accuracy Evaluation

Since the original paper does not provide all accuracy evaluation scripts, the evaluation scripts in this sample are implemented based on the paper's description, other open-source VGGT-based papers, and the understanding of the developers.

The accuracy evaluation workflow is encapsulated in `accuracy_evaluation.sh`, supporting camera pose estimation, point cloud reconstruction, and depth estimation. The script can be invoked from any directory; it automatically switches to the corresponding evaluation subdirectory and resolves dataset and checkpoint paths based on the script's location.

#### Dataset Preparation

- The paper uses the Co3D, ETH3D, and DTU datasets for camera pose estimation, point cloud reconstruction, and depth estimation, respectively. Download the corresponding datasets from the following links:
  - Co3D dataset download link: [Co3D](https://ai.meta.com/datasets/co3d-downloads/)
    - Considering the large scale of the Co3D dataset, you can download as needed. Update [SEEN_CATEGORIES](https://gitcode.com/cann/cann-recipes-embodied-ai/blob/master/3d_vision/vggt/eval/pose_evaluation/dataset_prepare/categories.py) to match the categories you downloaded; otherwise `pose_prepare` will try to process missing categories and fail.
  - ETH3D dataset download link: [ETH3D](https://www.eth3d.net/datasets)
    1. Download [multi_view_training_dslr_jpg](https://www.eth3d.net/data/multi_view_training_dslr_jpg.7z) from the Training data under High-res multi-view.
    2. Download the ground-truth depth data for **each category** in the Training data under High-res multi-view, e.g., [courtyard_dslr_depth](https://www.eth3d.net/data/courtyard_dslr_depth.7z) for the courtyard category.
  - DTU dataset download links: [1. Original DTU dataset](https://roboimagedata.compute.dtu.dk/?page_id=36), [2. Preprocessed DTU data](https://aistudio.baidu.com/datasetdetail/129222), [3. Depths_raw data](https://aistudio.baidu.com/datasetdetail/207802)
    - Download [Points](http://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip) and [SampleSet](http://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip) from link 1, extract the SampleSet data, and obtain ObsMask.
    - Download `dtu_testing.zip` from link 2.
    - Download `Depths.zip` from link 3, extract it, and rename it to Depths_raw.
- Place the downloaded datasets under the `datasets` directory in the VGGT directory.
- For the Co3D dataset, extract each category archive to `datasets/co3d/co3d_data/` so that each category is a subdirectory (for example, `co3d_data/apple/`). Running `pose_prepare` generates annotation files under `datasets/co3d/co3d_anno/`.
- The complete directory structure is as follows:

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

#### Running Evaluation

```bash
# Camera pose estimation: CO3D data preprocessing (generate annotation files for each category)
bash accuracy_evaluation.sh pose_prepare

# Camera pose estimation evaluation
bash accuracy_evaluation.sh pose bf16       # bf16 model
bash accuracy_evaluation.sh pose bf16_sp    # sequence parallel model
bash accuracy_evaluation.sh pose int8       # int8 quantized model

# Point cloud reconstruction evaluation
bash accuracy_evaluation.sh point_map bf16
bash accuracy_evaluation.sh point_map bf16_sp
bash accuracy_evaluation.sh point_map int8

# Depth estimation evaluation (depth map generation, depth distribution alignment, point cloud fusion, and accuracy computation)
bash accuracy_evaluation.sh depth bf16
bash accuracy_evaluation.sh depth bf16_sp
bash accuracy_evaluation.sh depth int8

# Run all evaluation tasks sequentially (bf16 model by default)
bash accuracy_evaluation.sh all bf16
```

Notes:

- The script can be invoked from any directory; the examples above call it from the VGGT sample directory. The script arguments are the task type and the model type, with the model type defaulting to `bf16`.
- The `int8` model must be generated as `VGGT_model_W8A8.pt` according to the [int8 Quantized Model Inference](#int8-quantized-model-inference) chapter. `bf16_sp` uses sequence parallel mode launched via `torchrun` and does not support being combined with int8 for now.
- Depth estimation evaluation uses the full dataset `dataset_utils/lists/test.txt` by default. To use a subset, specify it via the environment variable `VGGT_TESTLIST=dataset_utils/lists/sub_test.txt`.
- Evaluation outputs are saved in the `outputs` directory under the VGGT directory by default.

#### Accuracy Measurement Results

The following lists the accuracy results of the original VGGT model on GPU and the optimized VGGT model on NPU.

**Camera Pose Estimation**

- The paper uses **AUC@30** to measure camera pose estimation results.
  - **AUC@30** is the cumulative accuracy of camera pose errors $\leq$ 30°. A larger AUC@30 indicates a higher cumulative accuracy of correctly estimated camera poses within the 0~30° error range.
- Experimental results show that the camera pose estimation accuracy of VGGT on NPU is basically consistent with the paper's results.

  | |AUC@30|
  |:---:|:---:|
  |Paper results|88.2|
  |NPU results|91.1|
  |GPU results|90.5|
  <!-- |NPU results|91.3|85.3 -->

**Point Cloud Reconstruction**

- The paper uses **Accuracy (Acc)**, **Completeness (Comp)**, and **Average Overall** to measure point cloud reconstruction accuracy.
  - **Acc** is the mean distance from all points in the predicted point cloud to their nearest neighbors in the ground-truth point cloud.
  - **Comp** is the mean distance from all points in the ground-truth point cloud to their nearest neighbors in the predicted point cloud.
  - **Overall** is calculated as (Acc+Comp)/2.
  - Lower values of these three metrics indicate higher reconstruction accuracy.
- Experimental results show that the reconstruction accuracy produced by this evaluation program on GPU and NPU devices is basically consistent.

  | |Acc|Comp|Overall|
  |:---:|:---:|:---:|:---:|
  |Paper results|0.873|0.482|0.677|
  |NPU results|0.491|0.422|0.456|
  |GPU results|0.498|0.429|0.464|
  <!-- |NPU results|0.485|0.443|0.464| -->

**Depth Estimation**

- The paper evaluates this task by fusing multi-view depth maps of a scene to obtain a reconstructed point cloud, and measuring the distance between the reconstructed point cloud and the ground-truth point cloud. Therefore, the same three metrics **Accuracy (Acc)**, **Completeness (Comp)**, and **Average Overall** are used here. Lower values of these three metrics indicate higher reconstruction accuracy.
- Experimental results show that the reconstruction accuracy produced by this evaluation program on GPU and NPU devices is basically consistent.

  | |Acc|Comp|Overall|
  |:---:|:---:|:---:|:---:|
  |Paper results|0.389|0.374|0.382|
  |NPU results|1.4669|0.5475|1.0072|
  |GPU results|1.4675|0.5813|1.0244|
  <!-- |NPU results|1.4702|0.5823|1.0262| -->

- **Known issue**: Because the paper's official repository did not open-source the relevant evaluation code, the reproduction mainly refers to the related [issue](https://github.com/facebookresearch/vggt/issues/208) in the official repository. Currently, the accuracy reproduction results for this task differ somewhat from the paper's results, but are close to the results reproduced by others in the official repository discussion ([result discussion 1](https://github.com/facebookresearch/vggt/issues/208#issuecomment-3172136901), [result discussion 2](https://github.com/facebookresearch/vggt/issues/208#issuecomment-3128037216)). The reason is that there are subtle differences between the reproduction process and the paper's experimental setup; the evaluation program for this task will be further adjusted according to details or code released by the authors.

## One-stop Platform Quick Start

This chapter is for users using the one-stop platform. The platform has pre-configured the complete CANN environment. Follow the steps below to complete VGGT 3D reconstruction inference on a single card.

> Users using the one-stop platform should select instances related to python3.11 on A2/A3 for creation.

### Modify Variables in File

Modify the `WORKSPACE_DIR` variable in `infer_platform_env_prepare.sh` to point to the path, such as `cann_recipes`

### Code and Weights Preparation

Run the following command to execute the script for code and weights preparation:

```bash
cd cann-recipes-embodied-ai/3d_vision/vggt
bash infer_platform_env_prepare.sh
```

### Run Inference Script

Run bf16 model single-card inference:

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
