#!/usr/bin/env bash
# coding=utf-8
# Copyright (c) 2026, HUAWEI CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ============================================================
# VGGT Accuracy Evaluation Script
#
# Usage:
#   bash accuracy_evaluation.sh <task> [model]
#
#   task:  pose_prepare | pose | point_map | depth | all
#   model: bf16 | bf16_sp | int8  (default: bf16)
#
# Examples:
#   bash accuracy_evaluation.sh pose_prepare
#   bash accuracy_evaluation.sh pose bf16_sp
#   bash accuracy_evaluation.sh point_map int8
#   bash accuracy_evaluation.sh depth bf16
#   bash accuracy_evaluation.sh all bf16
# ============================================================

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VGGT_DIR="${SCRIPT_DIR}"
DATASET_DIR="${VGGT_DIR}/datasets"
OUTPUT_DIR="${VGGT_DIR}/outputs"
CKPT_BF16="${VGGT_DIR}/ckpt/model.pt"
CKPT_W8A8="${VGGT_DIR}/VGGT_model_W8A8.pt"
TESTLIST="${VGGT_TESTLIST:-dataset_utils/lists/test.txt}"

TASK="${1:-all}"
MODEL="${2:-bf16}"

usage() {
    echo "Usage: bash accuracy_evaluation.sh <task> [model]"
    echo "  task:  pose_prepare | pose | point_map | depth | all  (default: all)"
    echo "  model: bf16 | bf16_sp | int8                          (default: bf16)"
}

if [[ "${TASK}" == "-h" || "${TASK}" == "--help" ]]; then
    usage
    exit 0
fi

case "${TASK}" in
    pose_prepare|pose|point_map|depth|all) ;;
    *)
        echo "[ERROR] Unknown task: ${TASK}"
        usage
        exit 1
        ;;
esac

case "${MODEL}" in
    bf16|bf16_sp|int8) ;;
    *)
        echo "[ERROR] Unknown model: ${MODEL}"
        usage
        exit 1
        ;;
esac

require_dir() {
    if [ ! -d "$1" ]; then
        echo "[ERROR] Directory not found: $1"
        exit 1
    fi
}

select_ckpt() {
    if [ "${MODEL}" == "int8" ]; then
        CKPT="${CKPT_W8A8}"
    else
        CKPT="${CKPT_BF16}"
    fi
    if [ ! -f "${CKPT}" ]; then
        echo "[ERROR] Checkpoint not found: ${CKPT}"
        exit 1
    fi
}

run_pose_prepare() {
    local co3d_data_dir="${DATASET_DIR}/co3d/co3d_data"
    local co3d_anno_dir="${DATASET_DIR}/co3d/co3d_anno"
    local prepare_dir="${VGGT_DIR}/eval/pose_evaluation/dataset_prepare"

    require_dir "${co3d_data_dir}"
    echo "[INFO] Preprocessing CO3D annotations..."
    (
        cd "${prepare_dir}"
        python preprocess_co3d.py \
            --category all \
            --co3d_v2_dir "${co3d_data_dir}/" \
            --output_dir "${co3d_anno_dir}/"
    )
}

run_pose() {
    select_ckpt
    local co3d_data_dir="${DATASET_DIR}/co3d/co3d_data"
    local co3d_anno_dir="${DATASET_DIR}/co3d/co3d_anno"
    local eval_dir="${VGGT_DIR}/eval/pose_evaluation"

    require_dir "${co3d_data_dir}"
    require_dir "${co3d_anno_dir}"
    echo "[INFO] Running camera pose evaluation on CO3D (model: ${MODEL})..."
    (
        cd "${eval_dir}"
        if [ "${MODEL}" == "bf16_sp" ]; then
            torchrun --nproc_per_node=1 eval_co3d.py \
                --ckpt "${CKPT}" \
                --co3d_dir "${co3d_data_dir}/" \
                --co3d_anno_dir "${co3d_anno_dir}/" \
                --use_sp \
                --ulysses_degree 1 \
                --ring_degree 1
        elif [ "${MODEL}" == "int8" ]; then
            python eval_co3d.py \
                --co3d_dir "${co3d_data_dir}/" \
                --co3d_anno_dir "${co3d_anno_dir}/" \
                --ckpt "${CKPT}" \
                --enableW8A8
        else
            python eval_co3d.py \
                --co3d_dir "${co3d_data_dir}/" \
                --co3d_anno_dir "${co3d_anno_dir}/" \
                --ckpt "${CKPT}"
        fi
    )
}

run_point_map() {
    select_ckpt
    local dataset_dir="${DATASET_DIR}/multi_view_training_dslr_jpg"
    local eval_dir="${VGGT_DIR}/eval/point_map_estimation"

    require_dir "${dataset_dir}"
    mkdir -p "${OUTPUT_DIR}"
    echo "[INFO] Running point map reconstruction evaluation on ETH3D (model: ${MODEL})..."
    (
        cd "${eval_dir}"
        if [ "${MODEL}" == "bf16_sp" ]; then
            torchrun --nproc_per_node=1 eval_eth3d.py \
                --ckpt "${CKPT}" \
                --dataset_dir "${dataset_dir}" \
                --output_dir "${OUTPUT_DIR}" \
                --use_sp \
                --ulysses_degree 1 \
                --ring_degree 1
        elif [ "${MODEL}" == "int8" ]; then
            python eval_eth3d.py \
                --ckpt "${CKPT}" \
                --dataset_dir "${dataset_dir}" \
                --output_dir "${OUTPUT_DIR}" \
                --enableW8A8
        else
            python eval_eth3d.py \
                --ckpt "${CKPT}" \
                --dataset_dir "${dataset_dir}" \
                --output_dir "${OUTPUT_DIR}"
        fi
    )
}

run_depth() {
    select_ckpt
    local dataset_dir="${DATASET_DIR}/dtu_testing"
    local eval_dir="${VGGT_DIR}/eval/depth_estimation"
    local ply_dir="${OUTPUT_DIR}/dtu/open3d_fusion_plys"

    require_dir "${dataset_dir}"
    mkdir -p "${OUTPUT_DIR}"
    echo "[INFO] Running depth estimation evaluation on DTU (model: ${MODEL})..."
    (
        cd "${eval_dir}"
        if [ "${MODEL}" == "bf16_sp" ]; then
            torchrun --nproc_per_node=1 eval_dtu.py \
                --testlist "${TESTLIST}" \
                --testpath "${dataset_dir}" \
                --ckpt "${CKPT}" \
                --outdir "${OUTPUT_DIR}" \
                --use_sp \
                --ulysses_degree 1 \
                --ring_degree 1
        elif [ "${MODEL}" == "int8" ]; then
            python eval_dtu.py \
                --testlist "${TESTLIST}" \
                --testpath "${dataset_dir}" \
                --ckpt "${CKPT}" \
                --outdir "${OUTPUT_DIR}" \
                --enableW8A8
        else
            python eval_dtu.py \
                --testlist "${TESTLIST}" \
                --testpath "${dataset_dir}" \
                --ckpt "${CKPT}" \
                --outdir "${OUTPUT_DIR}"
        fi

        python align_depth.py \
            --testlist "${TESTLIST}" \
            --output_path "${OUTPUT_DIR}" \
            --depth_conf_thres 3

        python _open3d_fusion.py \
            --data_list "${TESTLIST}" \
            --depth_path "${OUTPUT_DIR}" \
            --ply_path "${ply_dir}"

        python measure.py \
            --gt_dir "${dataset_dir}" \
            --pred_dir "${ply_dir}" \
            --data_list "${TESTLIST}"
    )
}

case "${TASK}" in
    pose_prepare)
        run_pose_prepare
        ;;
    pose)
        run_pose
        ;;
    point_map)
        run_point_map
        ;;
    depth)
        run_depth
        ;;
    all)
        run_pose_prepare
        run_pose
        run_point_map
        run_depth
        ;;
esac
