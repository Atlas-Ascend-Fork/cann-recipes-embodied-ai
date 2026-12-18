#!/bin/bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Start the SAM3 perception service (torch_npu) used by the TinyAstral harness.
#
#   SAM3_CKPT      path to sam3.pt (required to start the service)
#   PORT           service port (default: 8134)
#   BUILD_ENV=1    build the SAM3 conda environment first; SAM3_SRC must point
#                  at a SAM3 checkout with the changes listed in the README.
#                  Without SAM3_CKPT the script exits after building the env.
#   DRY_RUN=1      print the final commands without running them
#
# Select the card with ASCEND_RT_VISIBLE_DEVICES. The upstream scripts also read
# TA_CONDA and TA_SAM3_ENV.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$RECIPE_REPO_ROOT/.." && pwd)"
TINYASTRAL_ROOT="${TINYASTRAL_ROOT:-$WORKSPACE_ROOT/TinyAstral}"
PORT="${PORT:-8134}"
export SAM3_SRC="${SAM3_SRC:-$WORKSPACE_ROOT/sam3}"

MKENV="$TINYASTRAL_ROOT/serving/npu/mkenv_sam3.sh"
SERVE="$TINYASTRAL_ROOT/serving/sam3/sam3_npu.sh"

mkenv_command=(bash "$MKENV")
serve_command=(bash "$SERVE" "$PORT")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[DRY_RUN] SAM3_SRC=$SAM3_SRC SAM3_CKPT=${SAM3_CKPT:-<unset>}"
    if [[ "${BUILD_ENV:-0}" == "1" ]]; then
        printf '[DRY_RUN]'
        printf ' %q' "${mkenv_command[@]}"
        printf '\n'
    fi
    if [[ "${BUILD_ENV:-0}" == "1" && -z "${SAM3_CKPT:-}" ]]; then
        echo "[DRY_RUN] SAM3_CKPT is unset: exit after building the environment"
        exit 0
    fi
    printf '[DRY_RUN]'
    printf ' %q' "${serve_command[@]}"
    printf '\n'
    exit 0
fi

if [[ "${BUILD_ENV:-0}" == "1" ]]; then
    [[ -f "$MKENV" ]] || {
        echo "[ERROR] TinyAstral SAM3 env script not found: $MKENV" >&2
        echo "[ERROR] Run ./manipulation/tinyastral/src/scripts/setup.sh first." >&2
        exit 1
    }
    [[ -d "$SAM3_SRC" ]] || {
        echo "[ERROR] SAM3 checkout not found: $SAM3_SRC (set SAM3_SRC)." >&2
        exit 1
    }
    "${mkenv_command[@]}"
    if [[ -z "${SAM3_CKPT:-}" ]]; then
        echo "[INFO] SAM3 environment is ready; set SAM3_CKPT to start the service."
        exit 0
    fi
fi

[[ -f "$SERVE" ]] || {
    echo "[ERROR] TinyAstral SAM3 launcher not found: $SERVE" >&2
    echo "[ERROR] Run ./manipulation/tinyastral/src/scripts/setup.sh first." >&2
    exit 1
}
[[ -n "${SAM3_CKPT:-}" && -f "$SAM3_CKPT" ]] || {
    echo "[ERROR] Set SAM3_CKPT to the downloaded sam3.pt." >&2
    exit 1
}
export SAM3_CKPT
exec "${serve_command[@]}"
