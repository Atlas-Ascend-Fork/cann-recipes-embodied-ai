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
# Start the TinyAstral planner service (SGLang Ascend backend) on the host.
#
#   MODEL          student weight directory (default: <TinyAstral>/weights/4b)
#   PORT           service port (default: 8000)
#   NPU_DEVICE     NPU device node mapped into the container (default: davinci0)
#   CREATE_CONTAINER=1   create the inference container first (needed once, and
#                        again after the node reboots)
#   DRY_RUN=1      print the final commands without running them
#
# The upstream scripts also read TA_CONTAINER, TA_IMAGE, TA_WORK, TA_SERVED_NAME
# and TA_LOG; see the recipe README.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$RECIPE_REPO_ROOT/.." && pwd)"
TINYASTRAL_ROOT="${TINYASTRAL_ROOT:-$WORKSPACE_ROOT/TinyAstral}"
MODEL="${MODEL:-$TINYASTRAL_ROOT/weights/4b}"
PORT="${PORT:-8000}"
NPU_DEVICE="${NPU_DEVICE:-davinci0}"
# The container bind-mounts TA_WORK at the same path, so the checkout and the
# weights must live under it. When TINYASTRAL_ROOT points outside the default
# workspace, default TA_WORK to the parent directory of that checkout.
if [[ -z "${TA_WORK:-}" ]]; then
    case "$TINYASTRAL_ROOT/" in
        "$WORKSPACE_ROOT"/*) TA_WORK="$WORKSPACE_ROOT" ;;
        *) TA_WORK="$(dirname "$TINYASTRAL_ROOT")" ;;
    esac
fi
export TA_WORK
export TA_MODEL="$MODEL"
# SGLang Ascend image pinned to a release tag and its digest; the
# main-cann9.0.0-910b tag is rolling and changes over time.
export TA_IMAGE="${TA_IMAGE:-quay.io/ascend/sglang:v0.5.19-cann9.0.0-910b@sha256:19beb175fe8b5a636a14c0f8a95aa92686a36e09b826f214be476b2ae22e7188}"

CREATE="$TINYASTRAL_ROOT/serving/npu/npu_create_container.sh"
START="$TINYASTRAL_ROOT/serving/npu/npu_start_server.sh"

create_command=(bash "$CREATE" "/dev/$NPU_DEVICE" "$PORT")
start_command=(bash "$START" "$PORT")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[DRY_RUN] TA_WORK=$TA_WORK TA_MODEL=$TA_MODEL TA_IMAGE=$TA_IMAGE"
    if [[ "${CREATE_CONTAINER:-0}" == "1" ]]; then
        printf '[DRY_RUN]'
        printf ' %q' "${create_command[@]}"
        printf '\n'
    fi
    printf '[DRY_RUN]'
    printf ' %q' "${start_command[@]}"
    printf '\n'
    exit 0
fi

[[ -f "$START" ]] || {
    echo "[ERROR] TinyAstral serving script not found: $START" >&2
    echo "[ERROR] Run ./manipulation/tinyastral/src/scripts/setup.sh first." >&2
    exit 1
}
[[ -d "$MODEL" ]] || {
    echo "[ERROR] Model directory not found: $MODEL" >&2
    echo "[ERROR] hf download kehong/TinyAstral-weights --include \"4b/*\" --local-dir $TINYASTRAL_ROOT/weights" >&2
    exit 1
}
case "$MODEL/" in
    "$TA_WORK"/*) ;;
    *)
        echo "[ERROR] MODEL ($MODEL) must be under TA_WORK ($TA_WORK), the directory mounted into the container." >&2
        echo "[ERROR] Set TA_WORK to a directory that contains MODEL." >&2
        exit 1
        ;;
esac
command -v docker >/dev/null 2>&1 || {
    echo "[ERROR] Required command not found: docker" >&2
    exit 1
}

if [[ "${CREATE_CONTAINER:-0}" == "1" ]]; then
    "${create_command[@]}"
fi
"${start_command[@]}"
