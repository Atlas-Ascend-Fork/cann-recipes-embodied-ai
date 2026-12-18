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
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$RECIPE_REPO_ROOT/.." && pwd)"
FASTVLA_ROOT="${FASTVLA_ROOT:-$WORKSPACE_ROOT/FastVLA}"
CKPT_ROOT="${CKPT_ROOT:-$FASTVLA_ROOT/checkpoints}"
MODEL="${MODEL:-$CKPT_ROOT/fastvla-libero}"
LIBERO_CKPT="${LIBERO_CKPT:-$CKPT_ROOT/fastvla-libero}"
ROBOTWIN_CKPT="${ROBOTWIN_CKPT:-$CKPT_ROOT/fastvla-robotwin}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
DEVICE="${DEVICE:-npu:0}"

if [[ "${CHECK:-0}" == "1" ]]; then
    # Installation self-check: run the full policy on Ascend and compare with
    # the reference actions recorded upstream for the released checkpoints.
    TEST="$FASTVLA_ROOT/tests/test_reference.py"
    [[ -f "$TEST" ]] || {
        echo "[ERROR] Fast-VLA reference test not found: $TEST" >&2
        echo "[ERROR] Run ./manipulation/fastvla/src/scripts/setup.sh first." >&2
        exit 1
    }
    command=(python "$TEST" --device "$DEVICE")
    found_ckpt=false
    if [[ -d "$LIBERO_CKPT" ]]; then
        command+=(--libero "$LIBERO_CKPT")
        found_ckpt=true
    fi
    if [[ -d "$ROBOTWIN_CKPT" ]]; then
        command+=(--robotwin "$ROBOTWIN_CKPT")
        found_ckpt=true
    fi
    if [[ "$found_ckpt" == false ]]; then
        echo "[ERROR] No checkpoint found under $CKPT_ROOT" >&2
        echo "[ERROR] hf download kehong/FastVLA-weights --local-dir $CKPT_ROOT" >&2
        exit 1
    fi
else
    SERVER="$FASTVLA_ROOT/scripts/serve.py"
    [[ -f "$SERVER" ]] || {
        echo "[ERROR] Fast-VLA policy server not found: $SERVER" >&2
        echo "[ERROR] Run ./manipulation/fastvla/src/scripts/setup.sh first." >&2
        exit 1
    }
    [[ -d "$MODEL" ]] || {
        echo "[ERROR] Checkpoint directory not found: $MODEL" >&2
        echo "[ERROR] hf download kehong/FastVLA-weights --local-dir $CKPT_ROOT" >&2
        exit 1
    }
    command=(
        python "$SERVER"
        --model "$MODEL"
        --host "$HOST"
        --port "$PORT"
        --device "$DEVICE"
    )
fi
command+=("$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '[DRY_RUN]'
    printf ' %q' "${command[@]}"
    printf '\n'
    exit 0
fi

command -v "${command[0]}" >/dev/null 2>&1 || {
    echo "[ERROR] Required command not found: ${command[0]}" >&2
    exit 1
}

cd "$FASTVLA_ROOT"
exec "${command[@]}"
