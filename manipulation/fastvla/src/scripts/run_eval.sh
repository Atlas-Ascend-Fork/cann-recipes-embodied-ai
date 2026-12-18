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
BENCHMARK="${BENCHMARK:-libero}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
TRIALS="${TRIALS:-50}"
OUTPUT="${OUTPUT:-$FASTVLA_ROOT/results/$BENCHMARK}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

EVALUATOR="$FASTVLA_ROOT/scripts/eval_libero.py"
[[ -f "$EVALUATOR" ]] || {
    echo "[ERROR] Fast-VLA LIBERO client not found: $EVALUATOR" >&2
    echo "[ERROR] Run ./manipulation/fastvla/src/scripts/setup.sh first." >&2
    exit 1
}

# Software rendering: LIBERO renders through OSMesa when the host has no GPU
# graphics stack. Both variables must be set before robosuite is imported.
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

read -r -a suite_list <<< "$SUITES"
command=(
    python "$EVALUATOR"
    --benchmark "$BENCHMARK"
    --suites "${suite_list[@]}"
    --trials "$TRIALS"
    --host "$HOST"
    --port "$PORT"
    --out "$OUTPUT"
    "$@"
)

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
