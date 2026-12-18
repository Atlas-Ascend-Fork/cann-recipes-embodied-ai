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
TINYASTRAL_ROOT="${TINYASTRAL_ROOT:-$WORKSPACE_ROOT/TinyAstral}"
TINYASTRAL_REPO_URL="${TINYASTRAL_REPO_URL:-https://github.com/Garfield-kh/TinyAstral.git}"
TINYASTRAL_COMMIT="e2c64d95f74fe6bfebf4895a2d8d25f5396a8141"

usage() {
    cat <<USAGE
Usage: $0 [-h|--help]

Clone TinyAstral and pin it to the recipe revision. The planner model runs in
the SGLang Ascend container and SAM3 in its own conda environment, so this
script installs no Python package.

Environment variables:
  TINYASTRAL_ROOT       TinyAstral checkout path (default: $WORKSPACE_ROOT/TinyAstral).
  TINYASTRAL_REPO_URL   TinyAstral upstream Git URL.
  DRY_RUN               Set to 1 to print the planned commands without cloning
                        or switching revisions.
USAGE
}

info() {
    echo "[INFO] $*"
}

error() {
    echo "[ERROR] $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        *)
            error "Unknown argument: $1"
            ;;
    esac
done

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    if [[ ! -d "$TINYASTRAL_ROOT/.git" ]]; then
        echo "[DRY_RUN] git clone $TINYASTRAL_REPO_URL $TINYASTRAL_ROOT"
    fi
    echo "[DRY_RUN] git -C $TINYASTRAL_ROOT fetch origin $TINYASTRAL_COMMIT --depth=1"
    echo "[DRY_RUN] git -C $TINYASTRAL_ROOT checkout --detach $TINYASTRAL_COMMIT"
    exit 0
fi

command -v git >/dev/null 2>&1 || error "Required command not found: git"

if [[ ! -d "$TINYASTRAL_ROOT/.git" ]]; then
    info "Cloning TinyAstral into $TINYASTRAL_ROOT"
    git clone "$TINYASTRAL_REPO_URL" "$TINYASTRAL_ROOT"
fi
cd "$TINYASTRAL_ROOT"
# Only tracked changes block the switch: downloaded weights and other untracked
# files under the checkout (e.g. weights/) are kept as they are.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    error "TinyAstral checkout has uncommitted changes to tracked files; refusing to switch revisions."
fi
git fetch origin "$TINYASTRAL_COMMIT" --depth=1 2>/dev/null || git fetch origin
git checkout --detach "$TINYASTRAL_COMMIT"
info "TinyAstral pinned to $(git rev-parse HEAD)"

command -v docker >/dev/null 2>&1 || \
    echo "[WARN] docker not found; the planner service runs in the SGLang Ascend container." >&2

cat <<MSG

TinyAstral workspace is ready.
TinyAstral: $TINYASTRAL_ROOT ($TINYASTRAL_COMMIT)

Next steps:
  1. Download the released student weights:
       hf download kehong/TinyAstral-weights --include "4b/*" --local-dir \$TINYASTRAL_ROOT/weights
  2. Start the planner service:
       CREATE_CONTAINER=1 ./manipulation/tinyastral/src/scripts/run_infer.sh
  3. Check the service:
       ./manipulation/tinyastral/src/scripts/run_check.sh
MSG
