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
FASTVLA_REPO_URL="${FASTVLA_REPO_URL:-https://github.com/Garfield-kh/FastVLA.git}"
FASTVLA_COMMIT="ad69ea0f32595801a015dfbd70fb77876d694752"
OPENDM_ROOT="${OPENDM_ROOT:-$WORKSPACE_ROOT/opendm}"
OPENDM_REPO_URL="${OPENDM_REPO_URL:-https://github.com/dexmal/opendm.git}"
OPENDM_COMMIT="e41e501"

SKIP_DEPS=false
SKIP_RUNTIME_CHECK=false

usage() {
    cat <<USAGE
Usage: $0 [OPTIONS]

Clone Fast-VLA and OpenDM, pin them to the recipe revisions and install the
platform-independent Python dependencies.

Options:
  --skip-deps           Do not install Python dependencies.
  --skip-runtime-check  Skip the torch / torch_npu / OpenDM import and NPU device checks.
  -h, --help            Show this help message.

Environment variables:
  FASTVLA_ROOT          Fast-VLA checkout path (default: $WORKSPACE_ROOT/FastVLA).
  FASTVLA_REPO_URL      Fast-VLA upstream Git URL.
  OPENDM_ROOT           OpenDM checkout path (default: $WORKSPACE_ROOT/opendm).
  OPENDM_REPO_URL       OpenDM upstream Git URL.
  DRY_RUN               Set to 1 to print the planned commands without cloning,
                        switching revisions or installing anything.

Install matching torch, torchvision and torch-npu packages before running this
script, and source the CANN set_env.sh in the current shell.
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
        --skip-deps)
            SKIP_DEPS=true
            shift
            ;;
        --skip-runtime-check)
            SKIP_RUNTIME_CHECK=true
            shift
            ;;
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
    dry_run_repo() {
        local root="$1" url="$2" commit="$3"
        if [[ ! -d "$root/.git" ]]; then
            echo "[DRY_RUN] git clone $url $root"
        fi
        echo "[DRY_RUN] git -C $root fetch origin $commit --depth=1"
        echo "[DRY_RUN] git -C $root checkout --detach $commit"
    }
    dry_run_repo "$FASTVLA_ROOT" "$FASTVLA_REPO_URL" "$FASTVLA_COMMIT"
    dry_run_repo "$OPENDM_ROOT" "$OPENDM_REPO_URL" "$OPENDM_COMMIT"
    if [[ "$SKIP_DEPS" == false ]]; then
        echo "[DRY_RUN] python -m pip install transformers==5.3.0 -r $FASTVLA_ROOT/requirements.txt"
        echo "[DRY_RUN] python -m pip install -e $OPENDM_ROOT --no-deps"
    fi
    if [[ "$SKIP_RUNTIME_CHECK" == false ]]; then
        echo "[DRY_RUN] python -c 'import torch, torch_npu, opendm'  # runtime import and NPU device check"
    fi
    exit 0
fi

command -v git >/dev/null 2>&1 || error "Required command not found: git"
command -v python >/dev/null 2>&1 || error "Required command not found: python"

pin_repo() {
    local root="$1" url="$2" commit="$3" name="$4"
    if [[ ! -d "$root/.git" ]]; then
        info "Cloning $name into $root"
        git clone "$url" "$root"
    fi
    cd "$root"
    if [[ -n "$(git status --porcelain)" ]]; then
        error "$name checkout has local changes; refusing to switch revisions."
    fi
    git fetch origin "$commit" --depth=1 2>/dev/null || git fetch origin
    git checkout --detach "$commit"
    info "$name pinned to $(git rev-parse HEAD)"
}

pin_repo "$FASTVLA_ROOT" "$FASTVLA_REPO_URL" "$FASTVLA_COMMIT" "Fast-VLA"
pin_repo "$OPENDM_ROOT" "$OPENDM_REPO_URL" "$OPENDM_COMMIT" "OpenDM"

# torch_npu cannot be imported before its platform-independent dependencies are
# installed, so only check that the packages are present.
python -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('torch') and u.find_spec('torch_npu') else 1)" || {
    error "Install matching torch, torchvision and torch-npu packages before setup."
}

if [[ "$SKIP_DEPS" == false ]]; then
    info "Installing Fast-VLA platform-independent dependencies"
    # requirements.txt provides pyyaml, which torch_npu imports at import time
    # without declaring it as a dependency.
    python -m pip install transformers==5.3.0 -r "$FASTVLA_ROOT/requirements.txt"
    info "Installing OpenDM (DM0.5 model class only, no dependency resolution)"
    python -m pip install -e "$OPENDM_ROOT" --no-deps
fi

if [[ "$SKIP_RUNTIME_CHECK" == false ]]; then
    python - <<'PY'
import sys

import torch
import torch_npu
# Import only to verify that OpenDM is installed; the class itself is not used here.
from opendm.model.dm05.dm05_arch import DM05ForConditionalGeneration  # noqa: F401

print(f"[INFO] torch {torch.__version__}, torch_npu {torch_npu.__version__}")
available = torch.npu.is_available()
device_count = torch.npu.device_count() if available else 0
print(f"[INFO] npu available: {available}, device count: {device_count}")
if not available or device_count == 0:
    print("[ERROR] No usable NPU device found. Source the CANN set_env.sh in the "
          "current shell and check the NPU driver with npu-smi info.", file=sys.stderr)
    sys.exit(1)
PY
    info "Verified torch, torch_npu and OpenDM imports and NPU devices"
fi

cat <<MSG

Fast-VLA workspace is ready.
Fast-VLA: $FASTVLA_ROOT ($FASTVLA_COMMIT)
OpenDM:   $OPENDM_ROOT ($OPENDM_COMMIT)

Next steps:
  1. Download the released checkpoints:
       hf download kehong/FastVLA-weights --local-dir \$FASTVLA_ROOT/checkpoints
  2. Check the installation:
       CHECK=1 ./manipulation/fastvla/src/scripts/run_infer.sh
MSG
