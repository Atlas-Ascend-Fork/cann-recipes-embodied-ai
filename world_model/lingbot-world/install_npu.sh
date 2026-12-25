#!/usr/bin/env bash
# Copyright 2026 LingBot-World NPU recipe contributors.
#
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

# SPDX-License-Identifier: Apache-2.0
# Install the recipe in a dedicated Conda environment.
set -euo pipefail
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR=""
ENV_PREFIX=""
DRY_RUN=0
usage() {
  cat <<'EOF'
Usage: bash install_npu.sh --source /path/to/pinned-upstream [--env-prefix /path/to/conda-env] [--dry-run]
Requires Conda, Git, an Ascend driver and the CANN version in environment.json
loaded in the current shell; the version is checked before anything is installed.
Creates a Python 3.12 Conda environment and installs the pinned framework and model dependencies.
An existing dedicated Python 3.12 Conda environment may be reused; base is rejected.
Weights and datasets are prepared separately. No model inference is launched.
EOF
}

# 1. Arguments.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE_DIR="${2:?Missing source}"; shift 2 ;;
    --env-prefix) ENV_PREFIX="${2:?Missing environment prefix}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done
[[ -n "$SOURCE_DIR" ]] || { usage; exit 2; }

# 2. Host prerequisites: Conda, and the CANN version environment.json pins.
CONDA_BIN="${CONDA_EXE:-$(type -P conda || true)}"
[[ -x "$CONDA_BIN" ]] || { echo "Conda executable not found. Initialize Conda or set CONDA_EXE." >&2; exit 2; }
# Disable the user site; preserve PYTHONPATH exported by CANN.
export PYTHONNOUSERSITE=1
unset PYTHONHOME
CONDA_BASE="$("$CONDA_BIN" info --base)"
# Checked here, before any environment is created, so a mismatched toolkit fails
# now rather than at the first model run.
"$CONDA_BASE/bin/python" "$RECIPE_DIR/scripts/check_runtime.py" --cann-only

# 3. Target environment: a dedicated Python 3.12 prefix, never Conda base.
SOURCE_DIR="$(cd "$SOURCE_DIR" && pwd -P)"
ENV_PREFIX="$("$CONDA_BASE/bin/python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${ENV_PREFIX:-$SOURCE_DIR/.conda-npu}")"
[[ "$ENV_PREFIX" != "$CONDA_BASE" ]] || { echo "Select a dedicated model environment, not Conda base." >&2; exit 2; }
if [[ -e "$ENV_PREFIX" ]]; then
  [[ -d "$ENV_PREFIX/conda-meta" && -x "$ENV_PREFIX/bin/python" ]] || {
    echo "Existing path is not a Conda Python environment: $ENV_PREFIX" >&2; exit 2;
  }
  "$ENV_PREFIX/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Expected Python 3.12; select a new environment.")'
fi

# 4. Source state: the pinned upstream checkout must replay cleanly.
"$CONDA_BASE/bin/python" "$RECIPE_DIR/adaptor_patches/apply.py" --source "$SOURCE_DIR" --check
if [[ "$DRY_RUN" == 1 ]]; then
  printf 'Would create or reuse Python 3.12 Conda environment: %q\n' "$ENV_PREFIX"
  printf 'Would install requirements-runtime.txt with constraints-npu.txt and check the NPU runtime\n'
  printf 'Would apply recipe to %q\n' "$SOURCE_DIR"
  printf 'Would install requirements-npu.txt with the same constraints\n'
  printf 'Would apply the pinned Diffusers FLUX constructor fix, check dependencies and record installed-packages.txt\n'
  exit 0
fi
# 5. Create or reuse the environment.
if [[ ! -d "$ENV_PREFIX/conda-meta" ]]; then
  "$CONDA_BIN" create --yes --no-default-packages --prefix "$ENV_PREFIX" python=3.12 pip
fi
"$CONDA_BIN" env config vars set --prefix "$ENV_PREFIX" PYTHONNOUSERSITE=1
RUN=("$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX")

# 6. Framework first, so the torch/torch_npu stack is verified before the model
# dependencies are built against it.
"${RUN[@]}" env -u PYTHONPATH python -m pip install -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-runtime.txt"
"${RUN[@]}" python "$RECIPE_DIR/scripts/check_runtime.py" --framework-only

# 7. Apply the recipe to the source, then install the model dependencies. SAM2
# is built without its CUDA extension.
"${RUN[@]}" python "$RECIPE_DIR/adaptor_patches/apply.py" --source "$SOURCE_DIR"
"${RUN[@]}" env -u PYTHONPATH SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -c "$RECIPE_DIR/constraints-npu.txt" -r "$RECIPE_DIR/requirements-npu.txt"
"${RUN[@]}" python "$RECIPE_DIR/scripts/apply_dependency_patches.py"

# 8. Verify the result and record the resolved versions.
"${RUN[@]}" env -u PYTHONPATH python -m pip check
"${RUN[@]}" python "$RECIPE_DIR/scripts/check_runtime.py"
"${RUN[@]}" env -u PYTHONPATH python -m pip freeze > "$ENV_PREFIX/installed-packages.txt"
printf '\nInstalled. Activate with: conda activate %q\n' "$ENV_PREFIX"
printf 'Then: cd %q && export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"\n' "$SOURCE_DIR"
