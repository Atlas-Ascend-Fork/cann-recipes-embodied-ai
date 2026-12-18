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
CONFIG="${CONFIG:-$FASTVLA_ROOT/configs/libero.yaml}"
OUTPUT="${OUTPUT:-$FASTVLA_ROOT/runs/libero}"
NPUS="${NPUS:-1}"
SHARD="${SHARD:-}"
SKIP_BANK="${SKIP_BANK:-0}"
BANK_ONLY="${BANK_ONLY:-0}"

# Full official dataset shard counts (LIBERO: 2000 / 1000, RoboTwin 2.0: 27500 / 1250),
# used only when DRY_RUN=1 and the prepared dataset or Python dependencies are absent.
readonly LIBERO_FULL_SHARDS=2
readonly ROBOTWIN_FULL_SHARDS=22

if [[ "$SKIP_BANK" == "1" && -n "$SHARD" ]]; then
    echo "[ERROR] SHARD cannot be set together with SKIP_BANK=1." >&2
    exit 1
fi

if [[ -n "$SHARD" ]]; then
    if [[ ! "$SHARD" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] SHARD must be a non-negative integer: $SHARD" >&2
        exit 1
    fi
    if [[ "$BANK_ONLY" != "1" ]]; then
        echo "[ERROR] SHARD builds only a single shard; set BANK_ONLY=1 to build shards" >&2
        echo "[ERROR] independently, then rerun with SKIP_BANK=1 to check and train." >&2
        exit 1
    fi
fi

BUILDER="$FASTVLA_ROOT/scripts/build_bank.py"
TRAINER="$FASTVLA_ROOT/scripts/train.py"
for script in "$BUILDER" "$TRAINER"; do
    [[ -f "$script" ]] || {
        echo "[ERROR] Fast-VLA script not found: $script" >&2
        echo "[ERROR] Run ./manipulation/fastvla/src/scripts/setup.sh first." >&2
        exit 1
    }
done
[[ -f "$CONFIG" ]] || {
    echo "[ERROR] Config not found: $CONFIG" >&2
    exit 1
}
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

# The VLM is frozen, so the first-frame KV cache of every episode is built once
# into a sharded task memory bank and reused by all training steps.
bank_check=(python "$BUILDER" --config "$CONFIG" --check)

if [[ "$NPUS" -gt 1 ]]; then
    train=(torchrun "--nproc_per_node=$NPUS" "$TRAINER")
else
    train=(python "$TRAINER")
fi
train+=(--config "$CONFIG" --out "$OUTPUT" "$@")

print_command() {
    printf '%s' "$1"
    shift
    printf ' %q' "$@"
    printf '\n'
}

count_dataset_shards() {
    python - "$BUILDER" "$CONFIG" <<'PY'
import importlib.util
import math
import sys

import yaml

builder_path, config_path = sys.argv[1], sys.argv[2]
with open(config_path, "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)
spec = importlib.util.spec_from_file_location("build_bank", builder_path)
if spec is None or spec.loader is None:
    raise SystemExit(f"[ERROR] Failed to load builder module: {builder_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
bench = cfg["benchmark"]
if bench not in mod.SHARD_EPS:
    raise SystemExit(f"[ERROR] Unsupported benchmark in {config_path}: {bench}")
_, eps = mod.episodes(cfg)
if not eps:
    raise SystemExit(f"[ERROR] No episodes found for benchmark {bench!r} in {config_path}")
print(math.ceil(len(eps) / mod.SHARD_EPS[bench]))
PY
}

read_benchmark_name() {
    awk -F: '
        /^[[:space:]]*benchmark[[:space:]]*:/ {
            val = $2
            sub(/#.*/, "", val)
            gsub(/["'\''[:space:]]/, "", val)
            print val
            exit
        }
    ' "$CONFIG"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    if [[ "$SKIP_BANK" != "1" ]]; then
        if [[ -n "$SHARD" ]]; then
            print_command '[DRY_RUN]' python "$BUILDER" --config "$CONFIG" --shard "$SHARD"
            exit 0
        fi
        if command -v python >/dev/null 2>&1 && num_shards="$(count_dataset_shards 2>/dev/null | tail -n 1)" && \
            [[ "$num_shards" =~ ^[1-9][0-9]*$ ]]; then
            mapfile -t dry_shards < <(seq 0 "$((num_shards - 1))")
            for shard in "${dry_shards[@]}"; do
                print_command '[DRY_RUN]' python "$BUILDER" --config "$CONFIG" --shard "$shard"
            done
        else
            bench="$(read_benchmark_name)"
            case "$bench" in
                libero)
                    num_shards="$LIBERO_FULL_SHARDS"
                    ;;
                robotwin)
                    num_shards="$ROBOTWIN_FULL_SHARDS"
                    ;;
                *)
                    num_shards=""
                    ;;
            esac
            if [[ -n "$num_shards" ]]; then
                echo "[DRY_RUN] Note: dataset or Python dependencies are not available;" \
                    "showing full $bench shard count ($num_shards)."
                echo "[DRY_RUN] Note: actual shard count is derived from the dataset at runtime."
                mapfile -t dry_shards < <(seq 0 "$((num_shards - 1))")
                for shard in "${dry_shards[@]}"; do
                    print_command '[DRY_RUN]' python "$BUILDER" --config "$CONFIG" --shard "$shard"
                done
            else
                echo "[DRY_RUN] Note: dataset or Python dependencies are not available;" \
                    "shard count N is derived from the dataset at runtime."
                print_command '[DRY_RUN]' python "$BUILDER" --config "$CONFIG" --shard '<0..N-1>'
            fi
        fi
    fi
    print_command '[DRY_RUN]' "${bank_check[@]}"
    if [[ "$BANK_ONLY" != "1" ]]; then
        print_command '[DRY_RUN]' "${train[@]}"
    fi
    exit 0
fi

command -v python >/dev/null 2>&1 || {
    echo "[ERROR] Required command not found: python" >&2
    exit 1
}
if [[ "$BANK_ONLY" != "1" ]]; then
    command -v "${train[0]}" >/dev/null 2>&1 || {
        echo "[ERROR] Required command not found: ${train[0]}" >&2
        exit 1
    }
fi

cd "$FASTVLA_ROOT"

if [[ "$SKIP_BANK" == "1" ]]; then
    echo "[INFO] SKIP_BANK=1, reusing the existing task memory bank"
elif [[ -n "$SHARD" ]]; then
    echo "[INFO] Building the task memory bank, shard $SHARD"
    python "$BUILDER" --config "$CONFIG" --shard "$SHARD"
    echo "[INFO] BANK_ONLY=1 with SHARD=$SHARD; skipping full-bank check and training."
    echo "[INFO] After all shards are built, rerun with SKIP_BANK=1 to check the bank and train."
    exit 0
else
    num_shards="$(count_dataset_shards | tail -n 1)"
    if [[ ! "$num_shards" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] Invalid shard count returned for $CONFIG: $num_shards" >&2
        exit 1
    fi
    echo "[INFO] Building the task memory bank: $num_shards shard(s)"
    mapfile -t shards < <(seq 0 "$((num_shards - 1))")
    for shard in "${shards[@]}"; do
        echo "[INFO] Building the task memory bank, shard $shard"
        python "$BUILDER" --config "$CONFIG" --shard "$shard"
    done
fi

echo "[INFO] Checking the task memory bank"
"${bank_check[@]}"

if [[ "$BANK_ONLY" == "1" ]]; then
    echo "[INFO] BANK_ONLY=1; stopping before training."
    exit 0
fi

echo "[INFO] Training the online actor, NPUS=$NPUS"
exec "${train[@]}"
