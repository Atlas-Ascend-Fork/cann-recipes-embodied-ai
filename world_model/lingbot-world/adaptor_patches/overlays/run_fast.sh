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

set -euo pipefail
# Usage: bash run_fast.sh <weight_dir> <frame_num>
# Select WAN_DEVICE=npu and ASCEND_RT_VISIBLE_DEVICES for Ascend.
WEIGHT_DIR=$1
FRAME=$2

# Parallel layout. Ulysses spans every rank; FSDP is added once there is more
# than one.
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
PARALLEL_ARGS=(--ulysses_size "$NPROC_PER_NODE")
if (( NPROC_PER_NODE > 1 )); then
    PARALLEL_ARGS+=(--dit_fsdp --t5_fsdp)
fi

# Upstream's two example requests, kept as the defaults so this script
# reproduces the original output. Override any of them in the environment to
# run other inputs, for example:
#   CASE1_IMAGE=my/image.jpg CASE1_ACTION_PATH=my CASE1_PROMPT="..." \
#     bash run_fast.sh "$WEIGHT_DIR" 81
TASK=${TASK:-i2v-A14B}
SIZE=${SIZE:-480*832}
CASE1_IMAGE=${CASE1_IMAGE:-examples/03/image.jpg}
CASE1_ACTION_PATH=${CASE1_ACTION_PATH:-examples/03}
CASE1_PROMPT=${CASE1_PROMPT:-"A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere."}
CASE2_IMAGE=${CASE2_IMAGE:-examples/04/image.jpg}
CASE2_ACTION_PATH=${CASE2_ACTION_PATH:-examples/04}
CASE2_PROMPT=${CASE2_PROMPT:-"A sweeping cinematic journey along the Great Wall of China, winding through golden autumn hills under a brilliant blue sky — stone pathways stretch into the distance, watchtowers stand sentinel, and vibrant foliage blankets the mountainsides as the camera glides smoothly forward, capturing the grandeur and timeless majesty of this ancient wonder."}

generate() {
    local image=$1 action_path=$2 prompt=$3
    torchrun --nproc_per_node="$NPROC_PER_NODE" generate_fast.py \
                               --task "$TASK" \
                               --size "$SIZE" \
                               --ckpt_dir "${WEIGHT_DIR}" \
                               --image "$image" \
                               --action_path "$action_path" \
                               "${PARALLEL_ARGS[@]}" \
                               --frame_num "${FRAME}" \
                               --prompt "$prompt"
}

# case1
generate "$CASE1_IMAGE" "$CASE1_ACTION_PATH" "$CASE1_PROMPT"

# case2
generate "$CASE2_IMAGE" "$CASE2_ACTION_PATH" "$CASE2_PROMPT"
