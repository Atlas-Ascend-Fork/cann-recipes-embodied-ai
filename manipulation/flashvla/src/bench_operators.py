# Copyright (c) 2026 Ji_Xingyu.
# SPDX-License-Identifier: Apache-2.0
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
"""Compare original and replacement FlashVLA forwards on synthetic NPU inputs."""

import logging
import statistics
import sys
from time import perf_counter

import torch
from flashvla.layers.rope import RotaryEmbedding
from lerobot.policies.pi_gemma import PiGemmaRMSNorm

from rms_rope import rms_forward, rope_forward


def measure(original, replacement, inputs):
    pairs = zip(original(*inputs), replacement(*inputs), strict=True)
    deltas = [float((a.float() - b.float()).abs().max()) for a, b in pairs if a is not None]
    calls = [original, replacement]
    elapsed = [[], []]
    for call in calls:
        for _ in range(20):
            call(*inputs)
    for block in range(10):
        for index in ((0, 1) if block % 2 == 0 else (1, 0)):
            torch.npu.synchronize()
            start = perf_counter()
            for _ in range(100):
                calls[index](*inputs)
            torch.npu.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000
            elapsed[index].append(elapsed_ms / 100)
    return [round(statistics.median(times), 4) for times in elapsed], deltas


@torch.inference_mode()
def main():
    torch.manual_seed(237)
    torch.set_num_threads(8)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    device = "npu:0"
    dtype = torch.bfloat16
    rope = RotaryEmbedding(256, 256, 512, 10000).to(device)
    positions = torch.arange(40, device=device).unsqueeze(0)
    query = torch.randn(1, 8, 40, 256, dtype=dtype).to(device)
    key = torch.randn(1, 1, 40, 256, dtype=dtype).to(device)
    result = measure(rope.forward, lambda *xs: rope_forward(rope, *xs), (positions, query, key))
    logging.info("RoPE %s", result)
    x = torch.randn(1, 40, 1024, dtype=dtype).to(device)
    for adaptive in (False, True):
        norm = PiGemmaRMSNorm(1024, cond_dim=1024 if adaptive else None).to(device, dtype)
        if adaptive:
            norm.dense.weight.normal_(std=0.01)
            norm.register_buffer("flashvla_unit_scale", torch.ones(1024, device=device), persistent=False)
        else:
            norm.weight.normal_(std=0.01)
        cond = torch.randn(1, 1024, dtype=dtype).to(device) if adaptive else None
        result = measure(norm.forward, lambda *xs: rms_forward(norm, *xs), (x, cond))
        logging.info("%s %s", "AdaRMS" if adaptive else "RMSNorm", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
    main()
