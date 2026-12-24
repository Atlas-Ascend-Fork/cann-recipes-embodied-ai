# Copyright 2026 DreamX-World NPU recipe contributors.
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

"""Explicit Ascend selection for the autoregressive inference path."""

import os

import torch

DEVICE_TYPE = os.environ.get("DREAMX_DEVICE", "cuda")
if DEVICE_TYPE == "npu":
    import torch_npu

    # The ACLNN path supports the interleaved rotary mode used by DreamX.
    torch.npu.set_compile_mode(jit_compile=False)
if DEVICE_TYPE not in ("cuda", "npu"):
    raise ValueError("DREAMX_DEVICE must be cuda or npu")
ACCELERATOR = getattr(torch, DEVICE_TYPE)


def device():
    return torch.device(DEVICE_TYPE, ACCELERATOR.current_device())
