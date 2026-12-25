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
"""Explicit CUDA/NPU runtime selection, without global API monkey-patches."""

import os

import torch

DEVICE_TYPE = os.environ.get("WAN_DEVICE", "cuda")
if DEVICE_TYPE not in ("cuda", "npu"):
    raise ValueError("WAN_DEVICE must be cuda or npu")
if DEVICE_TYPE == "npu":
    import torch_npu  # noqa: F401 - registers the NPU backend
ACCELERATOR = getattr(torch, DEVICE_TYPE)
DIST_BACKEND = "hccl" if DEVICE_TYPE == "npu" else "nccl"

AMP = ACCELERATOR.amp
