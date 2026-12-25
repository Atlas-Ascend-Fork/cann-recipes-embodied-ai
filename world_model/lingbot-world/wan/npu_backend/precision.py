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
"""Precision compatibility for timestep conditioning and complex frequencies."""

import torch
import torch.nn.functional as F


def time_embedding_forward(module, x):
    """Keep timestep conditioning FP32 despite BF16 FSDP parameter views."""
    if x.device.type != "npu":
        return module(x)
    with torch.amp.autocast("npu", enabled=False):
        x = x.float()
        for layer in module:
            if isinstance(layer, torch.nn.Linear):
                bias = None if layer.bias is None else layer.bias.float()
                x = F.linear(x, layer.weight.float(), bias)
            else:
                x = layer(x)
        return x.float()


def cat_complex_frequencies(parts, dim=-1):
    """Preserve complex128 precision; aclnnCat lacks that dtype on Atlas A2.

    Concatenate the identical real views on the accelerator and restore the
    complex view. No CPU transfer or arithmetic/precision change is introduced.
    """
    if parts[0].device.type == "npu" and parts[0].dtype == torch.complex128:
        axis = dim if dim >= 0 else dim - 1
        return torch.view_as_complex(torch.cat([torch.view_as_real(p) for p in parts], dim=axis))
    return torch.cat(parts, dim=dim)


def to_fp64(value):
    """Preserve requested FP64: torch_npu Tensor.to(double) returns FP32.

    Allocate and copy on the original NPU; BF16/FP32 widening is exact.
    CPU inputs retain the upstream CPU conversion, with no device transfer.
    """
    if value.device.type != "npu" or value.dtype == torch.float64:
        return value.to(dtype=torch.float64)
    result = torch.empty(value.shape, dtype=torch.float64, device=value.device)
    result.copy_(value)
    return result
