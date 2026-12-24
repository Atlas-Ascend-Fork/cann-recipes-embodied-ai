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

"""Wan RMSNorm with an NPU inference fast path and upstream dtype promotion."""

import torch


def _can_fuse(x, weight):
    return (
        x.device.type == "npu"
        and weight.device == x.device
        and x.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype == x.dtype
        and 2 <= x.ndim <= 8
        and weight.shape == (x.shape[-1],)
        and x.numel() > 0
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    )


def rms_norm(x, weight, eps, *, upcast=True):
    """Use FP32 for the fallback reduction unless the model reduces in its input dtype."""
    if _can_fuse(x, weight):
        import torch_npu

        return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    values = x.float() if upcast else x
    normalized = values * torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normalized.type_as(x) * weight
