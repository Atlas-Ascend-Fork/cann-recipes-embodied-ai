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
"""Native DiT RMSNorm with mixed-dtype compatibility.

The native operator fuses normalization and affine multiplication, so BF16 rounding
can differ from upstream's FP32 normalize -> input dtype -> multiply order.
Mixed input/weight dtypes retain upstream arithmetic and output promotion.
"""

import torch


def rms_norm(x, weight, eps):
    if x.device.type == "npu" and x.dtype == weight.dtype and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
        import torch_npu

        return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    normalized = x.float()
    normalized = normalized * torch.rsqrt(normalized.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normalized.type_as(x) * weight
