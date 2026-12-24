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

"""NPU compatibility operations preserving the upstream precision policy."""

__all__ = ["cat_complex_frequencies", "index_complex_frequencies", "time_embedding_forward", "to_fp64"]

import torch
import torch.nn.functional as F

from .frequency import cat_complex_frequencies, to_fp64


def index_complex_frequencies(freqs, indices):
    """Exact real-view indexing avoids unsupported complex128 aclnnIndex."""
    if freqs.device.type == "npu" and freqs.dtype == torch.complex128:
        return torch.view_as_complex(torch.view_as_real(freqs)[indices].contiguous())
    return freqs[indices]


def time_embedding_forward(module, x):
    """Keep timestep conditioning FP32 despite BF16 FSDP parameter views."""
    if x.device.type != "npu":
        return module(x)
    with torch.amp.autocast("npu", enabled=False):
        x = x.float()
        for layer in module:
            if isinstance(layer, torch.nn.Linear) and hasattr(layer, "_hf_hook"):
                # Sequential offload must materialize weights through its hook.
                # setup_models keeps these two conditioning modules FP32.
                x = layer(x)
            elif isinstance(layer, torch.nn.Linear):
                bias = None if layer.bias is None else layer.bias.float()
                x = F.linear(x, layer.weight.float(), bias)
            else:
                x = layer(x)
        return x.float()
