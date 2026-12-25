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
"""Instance-scoped SAM2 rotary adaptation; no third-party global monkey-patch."""

import math

import torch
from sam2.modeling.sam.transformer import RoPEAttention
from torch.nn import functional as F

from .segment_rotary import apply_segment_rope


class NPURoPEAttention(RoPEAttention):
    def forward(self, q, k, v, num_k_exclude_rope=0):
        if q.device.type != "npu":
            return super().forward(q, k, v, num_k_exclude_rope)
        q = self._separate_heads(self.q_proj(q), self.num_heads)
        k = self._separate_heads(self.k_proj(k), self.num_heads)
        v = self._separate_heads(self.v_proj(v), self.num_heads)
        length = q.shape[-2]
        key = (length, q.device)
        if getattr(self, "_npu_freq_key", None) != key:
            side = math.isqrt(length)
            if side * side != length:
                raise ValueError("SAM2 axial RoPE requires a square spatial grid")
            cis = self.compute_cis(end_x=side, end_y=side).cpu()
            self._npu_freq = torch.view_as_real(cis).to(device=q.device, dtype=torch.float32)[None, :, None]
            self._npu_freq_key = key
        freq = self._npu_freq
        q = apply_segment_rope(q.transpose(1, 2), freq).transpose(1, 2).to(q.dtype)
        rotate_len = k.size(-2) - num_k_exclude_rope
        if rotate_len:
            if rotate_len != length:
                if not self.rope_k_repeat or rotate_len % length:
                    raise ValueError("Memory length must be a multiple of the spatial grid")
                freq = freq.repeat(1, rotate_len // length, 1, 1, 1)
            rotated = apply_segment_rope(k[:, :, :rotate_len].transpose(1, 2), freq).transpose(1, 2).to(k.dtype)
            k = torch.cat([rotated, k[:, :, rotate_len:]], dim=-2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p if self.training else 0.0)
        return self.out_proj(self._recombine_heads(out))
