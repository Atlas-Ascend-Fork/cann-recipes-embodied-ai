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
"""S2V/Motioner segment frequencies and native FP32 interleaved rotation.

Grid metadata and complex frequency tables are prepared on CPU. The returned
real-pair tensor stays on the accelerator through concatenation and SP sharding.
No model activations are copied to CPU for frequency construction.
"""

import numpy as np
import torch


def segment_bounds(group, start):
    if not isinstance(group, list):
        origin = torch.zeros_like(group) if start is None else torch.as_tensor(start, dtype=group.dtype)
        group = [origin, origin + group, group]
        segment_start = None
    else:
        segment_start = start
    begins, ends, totals = [g.cpu() for g in group]
    if segment_start is not None:
        begins = torch.as_tensor(segment_start).cpu()
    return begins, ends, totals


def segment_table(axes, learned, origin, extent, total, pairs, count):
    if total[0] < 0:
        if learned is None or learned.shape[0] != count:
            raise ValueError("Learned frequencies must match the segment length")
        table = learned[:, None]
    elif total[0] > 0:
        selected = segment_axes(axes, origin, extent, total)
        table = torch.cat(selected, dim=-1).reshape(count, 1, pairs)
    else:
        raise ValueError("A nonempty segment requires a nonzero temporal range")
    return table


def segment_axes(axes, origin, extent, total):
    selected = []
    for axis, (o, length, span) in enumerate(zip(origin, extent, total)):
        if o * (o + length) < 0:
            raise ValueError("A rotary segment cannot cross zero")
        negative_time = axis == 0 and o < 0
        samples = np.linspace(-o, -o - span + 1, length) if negative_time else np.linspace(o, o + span - 1, length)
        values = axes[axis][samples.astype(int).tolist()]
        if negative_time:
            values = values.conj()
        shape = [1, 1, 1, -1]
        shape[axis] = length
        selected.append(values.reshape(shape).expand(*extent, -1))
    return selected


def precompute_segment_freqs(x, grid_sizes, freqs, start=None, *, padding_identity=False):
    b, s, n, dim = x.shape
    pairs = dim // 2
    learned = None
    if isinstance(freqs, list):
        freqs, learned = freqs
        learned = learned.to("cpu")
    axes = freqs.to("cpu").split([pairs - 2 * (pairs // 3), pairs // 3, pairs // 3], dim=1)
    # S2V's unfilled padding is initialized from x; Motioner leaves x unchanged.
    output = x.detach().float().reshape(b, s, n, pairs, 2).clone()
    if padding_identity:
        output[..., 0] = 1
        output[..., 1] = 0
    groups = grid_sizes if isinstance(grid_sizes, list) else [grid_sizes]
    offsets = [0] * b
    for group in groups:
        begins, ends, totals = segment_bounds(group, start)
        for i in range(b):
            origin = begins[i].tolist()
            extent = (ends[i] - begins[i]).tolist()
            total = totals[i].tolist()
            count = int(np.prod(extent))
            if count == 0:
                continue
            if count < 0 or offsets[i] + count > s:
                raise ValueError("Segment exceeds the input sequence")
            table = segment_table(axes, learned, origin, extent, total, pairs, count)
            output[i, offsets[i]:offsets[i] + count] = torch.view_as_real(table.resolve_conj()).to(
                device=x.device, dtype=torch.float32
            )
            offsets[i] += count
    return output


def apply_segment_rope(x, freqs):
    """Apply precomputed B,S,H,D/2,2 frequencies, returning upstream FP32."""
    import torch_npu

    if freqs.is_complex():
        freqs = torch.view_as_real(freqs.resolve_conj()).to(device=x.device, dtype=torch.float32)
    # CANN interleaved RoPE supports broadcast over heads, not per-head
    # coefficients. Fold heads into sequence to preserve S2V padding semantics.
    freqs = freqs.expand(*x.shape[:-1], x.shape[-1] // 2, 2)
    cos = freqs[..., 0].repeat_interleave(2, dim=-1).reshape(1, -1, 1, x.shape[-1]).contiguous()
    sin = freqs[..., 1].repeat_interleave(2, dim=-1).reshape_as(cos).contiguous()
    with torch.autocast("npu", enabled=False):
        result = torch_npu.npu_rotary_mul(x.float().reshape_as(cos).contiguous(), cos, sin, rotary_mode="interleave")
    return result.reshape_as(x)
