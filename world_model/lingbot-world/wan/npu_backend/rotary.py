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
"""Native Base/Fast RoPE and cached FP32 frequency preparation."""

import torch


def prepare_causal_rope_freqs(model, device):
    """Keep upstream CPU frequencies; cache contiguous FP32 cos/sin on NPU.

    The packed table is [2, positions, head_dim // 2]. Split complex values on
    CPU before transferring either component: casting complex to float directly
    would discard the imaginary component. No device FP64/complex copy is used.
    """
    device = torch.device(device)
    source = model.freqs
    if device.type != "npu":
        if source.device != device:
            model.freqs = source.to(device)
        return model.freqs
    if source.device.type != "cpu" or not source.is_complex() or source.ndim != 2:
        raise ValueError("NPU RoPE preparation requires the original CPU complex frequency table")
    # Models may be constructed under inference_mode. Such tensors have no
    # version counter, so rebuild instead of retaining an unverifiable cache.
    version = None if source.is_inference() else getattr(source, "_version")
    cached = getattr(model, "_npu_causal_rope_freqs", None)
    if version is not None and cached is not None:
        if cached[0] is source and cached[1] == version and cached[2] == device:
            return cached[3]
    packed = torch.stack((source.real.float(), source.imag.float()), dim=0)
    packed = packed.contiguous().to(device)
    setattr(model, "_npu_causal_rope_freqs", (source, version, device, packed))
    return packed


def assemble_grid(axes, grid, pairs, start_frame=0):
    """Assemble temporal, height and width frequencies in upstream axis order."""
    frames, height, width = grid
    return torch.cat(
        [
            axes[0][start_frame:start_frame + frames].view(frames, 1, 1, -1).expand(frames, height, width, -1),
            axes[1][:height].view(1, height, 1, -1).expand(frames, height, width, -1),
            axes[2][:width].view(1, 1, width, -1).expand(frames, height, width, -1),
        ],
        dim=-1,
    ).reshape(frames * height * width, 1, pairs)


def shard_coefficients(axes, grid, pairs, offset, active_length):
    full = assemble_grid(axes, grid, pairs)
    return full[offset:offset + active_length].repeat_interleave(2, dim=-1).unsqueeze(0).contiguous()


def validate_frequencies(freqs, x, pairs):
    if freqs.dtype != torch.float32 or freqs.device != x.device or freqs.ndim != 3:
        raise ValueError("Expected prepared FP32 cos/sin on the input device")
    if freqs.shape[0] != 2 or freqs.shape[2] != pairs:
        raise ValueError("Expected cos/sin shape [2, positions, head_dim/2]")


def causal_rope_apply_native(x, grid_sizes, freqs, start_frame=0):
    """Native interleaved RoPE with FP32 intermediates, original output dtype.

    This is an explicitly different numerical policy from upstream FP64 complex
    arithmetic. Preserve the upstream frequency table, axis order, frame offset,
    and unrotated sequence padding. The base FP32 coefficient table is prepared
    once by prepare_causal_rope_freqs; grid assembly still happens per call.
    """
    import torch_npu

    if x.device.type != "npu":
        raise ValueError("Native RoPE requires an NPU tensor")
    if x.ndim != 4 or x.shape[-1] % 2:
        raise ValueError("Expected [batch, sequence, heads, even head_dim]")
    pairs = x.shape[3] // 2
    validate_frequencies(freqs, x, pairs)
    bands = [pairs - 2 * (pairs // 3), pairs // 3, pairs // 3]
    cos_axes = freqs[0].split(bands, dim=1)
    sin_axes = freqs[1].split(bands, dim=1)
    outputs = []
    with torch.autocast(device_type="npu", enabled=False):
        for i, (frames, height, width) in enumerate(grid_sizes.tolist()):
            length = frames * height * width
            if length > x.shape[1] or min(frames, height, width) <= 0 or start_frame < 0:
                raise ValueError("RoPE grid or frame offset exceeds available data")
            if start_frame + frames > freqs.shape[1] or height > freqs.shape[1] or width > freqs.shape[1]:
                raise ValueError("RoPE grid or frame offset exceeds available data")

            # Complex components are adjacent pairs, not split-half ordering.
            cos = (
                assemble_grid(cos_axes, (frames, height, width), pairs, start_frame)
                .repeat_interleave(2, dim=-1)
                .unsqueeze(0)
                .contiguous()
            )
            sin = (
                assemble_grid(sin_axes, (frames, height, width), pairs, start_frame)
                .repeat_interleave(2, dim=-1)
                .unsqueeze(0)
                .contiguous()
            )
            active = x[i:i + 1, :length].float().contiguous()
            rotated = torch_npu.npu_rotary_mul(active, cos, sin, rotary_mode="interleave")[0].to(x.dtype)
            outputs.append(torch.cat((rotated, x[i, length:]), dim=0))
    return torch.stack(outputs)


def rope_apply_native(x, grid_sizes, freqs, *, rank=0, world_size=1):
    """Base RoPE on a contiguous sequence shard, including identity padding.

    Base rotates before Ulysses exchanges sequences and heads. Each rank must
    therefore use its global token offset, not Fast's full-chunk coordinates.
    Like Base upstream, return FP32; Attention performs its own BF16 cast.
    """
    import torch_npu

    if x.device.type != "npu" or x.ndim != 4 or x.shape[-1] % 2:
        raise ValueError("Expected an NPU [batch, sequence, heads, even head_dim] tensor")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid sequence-parallel rank or world size")
    pairs = x.shape[-1] // 2
    validate_frequencies(freqs, x, pairs)
    if tuple(grid_sizes.shape) != (x.shape[0], 3):
        raise ValueError("Expected one [frames, height, width] grid per batch item")
    bands = [pairs - 2 * (pairs // 3), pairs // 3, pairs // 3]
    cos_axes = freqs[0].split(bands, dim=1)
    sin_axes = freqs[1].split(bands, dim=1)
    offset = rank * x.shape[1]
    outputs = []
    with torch.autocast(device_type="npu", enabled=False):
        for i, (frames, height, width) in enumerate(grid_sizes.tolist()):
            length = frames * height * width
            if (
                min(frames, height, width) <= 0
                or max(frames, height, width) > freqs.shape[1]
                or length > x.shape[1] * world_size
            ):
                raise ValueError("RoPE grid exceeds the frequency table or global sequence")
            active_length = max(0, min(x.shape[1], length - offset))
            if active_length == 0:
                outputs.append(x[i].float())
                continue

            rotated = torch_npu.npu_rotary_mul(
                x[i:i + 1, :active_length].float().contiguous(),
                shard_coefficients(cos_axes, (frames, height, width), pairs, offset, active_length),
                shard_coefficients(sin_axes, (frames, height, width), pairs, offset, active_length),
                rotary_mode="interleave",
            )[0]
            outputs.append(torch.cat((rotated, x[i, active_length:].float()), dim=0))
    return torch.stack(outputs)
