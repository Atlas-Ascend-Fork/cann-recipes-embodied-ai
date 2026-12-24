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

"""FP32 native rotary embedding for AR and Cam inference."""

import torch


def rope_apply(x, grid_sizes, freqs, start_frame=0, relative_frame_indices=None):
    """FP32 fused interleaved RoPE, returning the original activation dtype.

    ``freqs`` is a device-resident FP32 [positions, D/2, 2] real view of
    the upstream complex table, cached once by the AR or Cam model. Eager
    execution with jit_compile=False is required for A2 interleave support.
    """
    import torch_npu

    if x.device.type != "npu" or freqs.device != x.device:
        raise ValueError("RoPE activations and frequency table must share an NPU")
    c = x.size(3) // 2
    if freqs.dtype != torch.float32 or freqs.ndim != 3 or freqs.shape[1:] != (c, 2):
        raise ValueError("Expected FP32 RoPE table [positions, head_dim/2, 2]")
    axes = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (frames, height, width) in enumerate(grid_sizes.tolist()):
        length = frames * height * width
        if not 0 < length <= x.size(1):
            raise ValueError("RoPE grid must fit the padded sequence")
        temporal = (
            axes[0][start_frame:start_frame + frames]
            if relative_frame_indices is None
            else axes[0][relative_frame_indices.to(device=x.device, dtype=torch.long)]
        )
        factors = torch.cat(
            [
                temporal.view(frames, 1, 1, -1, 2).expand(frames, height, width, -1, 2),
                axes[1][:height].view(1, height, 1, -1, 2).expand(frames, height, width, -1, 2),
                axes[2][:width].view(1, 1, width, -1, 2).expand(frames, height, width, -1, 2),
            ],
            dim=-2,
        ).reshape(1, length, 1, c, 2)
        # Repeat each frequency for the adjacent real/imaginary channels.
        cosine = factors[..., 0].repeat_interleave(2, dim=-1).contiguous()
        sine = factors[..., 1].repeat_interleave(2, dim=-1).contiguous()
        rotated = torch_npu.npu_rotary_mul(
            x[i:i + 1, :length].float().contiguous(), cosine, sine, rotary_mode="interleave"
        ).to(x.dtype)
        output.append(torch.cat((rotated[0], x[i, length:]), dim=0))
    return torch.stack(output)
