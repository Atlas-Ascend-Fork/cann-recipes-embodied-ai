# Copyright (c) 2026 LeeSeunghun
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

"""Public CANN attention with PointWorld's original serialized patches.

Ascend baseline: DrivingSDK's PTv3 patch uses BNSD fusion attention for uniform
patches. PointWorld compatibility: short clouds require the public TND API.
PointWorld optimization: prepare integer maps once per Point/stage and use BSND
for uniform patches. Tensor views alone are not claimed to remove data copies.
"""

from dataclasses import dataclass

import torch

from .config import current_options


@dataclass(frozen=True)
class SequenceInfo:
    ends: tuple
    uniform_length: int | None

    @classmethod
    def from_ends(cls, ends):
        ends = tuple(int(value) for value in ends)
        lengths = tuple(b - a for a, b in zip((0,) + ends[:-1], ends))
        if not lengths or min(lengths) <= 0:
            raise ValueError("Attention sequence ends must be strictly increasing")
        return cls(ends, lengths[0] if len(set(lengths)) == 1 else None)


def padding_from_counts(counts, patch_size, device):
    """Reproduce the released duplicate padding, including short clouds.

    All storage belongs to this Point. No observation or geometry is retained
    across model calls; changing the batch requires fresh maps.
    """
    counts = tuple(int(value) for value in counts)
    if patch_size <= 0 or not counts or min(counts) <= 0:
        raise ValueError("Positive patch size and nonempty clouds are required")
    pads, unpads, starts = [], [], []
    raw_offset = padded_offset = 0
    for count in counts:
        padded = ((count + patch_size - 1) // patch_size) * patch_size
        padded = padded if count > patch_size else count
        pad = torch.arange(padded, dtype=torch.int64)
        if padded != count:
            pad[count:] = torch.arange(count - patch_size, padded - patch_size)
        pads.append(pad + raw_offset)
        unpads.append(torch.arange(count, dtype=torch.int64) + padded_offset)
        starts.extend(range(padded_offset, padded_offset + padded, patch_size))
        raw_offset += count
        padded_offset += padded
    info = SequenceInfo.from_ends(starts[1:] + [padded_offset])
    cu = torch.tensor((0,) + info.ends, dtype=torch.int32, device=device)
    return torch.cat(pads).to(device), torch.cat(unpads).to(device), cu, info


def prepare_padding(point, patch_size, prefix=""):
    """Copy offsets once; a single cloud needs only its known tensor length."""
    key = (prefix, patch_size)
    cache = point.setdefault("_ascend_padding", {})
    if key not in cache:
        offset = point.offset
        if offset.numel() == 1:
            counts = [point.feat.shape[0]]
        else:
            host = offset.detach().to(device="cpu", dtype=torch.int64)
            counts = torch.diff(host, prepend=host.new_zeros(1)).tolist()
        cache[key] = padding_from_counts(counts, patch_size, point.feat.device)
    pad, unpad, cu, info = cache[key]
    point[f"{prefix}attention_sequence_info"] = info
    return pad, unpad, cu


def prepare_dtype(qkv):
    """Preserve the AMP-selected BF16/FP16 policy at the attention boundary."""
    if qkv.device.type == "npu":
        if qkv.dtype in (torch.bfloat16, torch.float16):
            return qkv
        import torch_npu  # noqa: F401 -- registers the NPU device API

        dtype = torch.bfloat16 if torch.npu.is_bf16_supported() else torch.float16
    elif qkv.device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float16
    return qkv.to(dtype)


def uniform_attention(qkv, length, scale):
    import torch_npu

    heads, dim = qkv.shape[-2:]
    if qkv.shape[0] % length:
        raise ValueError("Uniform sequence length does not divide token count")
    packed = qkv.reshape(-1, length, 3, heads, dim)
    if current_options().token_major_attention:
        # PointWorld optimization: let CANN consume token-major views.
        q, k, v = packed.unbind(2)
        output = torch_npu.npu_fusion_attention(q, k, v, heads, "BSND", scale=scale)[0]
        return output.reshape(-1, heads, dim)
    # Ascend baseline: retain the public head-major layout exactly.
    q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
    output = torch_npu.npu_fusion_attention(q, k, v, heads, "BNSD", scale=scale)[0]
    return output.transpose(1, 2).reshape(-1, heads, dim)


def fusion_attention(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    sequence_info=None,
    min_points=None,
    clouds=None,
):
    """Dispatch without changing token membership, precision, or scaling."""
    if qkv.device.type == "cuda":
        from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

        return flash_attn_varlen_qkvpacked_func(
            qkv,
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
    if qkv.device.type != "npu":
        raise NotImplementedError("Serialized attention requires CUDA or NPU")
    if causal or dropout_p:
        raise NotImplementedError("This PointWorld port requires noncausal dropout=0")
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError("Expected packed [tokens, 3, heads, head_dim] QKV")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("CANN attention expects BF16 or FP16 QKV")
    import torch_npu

    heads, dim = qkv.shape[-2:]
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    info = sequence_info
    # Ascend baseline: no extra sequence-length transfer for uniform patches.
    length = max_seqlen if min_points is not None and min_points >= max_seqlen else None
    if length is None and clouds == 1:
        length = min(max_seqlen, qkv.shape[0])
    if length is None:
        info = info or SequenceInfo.from_ends(cu_seqlens[1:].cpu().tolist())
        length = info.uniform_length
    if length is not None:
        return uniform_attention(qkv, length, scale)
    if info.ends[-1] != qkv.shape[0]:
        raise ValueError("Sequence lengths do not match token count")
    q, k, v = qkv.unbind(1)
    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        heads,
        "TND",
        scale=scale,
        actual_seq_qlen=info.ends,
        actual_seq_kvlen=info.ends,
    )[0]
