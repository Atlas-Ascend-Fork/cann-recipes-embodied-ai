# Copyright 2026 DreamX-World and LingBot-World NPU recipe contributors.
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

"""BNSD attention with a direct path and a general masked/variable-length path."""

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

# Query rows per tile on the masked/variable-length path. That path materialises
# a (rows x key_length) boolean mask, so this value bounds the mask temporary; it
# is not an operator or device limit. npu_fusion_attention accepts any row count
# here, and every tile is masked by absolute row index against the full key
# range, so the returned values do not depend on this choice: it only trades
# peak mask memory against the number of kernel launches.
MASKED_TILE_ROWS = 512


def _direct_eligible(q, k, v, q_lens, k_lens, causal, window_size):
    if q.device.type != "npu" or q.shape[0] != 1:
        return False
    if k.shape[0] != 1 or v.shape[0] != 1:
        return False
    if q.shape[1] <= 0 or not k.shape[1] == v.shape[1] > 0:
        return False
    if q_lens is not None or k_lens is not None:
        return False
    return not causal and window_size == (-1, -1)


def _attention_mask(start, end, query_length, key_length, window_size, causal, device):
    left, right = window_size
    qi = torch.arange(start, end, device=device)[:, None] + key_length - query_length
    kj = torch.arange(key_length, device=device)[None, :]
    allowed = torch.ones((end - start, key_length), dtype=torch.bool, device=device)
    if causal:
        allowed &= kj <= qi
    if left >= 0:
        allowed &= kj >= qi - left
    if right >= 0:
        allowed &= kj <= qi + right
    valid = allowed.any(dim=-1)
    # Avoid undefined all-masked kernel rows; the caller overwrites them.
    allowed[:, 0] |= ~valid
    return (~allowed)[None, None].contiguous(), valid


def _attention_tile(q, k, v, scale, blocked):
    if q.device.type == "npu":
        import torch_npu

        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            head_num=q.shape[1],
            input_layout="BNSD",
            atten_mask=blocked,
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None if blocked is None else ~blocked, scale=scale)


@dataclass
class AttentionOptions:
    """Optional arguments in the upstream FlashAttention positional order."""

    dropout_p: float = 0.0
    softmax_scale: object = None
    q_scale: object = None
    causal: bool = False
    window_size: object = (-1, -1)
    deterministic: bool = False
    dtype: torch.dtype = torch.bfloat16


def _bind_options(positional, keywords):
    names = tuple(field.name for field in fields(AttentionOptions))
    if len(positional) > len(names):
        raise TypeError("attention accepts at most 12 positional arguments")
    for name, value in zip(names, positional):
        if name in keywords:
            raise TypeError(f"attention got multiple values for argument '{name}'")
        keywords[name] = value
    return AttentionOptions(**keywords)


def _validate_inference(q, k, v, options):
    if options.dropout_p or options.deterministic:
        raise ValueError("NPU inference supports dropout=0 and deterministic=False only")
    heads = q.shape[2]
    if k.shape[2] != heads or v.shape[2] != heads:
        raise ValueError("Grouped-query attention is not implemented for this backend")


def attention(q, k, v, q_lens=None, k_lens=None, *positional, **keywords):
    """Preserve upstream positional/keyword options and contiguous BSND output.

    Optional arguments are dropout_p, softmax_scale, q_scale, causal,
    window_size, deterministic and dtype, in that order. Their defaults are
    defined by AttentionOptions; duplicate and unknown names raise TypeError.
    """
    options = _bind_options(positional, keywords)
    # Checkpoint JSON represents the same window as a list.
    options.window_size = tuple(options.window_size)
    if _direct_eligible(q, k, v, q_lens, k_lens, options.causal, options.window_size):
        _validate_inference(q, k, v, options)
        qb = q.transpose(1, 2).to(options.dtype)
        kb = k.transpose(1, 2).to(options.dtype)
        vb = v.transpose(1, 2).to(options.dtype)
        if options.q_scale is not None:
            qb = qb * options.q_scale
        scale = q.shape[-1] ** -0.5 if options.softmax_scale is None else options.softmax_scale
        values = _attention_tile(qb, kb, vb, scale, None)
        return values.transpose(1, 2).to(q.dtype).contiguous()
    return attention_reference(q, k, v, q_lens, k_lens, **vars(options))


def _reference_layout(q, k, v, q_lens, k_lens, options):
    _validate_inference(q, k, v, options)
    batch, nq = q.shape[:2]
    out = torch.zeros((*q.shape[:-1], v.shape[-1]), device=q.device, dtype=q.dtype)
    q_lengths = [nq] * batch if q_lens is None else q_lens.tolist()
    k_lengths = [k.shape[1]] * batch if k_lens is None else k_lens.tolist()
    scale = q.shape[-1] ** -0.5 if options.softmax_scale is None else options.softmax_scale
    return out, q_lengths, k_lengths, scale


def attention_reference(q, k, v, q_lens=None, k_lens=None, *positional, **keywords):
    """General path retaining bottom-right causal/window and padding semantics.

    Explicit list windows remain unnormalized here so tests can independently
    compare the tiled mask reference against the direct global-window path.
    """
    options = _bind_options(positional, keywords)
    out, q_lengths, k_lengths, scale = _reference_layout(q, k, v, q_lens, k_lens, options)
    left, right = options.window_size
    if left < -1 or right < -1:
        raise ValueError("Invalid local window")
    for b, (lq, lk) in enumerate(zip(q_lengths, k_lengths)):
        lq, lk = int(lq), int(lk)
        if not 0 <= lq <= q.shape[1] or not 0 <= lk <= k.shape[1]:
            raise ValueError("Attention lengths exceed the padded input")
        if not lq or not lk:
            continue
        qb = q[b:b + 1, :lq].transpose(1, 2).to(options.dtype)
        kb = k[b:b + 1, :lk].transpose(1, 2).to(options.dtype)
        vb = v[b:b + 1, :lk].transpose(1, 2).to(options.dtype)
        if options.q_scale is not None:
            qb = qb * options.q_scale
        masked = options.causal or options.window_size != (-1, -1)
        step = MASKED_TILE_ROWS if masked else lq
        for start in range(0, lq, step):
            end = min(start + step, lq)
            blocked = valid = None
            if masked:
                blocked, valid = _attention_mask(start, end, lq, lk, options.window_size, options.causal, q.device)
            values = _attention_tile(qb[:, :, start:end], kb, vb, scale, blocked)
            if valid is not None:
                values = values * valid[None, None, :, None]
            out[b:b + 1, start:end] = values.transpose(1, 2).to(out.dtype)
    return out
