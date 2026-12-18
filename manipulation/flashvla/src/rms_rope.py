# Copyright (c) 2026 Ji_Xingyu.
# SPDX-License-Identifier: Apache-2.0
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
"""Native mixed-BF16 FlashVLA NPU optimization: RMSNorm + RoPE only.

The forward functions and their numerical checks
are described in docs/manipulation/flashvla/README.md.
"""

import hashlib
from pathlib import Path
import types

import torch
import torch_npu


def rms_forward(module, x, cond=None):
    # Upstream explicitly reduces x.float(); do not move this math to BF16.
    scale = (
        1.0 + module.weight.float() if cond is None or module.dense is None else module.flashvla_unit_scale
    )
    normalized = torch_npu.npu_rms_norm(x.float(), scale, epsilon=module.eps)[0]
    if cond is None or module.dense is None:
        return normalized.to(x.dtype), None
    if cond.shape[-1] != module.cond_dim:
        raise ValueError('Adaptive condition dimension mismatch')
    modulation = module.dense(cond)
    if x.ndim == 3 and modulation.ndim == 2:
        modulation = modulation.unsqueeze(1)
    scale, shift, gate = modulation.chunk(3, dim=-1)
    return (normalized * (1 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def rope_forward(module, positions, query, key):
    cache = module.cos_sin_cache[positions]
    cos, sin = cache.chunk(2, dim=-1)
    cos = torch.cat((cos, cos), -1).unsqueeze(2).float().contiguous()
    sin = torch.cat((sin, sin), -1).unsqueeze(2).float().contiguous()
    q, k = query.transpose(1, 2).float(), key.transpose(1, 2).float()
    heads = q.shape[2]
    rotated = torch_npu.npu_rotary_mul(torch.cat((q, k), 2).contiguous(), cos, sin, rotary_mode='half')
    q, k = rotated.split((heads, k.shape[2]), 2)
    return q.transpose(1, 2).to(query.dtype).contiguous(), k.transpose(1, 2).to(key.dtype).contiguous()


def validate_policy(policy, variant):
    if hasattr(policy, 'flashvla_operator_metadata') or hasattr(policy, '_recipe_experiment'):
        raise ValueError('Use a freshly loaded policy; optimization is already installed')
    cfg = policy.config
    if cfg.dtype != 'bfloat16':
        raise ValueError('Expected native BF16 configuration')
    if any((cfg.compile_model, cfg.fuse_qkv, cfg.fuse_gate_up)):
        raise ValueError('Selected configuration requires native BF16 eager with QKV/gate-up fusion disabled')
    if torch.npu.matmul.allow_hf32 or torch.npu.conv.allow_hf32:
        raise ValueError('Selected configuration requires HF32 matmul/conv disabled')
    parameters = list(policy.parameters())
    if variant not in ('rope', 'rms_rope'):
        raise ValueError(variant)
    if not parameters:
        raise ValueError('Expected model parameters')
    if any(p.dtype not in (torch.float32, torch.bfloat16) for p in parameters):
        raise ValueError('Expected BF16/FP32 parameter dtypes')
    if any(str(p.device) != 'npu:0' for p in parameters):
        raise ValueError('Load native mixed BF16/FP32 parameters on logical npu:0 first')
    modules = list(policy.named_modules())
    if any(
        hasattr(m, 'qkv_proj') or hasattr(m, 'gate_up_proj') or hasattr(m, '_unfused_experiment_forward')
        for _, m in modules
    ):
        raise ValueError('Projection/Attention fusion is outside this adapter configuration')
    return modules


def enable_rms_rope(policy, variant='rms_rope'):
    """Patch a native mixed-BF16 NPU policy, preserving state and sampling behavior.

    Call after loading/eval and before the first inference. Parameters are not
    replaced. Returns JSON-serializable metadata for the caller's run manifest.
    """
    from lerobot.policies.pi_gemma import PiGemmaRMSNorm
    from flashvla.layers.rope import RotaryEmbedding

    modules = validate_policy(policy, variant)
    norms = [(n, m) for n, m in modules if isinstance(m, PiGemmaRMSNorm)]
    ropes = [(n, m) for n, m in modules if isinstance(m, RotaryEmbedding)]
    if not norms or len(ropes) != 18:
        raise ValueError('Unexpected FlashVLA model structure; expected RMSNorms and 18 RoPE modules')
    # Preflight completes before any forward is replaced.
    if variant == 'rope':
        norms = []
    for _, m in norms:
        if m.dense is not None:
            m.register_buffer(
                'flashvla_unit_scale',
                torch.ones(m.dim, dtype=torch.float32, device='npu:0'),
                persistent=False,
            )
        m.forward = types.MethodType(rms_forward, m)
    for _, m in ropes:
        m.forward = types.MethodType(rope_forward, m)
    metadata = dict(
        variant=variant,
        rmsnorm_modules=[n for n, _ in norms],
        rope_modules=[n for n, _ in ropes],
        graph_mode=False,
        compile_events=[],
        fullgraph=None,
        fallback_allowed=False,
        adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        precision='native BF16/FP32; FP32 RMS/RoPE islands retained; HF32 off',
        random_sampling='unchanged; fixed fixture noise belongs to the validation harness only',
    )
    policy.flashvla_operator_metadata = metadata
    return metadata
