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

"""HCCL sequence parallel inference for the upstream Cam model.

Ulysses exchanges heads and sequence. Ring circulates KV blocks and merges
their softmax statistics; it never gathers the complete KV sequence.
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu

_sp = _world = _ulysses = _ring = None


class Group:
    def __init__(self, ranks, process_group):
        self.ranks = list(ranks)
        self.device_group = process_group
        self.rank = dist.get_rank()
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.rank_in_group = self.ranks.index(self.rank)
        self.world_size = len(self.ranks)

    def all_gather(self, tensor, dim=0):
        tensor = tensor.contiguous()
        outputs = [torch.empty_like(tensor) for _ in self.ranks]
        dist.all_gather(outputs, tensor, group=self.device_group)
        return torch.cat(outputs, dim=dim)


def get_sequence_parallel_rank():
    return 0 if _sp is None else _sp.rank_in_group


def get_sequence_parallel_world_size():
    return 1 if _sp is None else _sp.world_size


def model_parallel_is_initialized():
    return _sp is not None


def get_sp_group():
    if _sp is None:
        raise RuntimeError("Initialize HCCL sequence parallelism first")
    return _sp


def get_world_group():
    return _world


def init_distributed_environment(rank=None, world_size=None, **kwargs):
    global _world
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if not dist.is_initialized():
        dist.init_process_group("hccl", timeout=timedelta(minutes=10))
    if dist.get_backend() != "hccl":
        raise ValueError("NPU sequence parallelism requires HCCL")
    _world = Group(range(dist.get_world_size()), dist.group.WORLD)


def initialize_model_parallel(
    sequence_parallel_degree, ring_degree=1, ulysses_degree=1, classifier_free_guidance_degree=1
):
    global _sp, _ulysses, _ring
    if classifier_free_guidance_degree != 1:
        raise ValueError("The Cam entrypoint does not implement CFG parallelism")
    if min(ring_degree, ulysses_degree) < 1:
        raise ValueError("Parallel degrees must be positive")
    if sequence_parallel_degree != ring_degree * ulysses_degree or dist.get_world_size() != sequence_parallel_degree:
        raise ValueError("WORLD_SIZE must equal ring_degree * ulysses_degree")
    _sp = Group(range(sequence_parallel_degree), dist.group.WORLD)
    # All ranks create subgroups in the same order.
    for r in range(ring_degree):
        ranks = list(range(r * ulysses_degree, (r + 1) * ulysses_degree))
        pg = dist.new_group(ranks, backend="hccl")
        if dist.get_rank() in ranks:
            _ulysses = Group(ranks, pg)
    for u in range(ulysses_degree):
        ranks = [r * ulysses_degree + u for r in range(ring_degree)]
        pg = dist.new_group(ranks, backend="hccl")
        if dist.get_rank() in ranks:
            _ring = Group(ranks, pg)


def set_devices(ulysses_degree, ring_degree, classifier_free_guidance_degree=1):
    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", "0")))
    torch.npu.set_device(device)
    expected = ulysses_degree * ring_degree * classifier_free_guidance_degree
    if min(ulysses_degree, ring_degree, classifier_free_guidance_degree) < 1:
        raise ValueError("Parallel degrees must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) != expected:
        raise ValueError("Launch with torchrun: WORLD_SIZE must match parallel degrees")
    if expected > 1:
        init_distributed_environment()
        initialize_model_parallel(
            ulysses_degree * ring_degree, ring_degree, ulysses_degree, classifier_free_guidance_degree
        )
    return device


def _exchange(x, group, inverse=False):
    p = group.world_size
    if p == 1:
        return x
    b, s, n, d = x.shape
    if not inverse:
        if n % p:
            raise ValueError("Attention heads must be divisible by ulysses_degree")
        packed = x.reshape(b, s, p, n // p, d).permute(2, 0, 1, 3, 4).contiguous()
        out = torch.empty_like(packed)
        dist.all_to_all_single(out, packed, group=group.device_group)
        return out.permute(1, 0, 2, 3, 4).reshape(b, p * s, n // p, d)
    if s % p:
        raise ValueError("Sequence must be divisible by ulysses_degree")
    packed = x.reshape(b, p, s // p, n, d).permute(1, 0, 2, 3, 4).contiguous()
    out = torch.empty_like(packed)
    dist.all_to_all_single(out, packed, group=group.device_group)
    return out.permute(1, 2, 0, 3, 4).reshape(b, s // p, p * n, d)


def _rotate_kv(k, v, group):
    next_rank = group.ranks[(group.rank_in_group + 1) % group.world_size]
    prev_rank = group.ranks[(group.rank_in_group - 1) % group.world_size]
    packed = torch.stack((k, v)).contiguous()
    received = torch.empty_like(packed)
    requests = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, packed, next_rank, group.device_group),
            dist.P2POp(dist.irecv, received, prev_rank, group.device_group),
        ]
    )
    for request in requests:
        request.wait()
    return received[0], received[1]


class XFuserLongContextAttention:
    """The small callable interface consumed by upstream usp_attn_forward."""

    @staticmethod
    def __call__(unused, *, query, key, value, window_size=(-1, -1)):
        if tuple(window_size) != (-1, -1):
            raise ValueError("Cam sequence-parallel attention uses a global window")
        q, k, v = [_exchange(x, _ulysses).transpose(1, 2).contiguous() for x in (query, key, value)]
        output = maximum = total = None
        for step in range(_ring.world_size):
            block, block_max, block_sum, *_ = torch_npu.npu_fusion_attention(
                q,
                k,
                v,
                head_num=q.shape[1],
                input_layout="BNSD",
                scale=q.shape[-1] ** -0.5,
                keep_prob=1.0,
                sparse_mode=0,
            )
            block_max, block_sum = block_max[..., :1], block_sum[..., :1]
            if output is None:
                output, maximum, total = block.float(), block_max, block_sum
            else:
                new_max = torch.maximum(maximum, block_max)
                old_sum = total * torch.exp(maximum - new_max)
                new_sum = block_sum * torch.exp(block_max - new_max)
                total = old_sum + new_sum
                output = output * (old_sum / total) + block.float() * (new_sum / total)
                maximum = new_max
            if step + 1 < _ring.world_size:
                k, v = _rotate_kv(k, v, _ring)
        output = output.to(query.dtype).transpose(1, 2).contiguous()
        return _exchange(output, _ulysses, inverse=True)


def rope_apply_sharded(x, grid_sizes, freqs):
    """Use each rank's global token offsets, including identity padded tokens."""
    c, length = x.shape[-1] // 2, x.shape[1]
    axes = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    start = get_sequence_parallel_rank() * length
    result = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        factors = torch.cat(
            [
                axes[0][:f].view(f, 1, 1, -1, 2).expand(f, h, w, -1, 2),
                axes[1][:h].view(1, h, 1, -1, 2).expand(f, h, w, -1, 2),
                axes[2][:w].view(1, 1, w, -1, 2).expand(f, h, w, -1, 2),
            ],
            dim=-2,
        ).reshape(-1, c, 2)[start:start + length]
        count = factors.shape[0]
        if count:
            cosine = factors[..., 0].repeat_interleave(2, -1)[None, :, None].contiguous()
            sine = factors[..., 1].repeat_interleave(2, -1)[None, :, None].contiguous()
            rotated = torch_npu.npu_rotary_mul(
                x[i:i + 1, :count].float().contiguous(), cosine, sine, rotary_mode="interleave"
            ).to(x.dtype)[0]
            result.append(torch.cat((rotated, x[i, count:]), dim=0))
        else:
            result.append(x[i])
    return torch.stack(result)
