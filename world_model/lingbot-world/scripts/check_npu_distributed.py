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
"""Two-rank Ulysses/KV-cache and FSDP checks against an unsharded CPU model."""

import copy
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger
from wan.distributed.fsdp import shard_model
from wan.distributed.sequence_parallel import sp_attn_forward_causal
from wan.modules.model import rope_params
from wan.modules.model_fast import CausalWanSelfAttention
from wan.npu_ops import prepare_causal_rope_freqs

REPORT = result_logger(__name__)


rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
world = dist.get_world_size()
torch.manual_seed(42)
reports = []


def cache(device, heads, size):
    return dict(
        k=torch.zeros(1, size, heads, 32, dtype=torch.bfloat16, device=device),
        v=torch.zeros(1, size, heads, 32, dtype=torch.bfloat16, device=device),
        global_end_index=torch.tensor(0, device=device),
        local_end_index=torch.tensor(0, device=device),
    )


with torch.no_grad():
    for local, sink in [(-1, 0), (6, 3)]:
        cpu = CausalWanSelfAttention(128, 4, local_attn_size=local, sink_size=sink).eval().bfloat16()
        npu = copy.deepcopy(cpu).to(f"npu:{rank}")
        freqs = torch.cat([rope_params(64, 12), rope_params(64, 10), rope_params(64, 10)], dim=1)
        npu_freqs = prepare_causal_rope_freqs(SimpleNamespace(freqs=freqs), f"npu:{rank}")
        cc = cache("cpu", 4, 36 if local == -1 else 24)
        nc = cache(f"npu:{rank}", 4 // world, 36 if local == -1 else 24)
        for chunk in range(3):
            x = torch.randn(1, 12, 128, dtype=torch.bfloat16)
            grid = torch.tensor([[3, 2, 2]])
            expected = cpu(
                x,
                torch.tensor([12]),
                grid,
                freqs,
                kv_cache=cc,
                current_start=12 * chunk,
            )
            actual = sp_attn_forward_causal(
                npu,
                x.chunk(world, dim=1)[rank].to(f"npu:{rank}"),
                12,
                grid,
                npu_freqs,
                kv_cache=nc,
                current_start=12 * chunk,
                seq_lens_int=12,
                frame_seqlen=4,
            ).cpu()
            torch.testing.assert_close(actual, expected.chunk(world, dim=1)[rank], rtol=0.05, atol=0.035)
            for index in ("global_end_index", "local_end_index"):
                require(
                    int(nc[index]) == int(cc[index]),
                    f"Sharded and reference KV caches disagree on {index}",
                    local_attn_size=local,
                    chunk=chunk,
                    sharded=int(nc[index]),
                    reference=int(cc[index]),
                )
            torch.testing.assert_close(nc["k"].cpu(), cc["k"].chunk(world, dim=2)[rank], rtol=0.03, atol=0.03)
            reports.append(
                {
                    "local": local,
                    "chunk": chunk,
                    "max_abs_error": float((actual.float() - expected.chunk(world, dim=1)[rank].float()).abs().max()),
                }
            )

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(32, 32), torch.nn.Linear(32, 32)])

        def forward(self, value):
            for b in self.blocks:
                value = b(value).relu()
            return value

    torch.manual_seed(17)
    toy = Toy().eval()
    inp = torch.randn(2, 32)
    expected = toy(inp)
    sharded = shard_model(toy, rank)
    actual = sharded(inp.to(f"npu:{rank}")).cpu().float()
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.012)
    if rank == 0:
        REPORT.info(
            "%s",
            json.dumps(
                {
                    "status": "passed",
                    "ranks": world,
                    "tests": [
                        "Ulysses all-to-all",
                        "global KV cache",
                        "local KV eviction with sink",
                        "FSDP",
                    ],
                    "checks": reports,
                },
                indent=2,
            ),
        )
dist.destroy_process_group()
