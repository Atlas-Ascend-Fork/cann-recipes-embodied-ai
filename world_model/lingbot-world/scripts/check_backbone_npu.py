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
"""Full causal backbone: camera conditioning, FP32 time embeddings, FSDP and KV eviction."""

import copy
import json
import os
import types

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger
from wan.distributed.fsdp import shard_model
from wan.distributed.sequence_parallel import (
    sp_attn_forward_causal,
    sp_dit_forward_causal,
)
from wan.modules.model_fast import WanModelFast
from wan.npu_ops import time_embedding_forward

REPORT = result_logger(__name__)

# A deliberately tiny stand-in for the deployed backbone: the dimensions below
# are small enough to run on two ranks without checkpoints, and are not the
# model's real sizes. The coupled ones are named because the caches, the rolling
# window and the chunk loop have to agree on them.
HEADS = 4
HEAD_DIM = 32
# Sinusoidal timestep frequency width, passed to the model as freq_dim.
FREQ_DIM = 32
TEXT_LEN = 16
# Latent tokens per denoising chunk, and the rolling KV window in tokens. The
# window holds two chunks, so the four-chunk loop evicts twice.
CHUNK_SEQ_LEN = 12
MAX_ATTENTION_SIZE = 24
CHUNKS = 4
FRAME_SEQ_LEN = 4
# Tolerances for the sharded-versus-reference comparison. BF16 under FSDP plus
# Ulysses reduces in a different order than the unsharded reference, so these
# bound that reordering rather than a numerical target.
BACKBONE_RTOL = 0.06
BACKBONE_ATOL = 0.05

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
world = dist.get_world_size()
device = f"npu:{rank}"
torch.set_num_threads(4)
torch.manual_seed(42)
model = (
    WanModelFast(
        model_type="i2v",
        text_len=TEXT_LEN,
        in_dim=36,
        dim=128,
        ffn_dim=256,
        freq_dim=FREQ_DIM,
        text_dim=64,
        out_dim=16,
        num_heads=HEADS,
        num_layers=2,
        local_attn_size=6,
        sink_size=3,
    )
    .eval()
    .bfloat16()
)
with torch.no_grad():
    model.head.head.weight.normal_(std=0.04)
reference = copy.deepcopy(model).to(device)
for block in model.blocks:
    block.self_attn.forward = types.MethodType(sp_attn_forward_causal, block.self_attn)
model.forward = types.MethodType(sp_dit_forward_causal, model)
sharded = shard_model(model, rank)
require(
    sharded.sharding_strategy == torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
    "shard_model did not return a fully sharded module",
    actual_strategy=str(sharded.sharding_strategy),
    expected_strategy=str(torch.distributed.fsdp.ShardingStrategy.FULL_SHARD),
)


def caches(heads):
    kv_state = [
        dict(
            k=torch.zeros(1, MAX_ATTENTION_SIZE, heads, HEAD_DIM, dtype=torch.bfloat16, device=device),
            v=torch.zeros(1, MAX_ATTENTION_SIZE, heads, HEAD_DIM, dtype=torch.bfloat16, device=device),
            global_end_index=torch.tensor(0, device=device),
            local_end_index=torch.tensor(0, device=device),
        )
        for _ in range(2)
    ]
    cross_state = [
        dict(
            k=torch.zeros(1, TEXT_LEN, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device),
            v=torch.zeros(1, TEXT_LEN, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device),
            is_init=torch.tensor(0, device=device),
        )
        for _ in range(2)
    ]
    return kv_state, cross_state


# The reference keeps every head; each sharded rank holds its Ulysses slice.
ref_kv, ref_cross = caches(HEADS)
kv, cross = caches(HEADS // world)
errors = []
with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
    # Compare timestep computation to explicit CPU FP32 using the same BF16 weights.
    emb = copy.deepcopy(reference.time_embedding).cpu().float()
    t = torch.randn(1, CHUNK_SEQ_LEN, FREQ_DIM)
    e = time_embedding_forward(reference.time_embedding, t.to(device))
    torch.testing.assert_close(e.cpu(), emb(t), rtol=0.001, atol=0.0001)
    require(
        e.dtype == torch.float32,
        "Timestep conditioning did not stay FP32 under the BF16 parameter views",
        output_dtype=str(e.dtype),
        parameter_dtype=str(next(reference.time_embedding.parameters()).dtype),
    )
    for chunk in range(CHUNKS):
        x = torch.randn(16, 3, 4, 4, dtype=torch.bfloat16).to(device)
        y = torch.randn(20, 3, 4, 4, dtype=torch.bfloat16).to(device)
        ctx = torch.randn(8, 64, dtype=torch.bfloat16).to(device)
        cam = torch.randn(1, 384, 3, 4, 4, dtype=torch.bfloat16).to(device) * 0.1
        kwargs = dict(
            x=[x],
            t=torch.tensor([500.0], device=device),
            context=[ctx],
            seq_len=CHUNK_SEQ_LEN,
            y=[y],
            dit_cond_dict={"c2ws_plucker_emb": (cam,)},
            current_start=chunk * CHUNK_SEQ_LEN,
            max_attention_size=MAX_ATTENTION_SIZE,
            frame_seqlen=FRAME_SEQ_LEN,
            cross_attn_first_call=chunk == 0,
        )
        expected = reference(**kwargs, kv_cache=ref_kv, crossattn_cache=ref_cross)[0]
        actual = sharded(**kwargs, kv_cache=kv, crossattn_cache=cross)[0]
        finite = torch.isfinite(actual)
        require(
            finite.all(),
            "Sharded backbone produced non-finite values",
            chunk=chunk,
            rank=rank,
            non_finite_elements=int((~finite).sum()),
        )
        torch.testing.assert_close(actual, expected, rtol=BACKBONE_RTOL, atol=BACKBONE_ATOL)
        errors.append(float((actual - expected).abs().max()))
if rank == 0:
    REPORT.info(
        "%s",
        json.dumps(
            {
                "status": "passed",
                "ranks": world,
                "max_errors": errors,
                "checks": [
                    "FP32 timestep vs CPU",
                    "full camera-conditioned backbone",
                    "FSDP plus Ulysses",
                    "four chunks with KV eviction",
                ],
            }
        ),
    )
dist.destroy_process_group()
