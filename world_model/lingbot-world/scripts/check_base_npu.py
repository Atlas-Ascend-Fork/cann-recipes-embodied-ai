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
"""Two-rank Base RoPE, camera/action conditioning and FSDP/Ulysses checks.

Uses random small models, not downloaded Base weights or video generation.
"""

import copy
import json
import os
import types
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger
from wan.distributed.fsdp import shard_model
from wan.distributed.sequence_parallel import sp_attn_forward, sp_dit_forward
from wan.modules.model import WanModel, rope_apply, rope_params
from wan.npu_ops import prepare_rope_freqs, rope_apply_native, time_embedding_forward

REPORT = result_logger(__name__)

# Frequency table widths, split across the temporal and the two spatial axes the
# way the upstream DiT builds them.
ROPE_AXIS_DIM = 64
ROPE_AXIS_LENGTHS = (44, 42, 42)
# Two samples with unequal token counts, so padding is exercised on both ranks
# and one rank ends up fully padded. Each grid row is (frames, height, width) in
# patches, and its product is that sample's valid token count: everything past
# it must pass through RoPE unchanged, so these values and the padded length
# have to stay in step.
ROPE_GRID = ((3, 2, 2), (1, 1, 2))
ROPE_PADDED_LENGTH = 16
ROPE_HEADS = 2
ROPE_HEAD_DIM = 128
ROPE_SHARD_COUNTS = (1, 2, 4)
# FP32 operator against the upstream CPU FP64 formula.
ROPE_RTOL, ROPE_ATOL = 2e-5, 2e-6

# Backbone probe sizes. The model is a random small stand-in, not Base weights.
BACKBONE_TEXT_LEN = 16
BACKBONE_FREQ_DIM = 32
BACKBONE_SEQ_LEN = 12
# The sharded run is also given a padded length, because Base sequence
# parallelism pads latent tokens and conditioning before sharding.
BACKBONE_PADDED_LENGTHS = (BACKBONE_SEQ_LEN, 16)
# One timestep on each side of the expert boundary.
TIMESTEPS = (900.0, 100.0)
# BF16 under FSDP plus Ulysses reduces in a different order than the unsharded
# reference; these bound that reordering rather than a numerical target.
BACKBONE_RTOL, BACKBONE_ATOL = 0.06, 0.05


def rope_valid_lengths():
    return [frames * height * width for frames, height, width in ROPE_GRID]


def compare_rope_shards(x, grid, packed, expected, size, device):
    parts = []
    for rank, part in enumerate(x.chunk(size, dim=1)):
        actual = rope_apply_native(part.to(device), grid, packed, rank=rank, world_size=size).cpu()
        require(
            actual.dtype == torch.float32,
            "Native RoPE did not return FP32",
            shards=size,
            rank=rank,
            output_dtype=str(actual.dtype),
            input_dtype=str(part.dtype),
        )
        target = expected.chunk(size, dim=1)[rank]
        torch.testing.assert_close(actual, target, rtol=ROPE_RTOL, atol=ROPE_ATOL)
        parts.append(actual)
    full = torch.cat(parts, dim=1)
    return full


def compare_rope_dtype(dtype, freqs, packed, device, reports):
    """Compare every shard count for one input dtype against the CPU FP64 formula."""
    grid = torch.tensor(ROPE_GRID)
    # Unequal lengths, padding on both ranks, and a fully padded rank.
    x = torch.randn(2, ROPE_PADDED_LENGTH, ROPE_HEADS, ROPE_HEAD_DIM, dtype=dtype)
    expected = rope_apply(x, grid, freqs)
    for size in ROPE_SHARD_COUNTS:
        full = compare_rope_shards(x, grid, packed, expected, size, device)
        for sample, valid in enumerate(rope_valid_lengths()):
            padding, original = full[sample, valid:], x[sample, valid:].float()
            require(
                torch.equal(padding, original),
                "Padding tokens past the valid length were rotated",
                dtype=str(dtype),
                shards=size,
                sample=sample,
                valid_length=valid,
                differing_elements=int((padding != original).sum()),
            )
        reports.append(
            {
                "dtype": str(dtype),
                "sequence_shards": size,
                "max_abs_error": float((full - expected).abs().max()),
            }
        )


def check_rope(device):
    freqs = torch.cat(
        [rope_params(ROPE_AXIS_DIM, length) for length in ROPE_AXIS_LENGTHS],
        dim=1,
    )
    owner = SimpleNamespace(freqs=freqs)
    packed = prepare_rope_freqs(owner, device)
    require(
        prepare_rope_freqs(owner, device) is packed,
        "prepare_rope_freqs rebuilt the device table instead of reusing the cached one",
    )
    require(
        owner.freqs is freqs and freqs.device.type == "cpu",
        "prepare_rope_freqs replaced or moved the owner's CPU frequency table",
        table_replaced=owner.freqs is not freqs,
        table_device=str(freqs.device),
    )
    reports = []
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        compare_rope_dtype(dtype, freqs, packed, device, reports)
    with torch.no_grad():
        owner.freqs[0, 0] = complex(0.5, 0.25)
    changed = prepare_rope_freqs(owner, device)
    require(changed is not packed, "An in-place edit to the frequency table did not invalidate the device cache")
    owner.freqs = owner.freqs.clone()
    require(
        prepare_rope_freqs(owner, device) is not changed,
        "Replacing the frequency table did not invalidate the device cache",
    )
    return reports


def check_backbone(device, rank, world, control):
    torch.manual_seed(42)
    model = make_backbone(control)
    reference = copy.deepcopy(model).to(device)
    for block in model.blocks:
        block.self_attn.forward = types.MethodType(sp_attn_forward, block.self_attn)
    model.forward = types.MethodType(sp_dit_forward, model)
    sharded = shard_model(model, rank)
    require(
        sharded.sharding_strategy == torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
        "shard_model did not return a fully sharded module",
        control=control,
        actual_strategy=str(sharded.sharding_strategy),
        expected_strategy=str(torch.distributed.fsdp.ShardingStrategy.FULL_SHARD),
    )
    errors = []
    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
        compare_backbone(reference, sharded, device, control, errors)
        require(
            reference.freqs.device.type == "cpu" and reference.freqs.is_complex(),
            "The model's frequency table was moved to the device or lost its complex dtype",
            control=control,
            table_device=str(reference.freqs.device),
            table_dtype=str(reference.freqs.dtype),
        )
    del sharded, reference
    torch.npu.empty_cache()
    return {"control": control, "checks": errors}


def make_backbone(control):
    model = (
        WanModel(
            model_type="i2v",
            control_type=control,
            text_len=BACKBONE_TEXT_LEN,
            in_dim=36,
            dim=128,
            ffn_dim=256,
            freq_dim=BACKBONE_FREQ_DIM,
            text_dim=64,
            out_dim=16,
            num_heads=4,
            num_layers=2,
        )
        .eval()
        .bfloat16()
    )
    with torch.no_grad():
        model.head.head.weight.normal_(std=0.04)
    return model


def compare_backbone(reference, sharded, device, control, errors):
    emb = copy.deepcopy(reference.time_embedding).cpu().float()
    t = torch.randn(1, BACKBONE_SEQ_LEN, BACKBONE_FREQ_DIM)
    actual_t = time_embedding_forward(reference.time_embedding, t.to(device))
    require(
        actual_t.dtype == torch.float32,
        "Timestep conditioning did not stay FP32 under the BF16 parameter views",
        control=control,
        output_dtype=str(actual_t.dtype),
        parameter_dtype=str(next(reference.time_embedding.parameters()).dtype),
    )
    torch.testing.assert_close(actual_t.cpu(), emb(t), rtol=0.001, atol=0.0001)
    for timestep in TIMESTEPS:
        compare_timestep(reference, sharded, device, control, timestep, errors)


def compare_timestep(reference, sharded, device, control, timestep, errors):
    """Compare the sharded backbone with the reference at one timestep."""
    x = torch.randn(16, 3, 4, 4, dtype=torch.bfloat16).to(device)
    y = torch.randn(20, 3, 4, 4, dtype=torch.bfloat16).to(device)
    ctx = torch.randn(8, 64, dtype=torch.bfloat16).to(device)
    channels = (6 if control == "cam" else 7) * 64
    cam = torch.randn(1, channels, 3, 4, 4, dtype=torch.bfloat16).to(device) * 0.1
    kwargs = dict(
        x=[x],
        t=torch.tensor([timestep], device=device),
        context=[ctx],
        y=[y],
        dit_cond_dict={"c2ws_plucker_emb": (cam,)},
    )
    expected = reference(**kwargs, seq_len=BACKBONE_SEQ_LEN)[0]
    reference_finite = torch.isfinite(expected)
    require(
        reference_finite.all() and expected.abs().max() > 0,
        "The unsharded reference output is non-finite or all zero",
        control=control,
        timestep=timestep,
        non_finite_elements=int((~reference_finite).sum()),
        max_abs=float(expected.abs().max()),
    )
    # Base SP pads both latent tokens and conditioning before sharding.
    for length in BACKBONE_PADDED_LENGTHS:
        actual = sharded(**kwargs, seq_len=length)[0]
        finite = torch.isfinite(actual)
        require(
            finite.all(),
            "The sharded backbone produced non-finite values",
            control=control,
            timestep=timestep,
            padded_sequence_length=length,
            non_finite_elements=int((~finite).sum()),
        )
        torch.testing.assert_close(actual, expected, rtol=BACKBONE_RTOL, atol=BACKBONE_ATOL)
        errors.append(
            {
                "timestep": timestep,
                "padded_sequence_length": length,
                "max_abs_error": float((actual - expected).abs().max()),
            }
        )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(4)
    dist.init_process_group("hccl")
    try:
        world = dist.get_world_size()
        require(world == 2, "Run this validation with two ranks", world_size=world)
        device = torch.device(f"npu:{rank}")
        torch.manual_seed(42)
        with torch.no_grad():
            rope = check_rope(device)
        backbones = [check_backbone(device, rank, world, c) for c in ("cam", "act")]
        if rank == 0:
            REPORT.info(
                "%s",
                json.dumps(
                    {
                        "status": "passed",
                        "ranks": world,
                        "rope": rope,
                        "backbones": backbones,
                        "full_weight_generation": "not_run",
                    },
                    indent=2,
                ),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
