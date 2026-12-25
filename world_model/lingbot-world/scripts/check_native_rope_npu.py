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
"""Validate native interleaved RoPE against independent CPU FP64 arithmetic."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger

REPORT = result_logger(__name__)

# Upstream frequency bands for head_dim=128: the temporal axis takes 44 of the
# 128 channels and each spatial axis 42, so the complex table has 22/21/21 pairs
# per axis and 64 in total. Changing a band width changes both the table layout
# and the per-axis split used to rebuild the reference, so the two are derived
# from one place here.
HEAD_DIM = 128
AXIS_DIMS = (44, 42, 42)
AXIS_PAIRS = tuple(dim // 2 for dim in AXIS_DIMS)
COMPLEX_PAIRS = HEAD_DIM // 2
# Upstream RoPE base and the longest position index the table covers.
ROPE_THETA = 10000
MAX_POSITIONS = 1024
# The packed device table keeps the real and imaginary parts in a leading pair
# of planes instead of a complex dtype.
FREQ_TABLE_SHAPE = (2, MAX_POSITIONS, COMPLEX_PAIRS)
# One chunk of three latent frames at 30x50 patches, with the trailing padding
# the pipeline allocates. Padding tokens must come back bitwise unchanged.
GRID = (3, 30, 50)
HEADS = 10
VALID_TOKENS = GRID[0] * GRID[1] * GRID[2]
PADDING_TOKENS = 7
PADDED_TOKENS = VALID_TOKENS + PADDING_TOKENS
# Every start frame a three-frame chunk takes across the 32-chunk window.
START_OFFSETS = range(0, 96, GRID[0])
# Accepted deviation of the BF16 operator output from the CPU FP64 reference.
# Both are empirical ceilings over the recorded runs, not derived bounds.
MAX_NORMALIZED_RMSE = 1e-3
MAX_ABSOLUTE_ERROR = 0.032
# An arbitrary, exactly representable coefficient written into the source table
# to prove the device cache is rebuilt rather than reused.
MUTATED_REAL, MUTATED_IMAGINARY = 0.5, 0.25


def prepare_frequencies(ops):
    # Match upstream temporal/height/width frequency bands for head_dim=128.
    freqs = []
    for dim in AXIS_DIMS:
        angles = torch.outer(
            torch.arange(MAX_POSITIONS, dtype=torch.float64),
            1.0 / ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim),
        )
        freqs.append(torch.polar(torch.ones_like(angles), angles))
    freqs = torch.cat(freqs, dim=1)
    owner = SimpleNamespace(freqs=freqs)
    device = torch.device("npu:0")
    freq_npu = ops.prepare_causal_rope_freqs(owner, device)
    require(
        owner.freqs is freqs and freqs.device.type == "cpu",
        "Preparing the device table replaced or moved the owner's CPU table",
        table_replaced=owner.freqs is not freqs,
        table_device=str(freqs.device),
    )
    require(
        freq_npu.dtype == torch.float32 and freq_npu.shape == FREQ_TABLE_SHAPE,
        "The packed device table does not have the expected FP32 real/imaginary layout",
        actual_dtype=str(freq_npu.dtype),
        actual_shape=tuple(freq_npu.shape),
        expected_shape=FREQ_TABLE_SHAPE,
    )
    require(
        freq_npu.is_contiguous(),
        "The packed device table is not contiguous",
        stride=freq_npu.stride(),
        shape=tuple(freq_npu.shape),
    )
    expected_table = torch.stack((freqs.real.float(), freqs.imag.float()))
    require(
        torch.equal(freq_npu.cpu(), expected_table),
        "The packed device table is not bitwise equal to the CPU complex table",
        differing_elements=int((freq_npu.cpu() != expected_table).sum()),
        max_abs_diff=float((freq_npu.cpu() - expected_table).abs().max()),
    )
    require(
        ops.prepare_causal_rope_freqs(owner, device) is freq_npu,
        "A second call rebuilt the device table instead of reusing the cached one",
    )
    return freqs, owner, device, freq_npu


def cpu_reference(x, start, freqs):
    """Rotate the valid tokens with the upstream CPU FP64 complex formula."""
    frames, height, width = GRID
    temporal, vertical, horizontal = AXIS_PAIRS
    axes = freqs.split(AXIS_PAIRS, dim=1)
    factors = torch.cat(
        [
            axes[0][start:start + frames].view(frames, 1, 1, temporal).expand(frames, height, width, temporal),
            axes[1][:height].view(1, height, 1, vertical).expand(frames, height, width, vertical),
            axes[2][:width].view(1, 1, width, horizontal).expand(frames, height, width, horizontal),
        ],
        dim=-1,
    ).reshape(VALID_TOKENS, 1, COMPLEX_PAIRS)
    reference = x.clone()
    valid = x[0, :VALID_TOKENS].double().reshape(VALID_TOKENS, HEADS, COMPLEX_PAIRS, 2)
    reference[0, :VALID_TOKENS] = (
        torch.view_as_real(torch.view_as_complex(valid) * factors).flatten(-2).to(x.dtype)
    )
    return reference


def check_offset(start, ops, freqs, owner, device, freq_npu, checks):
    x = torch.randn(1, PADDED_TOKENS, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    reference = cpu_reference(x, start, freqs)
    x_npu = x.npu()
    grid = torch.tensor([list(GRID)])
    actual = ops.causal_rope_apply_native(x_npu, grid, freq_npu, start).cpu()
    diff = actual[:, :VALID_TOKENS].float() - reference[:, :VALID_TOKENS].float()
    nrmse = (diff.square().mean().sqrt() / reference[:, :VALID_TOKENS].float().square().mean().sqrt()).item()
    max_abs = diff.abs().max().item()
    padding_equal = torch.equal(actual[:, VALID_TOKENS:], x[:, VALID_TOKENS:])
    finite = torch.isfinite(actual).all().item()
    checks.append(
        {
            "start_frame": start,
            "max_absolute_error": max_abs,
            "normalized_rmse": nrmse,
            "padding_bitwise_equal": padding_equal,
            "bf16_exact_match_fraction": (actual == reference).float().mean().item(),
            "finite": finite,
        }
    )
    require(
        finite and padding_equal,
        "Native RoPE returned non-finite values or rewrote the padding tokens",
        start_frame=start,
        non_finite_elements=int((~torch.isfinite(actual)).sum()),
        differing_padding_elements=int((actual[:, VALID_TOKENS:] != x[:, VALID_TOKENS:]).sum()),
    )
    require(
        nrmse < MAX_NORMALIZED_RMSE and max_abs <= MAX_ABSOLUTE_ERROR,
        "Native RoPE exceeded the accepted deviation from the CPU FP64 reference",
        start_frame=start,
        normalized_rmse=nrmse,
        max_absolute_error=max_abs,
    )
    require(
        ops.prepare_causal_rope_freqs(owner, device) is freq_npu,
        "The cached device table was rebuilt between offsets",
        start_frame=start,
    )


def check_invalidation(ops, freqs, owner, device, freq_npu):
    # A changed/replaced source must not reuse stale coefficients.
    with torch.no_grad():
        owner.freqs[0, 0] = complex(MUTATED_REAL, MUTATED_IMAGINARY)
    changed = ops.prepare_causal_rope_freqs(owner, device)
    require(changed is not freq_npu, "An in-place edit to the source table did not invalidate the device cache")
    edited = torch.tensor([MUTATED_REAL, MUTATED_IMAGINARY])
    require(
        torch.equal(changed[:, 0, 0].cpu(), edited),
        "The rebuilt device table does not carry the edited coefficient",
        rebuilt=changed[:, 0, 0].cpu().tolist(),
        expected=edited.tolist(),
    )
    owner.freqs = freqs.clone()
    replaced = ops.prepare_causal_rope_freqs(owner, device)
    require(replaced is not changed, "Replacing the source table did not invalidate the device cache")
    require(
        torch.equal(replaced.cpu(), changed.cpu()),
        "Rebuilding from an equal source table produced different coefficients",
        differing_elements=int((replaced.cpu() != changed.cpu()).sum()),
        max_abs_diff=float((replaced.cpu() - changed.cpu()).abs().max()),
    )
    # CPU/GPU upstream paths retain their complex representation.
    cpu_owner = SimpleNamespace(freqs=freqs)
    cpu_table = ops.prepare_causal_rope_freqs(cpu_owner, torch.device("cpu"))
    require(
        cpu_table is freqs,
        "The CPU path did not return the upstream complex table unchanged",
        returned_dtype=str(cpu_table.dtype),
        returned_shape=tuple(cpu_table.shape),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("tested_npu_ops", args.source / "wan/npu_backend/rotary.py")
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.npu.set_device(0)
    freqs, owner, device, freq_npu = prepare_frequencies(ops)
    checks = []
    # All 32 offsets used by short/long three-latent-frame chunks, plus padding.
    for start in START_OFFSETS:
        check_offset(start, ops, freqs, owner, device, freq_npu, checks)
    check_invalidation(ops, freqs, owner, device, freq_npu)
    result = {
        "status": "passed",
        "reference": "CPU FP64 complex upstream formula",
        "candidate": "npu_rotary_mul interleave FP32, output BF16",
        "scope": "Operator numerical tolerance only, not end-to-end video equivalence",
        "frequency_table": {
            "dtype": "float32",
            "shape": list(freq_npu.shape),
            "source_remains_cpu_complex": True,
            "cached_object_reused": True,
            "mutation_and_replacement_invalidate_cache": True,
            "cpu_path_preserved": True,
        },
        "thresholds": {
            "max_normalized_rmse": MAX_NORMALIZED_RMSE,
            "max_absolute_error": MAX_ABSOLUTE_ERROR,
        },
        "checks": checks,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.info(
        "%s",
        json.dumps(
            {
                "status": "passed",
                "cases": len(checks),
                "max_absolute_error": max(c["max_absolute_error"] for c in checks),
                "max_normalized_rmse": max(c["normalized_rmse"] for c in checks),
            }
        ),
    )


if __name__ == "__main__":
    main()
