#!/usr/bin/env python3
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
"""Check DiT RMSNorm native dtype/error bounds and mixed-dtype fallback."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger

REPORT = result_logger(__name__)

# DiT hidden size of the LingBot-World backbones, so the normalised axis has the
# length the deployed model uses.
DIT_DIM = 5120
# Probe sequence lengths. Small and odd on purpose, to avoid aligned shapes; the
# strided case allocates twice the hidden size and takes every second column so
# the input reaching the operator is non-contiguous.
NATIVE_SEQUENCE = 19
FALLBACK_SEQUENCE = 7
# eps values used by the upstream DiT blocks, covered in both variants.
EPS_CASES = ((False, 1e-6), (True, 1e-5))
# Relative tolerance against the FP64 mathematical target, per input dtype. The
# fused operator normalises and scales in one pass, so its rounding differs from
# the upstream FP32-normalise-then-cast order; these bounds reflect the dtype's
# own precision rather than a measured error budget.
RELATIVE_TOLERANCE = {torch.bfloat16: 0.01, torch.float16: 0.002, torch.float32: 1e-5}
ABSOLUTE_TOLERANCE = 1e-5


def load_norm(source):
    spec = importlib.util.spec_from_file_location("normalization", source / "wan/npu_backend/normalization.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Exercise the actual deployed class without loading checkpoints/pipelines.
    tree = ast.parse((source / "wan/modules/model.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WanRMSNorm")
    namespace = {"nn": torch.nn, "torch": torch, "rms_norm": module.rms_norm}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "<WanRMSNorm>", "exec"),
        namespace,
    )
    cls = namespace.get("WanRMSNorm")
    if cls is None:
        raise RuntimeError("Deployed WanRMSNorm class is missing")
    return cls


def check_native_norm(cls, dtype, strided, eps, results):
    x = torch.randn(1, NATIVE_SEQUENCE, DIT_DIM * (2 if strided else 1), dtype=dtype, device="npu")
    if strided:
        x = x[..., ::2]
    norm = cls(DIT_DIM, eps).to(device="npu", dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
        reference = getattr(norm, "_norm")(x.float()).type_as(x) * norm.weight
        actual = norm(x)
        require(
            actual.dtype == reference.dtype and actual.shape == reference.shape,
            "Native RMSNorm output shape or dtype differs from the upstream expression",
            strided=strided,
            actual_shape=tuple(actual.shape),
            expected_shape=tuple(reference.shape),
            actual_dtype=str(actual.dtype),
            expected_dtype=str(reference.dtype),
        )
        finite = torch.isfinite(actual)
        require(
            finite.all().item(),
            "Native RMSNorm produced non-finite values",
            dtype=str(dtype),
            strided=strided,
            non_finite_elements=int((~finite).sum()),
        )
        # Compare fused arithmetic to a high precision mathematical target.
        cpu = x.cpu().double()
        gamma = norm.weight.cpu().double()
        target = cpu * torch.rsqrt(cpu.square().mean(-1, keepdim=True) + eps) * gamma
        torch.testing.assert_close(
            actual.cpu().double(),
            target,
            rtol=RELATIVE_TOLERANCE[dtype],
            atol=ABSOLUTE_TOLERANCE,
        )
        error = (actual.float() - reference.float()).abs()
        results.append(
            {
                "dtype": str(dtype),
                "strided": strided,
                "eps": eps,
                "output_dtype": str(actual.dtype),
                "vs_upstream_max_abs": error.max().item(),
                "vs_upstream_mean_abs": error.mean().item(),
            }
        )


def check_fallback_norm(cls):
    # FP32 parameter views must not be silently rounded to BF16.
    norm = cls(DIT_DIM).to("npu")
    x = torch.randn(1, FALLBACK_SEQUENCE, DIT_DIM, dtype=torch.bfloat16, device="npu")
    with torch.no_grad():
        actual = norm(x)
        upstream = getattr(norm, "_norm")(x.float()).type_as(x) * norm.weight
        require(
            torch.equal(actual, upstream),
            "Mixed-dtype RMSNorm is not bitwise equal to the upstream expression",
            input_dtype=str(x.dtype),
            weight_dtype=str(norm.weight.dtype),
            differing_elements=int((actual != upstream).sum()),
            max_abs_diff=float((actual.float() - upstream.float()).abs().max()),
        )
        require(
            actual.dtype == torch.float32,
            "FP32 weights did not promote the mixed-dtype output to FP32",
            input_dtype=str(x.dtype),
            weight_dtype=str(norm.weight.dtype),
            output_dtype=str(actual.dtype),
        )
        zero = torch.zeros(1, 1, DIT_DIM, dtype=torch.bfloat16, device="npu")
        zero_out = norm.to(torch.bfloat16)(zero)
        require(
            torch.equal(zero_out, zero),
            "All-zero input did not normalise to zero",
            output_dtype=str(zero_out.dtype),
            non_zero_elements=int((zero_out != 0).sum()),
            max_abs=float(zero_out.abs().max()),
        )
        cpu_norm = cls(DIT_DIM)
        cpu_x = x.cpu()
        cpu_actual = cpu_norm(cpu_x)
        cpu_upstream = getattr(cpu_norm, "_norm")(cpu_x.float()).type_as(cpu_x) * cpu_norm.weight
        require(
            torch.equal(cpu_actual, cpu_upstream),
            "CPU RMSNorm differs from its original expression",
            differing_elements=int((cpu_actual != cpu_upstream).sum()),
            max_abs_diff=float((cpu_actual.float() - cpu_upstream.float()).abs().max()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cls = load_norm(args.source)
    torch.manual_seed(42)
    results = []
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for strided, eps in EPS_CASES:
            check_native_norm(cls, dtype, strided, eps, results)
    check_fallback_norm(cls)
    payload = {
        "status": "passed",
        "native_cases": results,
        "mixed_dtype_preserves_fp32_output": True,
        "zero_finite": True,
        "cpu_unchanged": True,
        "full_generation": "not_run_by_this_script",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    REPORT.info("%s", json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
