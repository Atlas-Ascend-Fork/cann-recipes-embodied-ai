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

"""Check DiT fused RMSNorm numerics and paired NPU performance."""

import json
import logging
import statistics
import sys
import time
from functools import partial
from unittest.mock import patch

import torch
import torch_npu
from wan.modules.model_2_2 import WanRMSNorm

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def original(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def timed(fn, repeats=30):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000 / repeats


def benchmark_case(x, layer):
    old = partial(original, x, layer.weight, layer.eps)
    new = partial(layer, x)
    for _ in range(10):
        old()
        new()
    samples = []
    for repeat in range(6):
        if repeat % 2:
            after, before = timed(new), timed(old)
        else:
            before, after = timed(old), timed(new)
        samples.append(dict(original_ms=before, fused_ms=after))
    return dict(
        shape=list(x.shape),
        samples=samples,
        original_median_ms=statistics.median(s["original_ms"] for s in samples),
        fused_median_ms=statistics.median(s["fused_ms"] for s in samples),
    )


def check_case(dtype, dim, length, checks, benchmarks):
    layer = WanRMSNorm(dim, eps=1e-6).to(dtype=dtype, device="npu")
    layer.weight.copy_(torch.randn(dim, dtype=dtype, device="npu") * 0.2 + 1)
    x = torch.randn(1, length, dim, dtype=dtype, device="npu")
    with patch.object(torch_npu, "npu_rms_norm", wraps=torch_npu.npu_rms_norm) as fused:
        actual = layer(x)
        if not (fused.call_count == 1):
            raise AssertionError("Check failed: fused.call_count == 1")
    expected = original(x, layer.weight, layer.eps)
    # Same formula, different BF16 intermediate rounding.
    atol, rtol = (0.04, 0.025) if dtype == torch.bfloat16 else (3e-6, 3e-6)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    if not (actual.dtype == dtype and actual.shape == x.shape):
        raise AssertionError("Check failed: actual.dtype == dtype and actual.shape == x.shape")
    ref = original(x.float(), layer.weight.float(), layer.eps)
    checks.append(
        dict(
            dtype=str(dtype),
            shape=list(x.shape),
            max_abs_error=float((actual.float() - expected.float()).abs().max()),
            relative_l2_error=float(
                torch.linalg.vector_norm(actual.float() - expected.float()) / torch.linalg.vector_norm(expected.float())
            ),
            fused_rmse_to_fp32=float((actual.float() - ref).square().mean().sqrt()),
            original_rmse_to_fp32=float((expected.float() - ref).square().mean().sqrt()),
        )
    )
    if dtype == torch.bfloat16:
        benchmarks.append(benchmark_case(x, layer))


def check_gradients():
    # Training/autograd is outside this inference optimization's contract.
    layer = WanRMSNorm(128).to(device="npu")
    x = torch.randn(2, 8, 128, device="npu", requires_grad=True)
    with patch.object(torch_npu, "npu_rms_norm", side_effect=AssertionError("gradient path dispatched fused")):
        actual = layer(x)
        expected = original(x, layer.weight, layer.eps)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        ga = torch.autograd.grad(actual.sum(), (x, layer.weight), retain_graph=True)
        ge = torch.autograd.grad(expected.sum(), (x, layer.weight))
        for a, e in zip(ga, ge):
            torch.testing.assert_close(a, e, atol=0, rtol=0)


def check_small_activations(dtype):
    atol, rtol = (0.04, 0.025) if dtype == torch.bfloat16 else (3e-6, 3e-6)
    # Epsilon, noncontiguous tokens, batch > 1, and small activations.
    layer = WanRMSNorm(128, eps=1e-5).to(device="npu", dtype=dtype)
    for scale in (0.0, 1e-4, 1.0, 100.0):
        x = (torch.randn(2, 18, 128, device="npu", dtype=dtype) * scale)[:, ::2]
        actual = layer(x)
        expected = original(x, layer.weight, layer.eps)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        if not (torch.isfinite(actual).all()):
            raise AssertionError("Check failed: torch.isfinite(actual).all()")


def main():
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(20261020)
    checks, benchmarks = [], []
    with torch.inference_mode():
        for dtype in (torch.bfloat16, torch.float32):
            for dim, length in ((3072, 2640), (768, 2640), (3072, 512)):
                check_case(dtype, dim, length, checks, benchmarks)
            check_small_activations(dtype)
        # Last-axis stride, empty input, and mixed weight dtype must preserve
        # the supported fused behavior or explicitly retain upstream semantics.
        layer = WanRMSNorm(128, eps=1e-6).to(device="npu", dtype=torch.bfloat16)
        x = torch.randn(2, 8, 256, device="npu", dtype=torch.bfloat16)[..., ::2]
        torch.testing.assert_close(layer(x), original(x, layer.weight, layer.eps), atol=0.04, rtol=0.025)
        with patch.object(torch_npu, "npu_rms_norm", side_effect=AssertionError("fallback dispatched fused")):
            empty = x[:, :0]
            if not (layer(empty).shape == empty.shape):
                raise AssertionError("Check failed: layer(empty).shape == empty.shape")
            layer.float()
            torch.testing.assert_close(layer(x), original(x, layer.weight, layer.eps), atol=0, rtol=0)
        cpu = WanRMSNorm(128)
        x = torch.randn(2, 8, 128)
        torch.testing.assert_close(cpu(x), original(x, cpu.weight, cpu.eps), rtol=0, atol=0)
    check_gradients()
    REPORT.info(
        "%s",
        json.dumps(
            dict(
                status="passed",
                fallback_tests=["CPU", "empty", "mixed dtype", "autograd and gradients"],
                checks=checks,
                paired_benchmarks=benchmarks,
                note="Synchronized host timings include dispatch; not whole-model speedup",
            ),
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
