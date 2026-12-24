#!/usr/bin/env python3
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

"""Compare direct/reference NPU attention and optionally benchmark real shapes.

Run in the recipe's torch_npu environment with an idle visible NPU. No weights
are loaded. Timing includes wrapper dispatch and output flatten, with explicit
device synchronization outside each measured group; it is not model speedup.
"""

# These tests intentionally verify private dispatch/cache contracts.

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def check_direct(inputs, compare, checks):
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for strided in (False, True):
            for options in ({}, {"q_scale": 0.75, "softmax_scale": 0.125}, {"dtype": torch.float16}):
                compare(inputs(dtype=dtype, strided=strided), options)
    checks.append(
        "18 direct cases: bitwise equality, dtype, shape, contiguous strides; "
        "BF16/FP16/FP32, strided inputs, q_scale and softmax_scale"
    )


def check_fallbacks(inputs, compare, checks):
    for batch, nq, nk, kwargs in (
        (2, 17, 29, {}),
        (1, 17, 29, {"q_lens": torch.tensor([13]), "k_lens": torch.tensor([19])}),
        (1, 17, 29, {"q_lens": torch.tensor([17], device="npu")}),
        (1, 17, 29, {"causal": True}),
        (1, 17, 29, {"window_size": (3, 1)}),
        (1, 17, 3, {"causal": True}),
        (1, 0, 29, {}),
        (1, 17, 0, {}),
    ):
        compare(inputs(batch, nq, nk), kwargs, direct=False)
    checks.append(
        "8 fallback cases: multi-batch, CPU/device lengths, causal/window, all-masked rows and empty sequences"
    )


def check_window_case(backend, qkv, window, batch):
    expected = backend.attention(*qkv, window_size=window)
    with patch.object(torch_npu, "npu_fusion_attention", wraps=torch_npu.npu_fusion_attention) as fusion:
        actual = backend.attention(*qkv, window_size=list(window))
        if window == (-1, -1):
            if not (fusion.call_count == batch):
                raise AssertionError("Check failed: fusion.call_count == batch")
            if not (all(call.kwargs["atten_mask"] is None for call in fusion.call_args_list)):
                raise AssertionError(
                    "Check failed: all((call.kwargs['atten_mask'] is None for call in fusion.call_args_list))"
                )
    if not (torch.equal(actual, expected)):
        raise AssertionError("Check failed: torch.equal(actual, expected)")


def check_windows(backend, inputs, checks):
    for batch in (1, 2):
        qkv = inputs(batch=batch, nq=1025, nk=1025)
        for window in ((-1, -1), (3, 1)):
            check_window_case(backend, qkv, window, batch)
        # Use all-allowed tiled masks as an independent dispatch reference.
        legacy = backend.attention_reference(*qkv, window_size=[-1, -1])
        actual = backend.attention(*qkv, window_size=[-1, -1])
        torch.testing.assert_close(actual, legacy, atol=0.016, rtol=0.016)
    checks.append(
        "JSON list/tuple windows agree; B=1/2 global attention uses one unmasked "
        "kernel per sample; tiled-mask reference numerical comparison"
    )


def check_production_windows(backend, inputs, checks):
    production_window_errors = []
    for batch in (1, 2):
        qkv = inputs(batch=batch, nq=18480, nk=18480, heads=24, dim=128)
        legacy = backend.attention_reference(*qkv, window_size=[-1, -1])
        actual = backend.attention(*qkv, window_size=[-1, -1])
        torch.testing.assert_close(actual, legacy, atol=0.016, rtol=0.016)
        production_window_errors.append(
            {"batch": batch, "tokens": 18480, "max_abs": float((actual.float() - legacy.float()).abs().max())}
        )
    checks.append(
        "Cam production 18480-token B=1/2 JSON-window outputs agree with tiled-mask reference within BF16 tolerance"
    )
    return production_window_errors


def check_rejections(backend, inputs, checks):
    qkv = inputs()
    for options in ({"dropout_p": 0.1}, {"deterministic": True}, {"window_size": (-2, -1)}):
        for implementation in (backend.attention_reference, backend.attention):
            try:
                implementation(*qkv, **options)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Unsupported option accepted: {options}")
    q, k, v = qkv
    for implementation in (backend.attention_reference, backend.attention):
        try:
            implementation(q, k[:, :, :1], v[:, :, :1])
        except ValueError:
            pass
        else:
            raise AssertionError("GQA accepted")
    checks.append("unsupported dropout, deterministic, window and GQA reject in both modes")


def trace_operations(implementation, qkv):
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []

    def record_dispatch(unused, func, types, args=(), kwargs=None):
        calls.append(str(func))
        return func(*args, **(kwargs or {}))

    with patch.object(TorchDispatchMode, "__torch_dispatch__", record_dispatch), TorchDispatchMode():
        implementation(*qkv).flatten(2)
    return calls


def check_dispatch(backend, inputs, checks):
    qkv = inputs(strided=True)
    operations = {}
    implementations = {"general": backend.attention_reference, "direct": backend.attention}
    for name, implementation in implementations.items():
        operations[name] = trace_operations(implementation, qkv)
    if not (any("aten.zeros" in op for op in operations.get("general"))):
        raise AssertionError("Check failed: any(('aten.zeros' in op for op in operations['general']))")
    if not (not any("aten.zeros" in op or "aten.slice" in op for op in operations.get("direct"))):
        raise AssertionError(
            "Check failed: not any(('aten.zeros' in op or 'aten.slice' in op for op in operations['direct']))"
        )
    checks.append("dispatch trace: no output zeros or slice operations in direct path including downstream flatten")

    return operations, implementations


def benchmark_round(implementations, qkv, repeat, results):
    order = ("general", "direct") if repeat % 2 == 0 else ("direct", "general")
    for name in order:
        implementation = implementations.get(name)
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            implementation(*qkv).flatten(2)
        torch.npu.synchronize()
        results[name].append((time.perf_counter() - start) * 1000 / 20)


def benchmark_shapes(inputs, compare, implementations):
    measurements = []
    # DreamX DiT shapes, converted from BNSD to wrapper BSND.
    shapes = [(2640, k, 24, 128) for k in (512, 2640, 5280, 10560)] + [(2640, 2640, 24, 32)]
    for nq, nk, heads, dim in shapes:
        qkv = inputs(nq=nq, nk=nk, heads=heads, dim=dim, strided=True)
        compare(qkv)
        results = {name: [] for name in implementations}
        for implementation in implementations.values():
            for _ in range(5):
                implementation(*qkv).flatten(2)
        torch.npu.synchronize()
        for repeat in range(6):
            benchmark_round(implementations, qkv, repeat, results)
        medians = {k: statistics.median(v) for k, v in results.items()}
        measurements.append(
            {
                "bsnd_q": list(qkv[0].shape),
                "bsnd_k": list(qkv[1].shape),
                "input_dtype": str(qkv[0].dtype),
                "strided_inputs": True,
                "output_bitwise_equal": True,
                "milliseconds_samples": results,
                "milliseconds_median": medians,
                "reduction_percent": 100 * (1 - medians.get("direct") / medians.get("general")),
            }
        )
        REPORT.info("%s", json.dumps(measurements[-1]))
    return measurements


def comparators(backend):
    def inputs(batch=1, nq=17, nk=29, heads=2, dim=32, dtype=torch.bfloat16, strided=False):
        def tensor(length):
            data = torch.randn(batch, length * (2 if strided else 1), heads, dim, device="npu", dtype=dtype)
            return data[:, ::2] if strided else data

        return tensor(nq), tensor(nk), tensor(nk)

    def compare(qkv, kwargs=None, direct=True):
        kwargs = kwargs or {}
        expected = backend.attention_reference(*qkv, **kwargs)
        with patch.object(backend, "attention_reference", wraps=backend.attention_reference) as fallback:
            actual = backend.attention(*qkv, **kwargs)
            if not (fallback.call_count == (0 if direct else 1)):
                raise AssertionError("Check failed: fallback.call_count == (0 if direct else 1)")
        if not (actual.shape == expected.shape and actual.dtype == expected.dtype):
            raise AssertionError("Check failed: actual.shape == expected.shape and actual.dtype == expected.dtype")
        if not (actual.is_contiguous() and actual.stride() == expected.stride()):
            raise AssertionError("Check failed: actual.is_contiguous() and actual.stride() == expected.stride()")
        if not (torch.equal(actual, expected)):
            raise AssertionError("Direct/reference output differs")
        return actual

    return inputs, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    path = Path(__file__).resolve().parents[3] / "module/wan_npu/attention.py"
    spec = importlib.util.spec_from_file_location("attention_under_test", path)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    torch.npu.set_device(0)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    checks = []

    inputs, compare = comparators(backend)
    check_direct(inputs, compare, checks)
    check_fallbacks(inputs, compare, checks)
    check_windows(backend, inputs, checks)
    production_window_errors = check_production_windows(backend, inputs, checks)
    check_rejections(backend, inputs, checks)
    operations, implementations = check_dispatch(backend, inputs, checks)
    measurements = []
    if args.benchmark:
        measurements = benchmark_shapes(inputs, compare, implementations)
    result = {
        "status": "passed",
        "checks": checks,
        "dispatch_operations": operations,
        "production_window_errors": production_window_errors,
        "backend_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(0),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "benchmark_scope": "wrapper plus flatten; synthetic values with archived shapes; not end-to-end",
        "benchmarks": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.info("%s", json.dumps({"status": "passed", "checks": checks}))


if __name__ == "__main__":
    main()
