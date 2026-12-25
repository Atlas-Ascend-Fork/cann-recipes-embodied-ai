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
"""Check fixed NPU attention dispatch, output layout and supported input shapes."""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger

REPORT = result_logger(__name__)

# Probe shapes. These are shape coverage only and carry no model meaning: the
# lengths are small, odd and unequal on purpose, so the checks exercise
# unaligned sequence lengths rather than kernel-friendly powers of two.
BATCH = 1
MULTI_BATCH = 2
QUERY_LENGTH = 17
KEY_LENGTH = 29
HEADS = 2
HEAD_DIM = 32
# Valid prefixes shorter than the padded lengths above, for the q_lens/k_lens
# padding path.
VALID_QUERY_LENGTH = 13
VALID_KEY_LENGTH = 19
# Fewer keys than queries, so a causal mask leaves leading query rows with no
# visible key: the all-masked-row case.
SHORT_KEY_LENGTH = 3
# (left, right) offsets for the local-window path.
LOCAL_WINDOW = (3, 1)


def inputs(
    batch=BATCH,
    nq=QUERY_LENGTH,
    nk=KEY_LENGTH,
    heads=HEADS,
    dim=HEAD_DIM,
    dtype=torch.bfloat16,
    strided=False,
):
    def tensor(length):
        data = torch.randn(
            batch,
            length * (2 if strided else 1),
            heads,
            dim,
            device="npu",
            dtype=dtype,
        )
        return data[:, ::2] if strided else data

    return tensor(nq), tensor(nk), tensor(nk)


def compare(backend, qkv, kwargs=None, direct=True, case="default shapes"):
    kwargs = kwargs or {}
    expected = backend.attention_reference(*qkv, **kwargs)
    with patch.object(backend, "attention_reference", wraps=backend.attention_reference) as fallback:
        actual = backend.attention(*qkv, **kwargs)
        require(
            fallback.call_count == (0 if direct else 1),
            "Attention took the wrong dispatch path",
            case=case,
            expected_path="direct" if direct else "reference",
            reference_calls=fallback.call_count,
            query_shape=tuple(qkv[0].shape),
        )
    require(
        actual.shape == expected.shape and actual.dtype == expected.dtype,
        "Output shape or dtype differs from the reference",
        case=case,
        actual_shape=tuple(actual.shape),
        expected_shape=tuple(expected.shape),
        actual_dtype=str(actual.dtype),
        expected_dtype=str(expected.dtype),
    )
    require(
        actual.is_contiguous() and actual.stride() == expected.stride(),
        "Output is not contiguous in the reference layout",
        case=case,
        contiguous=actual.is_contiguous(),
        actual_stride=actual.stride(),
        expected_stride=expected.stride(),
    )
    equal = torch.equal(actual, expected)
    difference = (
        {}
        if equal
        else {
            "max_abs_diff": float((actual.float() - expected.float()).abs().max()),
            "differing_elements": int((actual != expected).sum()),
            "elements": actual.numel(),
        }
    )
    require(equal, "Direct and reference outputs are not bitwise equal", case=case, **difference)
    return actual


def check_dispatch_cases(backend, checks):
    direct_cases = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for strided in (False, True):
            for options in (
                {},
                {"q_scale": 0.75, "softmax_scale": 0.125},
                {"dtype": torch.float16},
            ):
                compare(
                    backend,
                    inputs(dtype=dtype, strided=strided),
                    options,
                    case=f"direct {dtype}, strided={strided}, options={sorted(options)}",
                )
                direct_cases += 1
    checks.append(
        f"{direct_cases} direct cases: bitwise equality, dtype, shape, contiguous strides; "
        "BF16/FP16/FP32, strided inputs, q_scale and softmax_scale"
    )
    # Each case names the dispatch condition that must send it to the reference
    # path: padding lengths, masking, or an empty sequence.
    fallback_cases = (
        ("multi-batch input", MULTI_BATCH, QUERY_LENGTH, KEY_LENGTH, {}),
        (
            "CPU padding lengths",
            BATCH,
            QUERY_LENGTH,
            KEY_LENGTH,
            {"q_lens": torch.tensor([VALID_QUERY_LENGTH]), "k_lens": torch.tensor([VALID_KEY_LENGTH])},
        ),
        (
            "device padding lengths",
            BATCH,
            QUERY_LENGTH,
            KEY_LENGTH,
            {"q_lens": torch.tensor([QUERY_LENGTH], device="npu")},
        ),
        ("causal mask", BATCH, QUERY_LENGTH, KEY_LENGTH, {"causal": True}),
        ("local window", BATCH, QUERY_LENGTH, KEY_LENGTH, {"window_size": LOCAL_WINDOW}),
        ("all-masked rows", BATCH, QUERY_LENGTH, SHORT_KEY_LENGTH, {"causal": True}),
        ("empty query sequence", BATCH, 0, KEY_LENGTH, {}),
        ("empty key sequence", BATCH, QUERY_LENGTH, 0, {}),
    )
    for case, batch, nq, nk, kwargs in fallback_cases:
        compare(backend, inputs(batch, nq, nk), kwargs, direct=False, case=f"fallback {case}")
    checks.append(
        f"{len(fallback_cases)} fallback cases: "
        + ", ".join(case for case, *_ in fallback_cases)
    )


def check_dispatch_guards(backend, checks):
    q, k, v = inputs()
    for options in (
        {"dropout_p": 0.1},
        {"deterministic": True},
        {"window_size": (-2, -1)},
    ):
        try:
            backend.attention(q, k, v, **options)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Unsupported option accepted instead of raising ValueError (options={options!r})"
            )
    grouped_k, grouped_v = k[:, :, :1], v[:, :, :1]
    try:
        backend.attention(q, grouped_k, grouped_v)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Grouped-query attention accepted instead of raising ValueError "
            f"(query_heads={q.shape[2]}; key_heads={grouped_k.shape[2]})"
        )
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []

    def record_dispatch(self, func, types, args=(), kwargs=None):
        calls.append(str(func))
        return func(*args, **(kwargs or {}))

    qkv = inputs(strided=True)
    with (
        patch.object(TorchDispatchMode, "__torch_dispatch__", record_dispatch),
        TorchDispatchMode(),
    ):
        backend.attention(*qkv).flatten(2)
    writeback = [op for op in calls if "aten.zeros" in op or "aten.slice" in op]
    require(
        not writeback,
        "Direct path allocated or sliced an output buffer instead of returning the kernel result",
        unexpected_ops=writeback,
        total_dispatched_ops=len(calls),
    )
    checks += [
        "unsupported options reject",
        "direct output avoids zeros and slice writeback",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    path = Path(__file__).resolve().parents[1] / "wan/npu_backend/attention.py"
    spec = importlib.util.spec_from_file_location("attention_under_test", path)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    torch.npu.set_device(0)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    checks = []

    check_dispatch_cases(backend, checks)
    check_dispatch_guards(backend, checks)
    result = {"status": "passed", "checks": checks, "full_generation": "not_run"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.info("%s", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
