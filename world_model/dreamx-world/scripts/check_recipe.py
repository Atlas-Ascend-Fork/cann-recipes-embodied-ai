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

"""Validate the deployed recipe and optional CPU operator semantics."""

import argparse
import ast
import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_reference(q, k, v, qlens, klens, causal, window):
    import torch

    expected = torch.zeros_like(q)
    for b, (nq, nk) in enumerate(zip(qlens, klens)):
        if not nq or not nk:
            continue
        scores = torch.einsum("qhd,khd->hqk", q[b, :nq], k[b, :nk]) / 8**0.5
        qi = torch.arange(nq)[:, None] + nk - nq
        ki = torch.arange(nk)[None, :]
        allowed = torch.ones(nq, nk, dtype=torch.bool)
        if causal:
            allowed &= ki <= qi
        if window[0] >= 0:
            allowed &= ki >= qi - window[0]
        if window[1] >= 0:
            allowed &= ki <= qi + window[1]
        scores = scores.masked_fill(~allowed[None], -float("inf"))
        probs = torch.nan_to_num(scores.softmax(-1), nan=0)
        expected[b, :nq] = torch.einsum("hqk,khd->qhd", probs, v[b, :nk])
    return expected


def check_cpu_attention(source):
    checks = []
    import torch

    attention = load(source / "wan/npu_backend/attention.py", "recipe_attention").attention
    torch.manual_seed(42)
    for causal, window, qlens, klens in [
        (False, (-1, -1), [3, 5], [4, 7]),
        (True, (-1, -1), [5, 5], [2, 7]),
        (False, (1, 0), [5, 3], [7, 2]),
        (True, (2, 0), [0, 5], [7, 0]),
    ]:
        q = torch.randn(2, 5, 2, 8)
        k = torch.randn(2, 7, 2, 8)
        v = torch.randn_like(k)
        actual = attention(
            q,
            k,
            v,
            torch.tensor(qlens),
            torch.tensor(klens),
            causal=causal,
            window_size=window,
            dtype=torch.float32,
        )
        expected = cpu_reference(q, k, v, qlens, klens, causal, window)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    checks.append("CPU attention: ragged lengths, bottom-right causal, windows, empty/all-masked rows")
    for kwargs in [{"dropout_p": 0.1}, {"deterministic": True}]:
        try:
            attention(q, k, v, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported attention option accepted")
    checks.append("unsupported attention options fail explicitly")
    return checks


def check_attention_arguments(source):
    import torch

    attention = load(source / "wan/npu_backend/attention.py", "argument_checks").attention
    q = torch.randn(1, 3, 2, 8)
    k = torch.randn(1, 5, 2, 8)
    v = torch.randn_like(k)
    options = (0.0, 0.125, 0.75, False, (-1, -1), False, torch.float32)
    expected = attention(q, k, v, softmax_scale=0.125, q_scale=0.75, dtype=torch.float32)
    actual = attention(q, k, v, None, None, *options)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for positional, keywords in [((0.0,), {"dropout_p": 0.0}), ((), {"unknown": 1}), (options + (None,), {})]:
        try:
            attention(q, k, v, None, None, *positional, **keywords)
        except TypeError:
            continue
        raise AssertionError("Invalid attention arguments were accepted")


def check_cpu_rms_norm(source):
    import torch

    rms_norm = load(source / "wan/npu_backend/normalization.py", "recipe_normalization").rms_norm
    x = torch.tensor([[0.125, 0.5, 0.75]], dtype=torch.bfloat16)
    weight = torch.tensor([1.0, 2.0, 3.0])
    for upcast in (True, False):
        values = x.float() if upcast else x
        expected = (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-5)).type_as(x) * weight
        actual = rms_norm(x, weight, 1e-5, upcast=upcast)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.source.resolve()
    manifest = json.loads((root / "adaptor_manifest.json").read_text())
    subprocess.run(
        [sys.executable, str(root / "adaptor_patches/apply.py"), "--source", str(source), "--check"], check=True
    )
    for item in manifest["files"]:
        path = source / item["path"]
        if not (hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]):
            raise AssertionError(item["path"])
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
    checks = ["deployed file hashes, syntax and patch replay"]
    if args.cpu:
        checks.extend(check_cpu_attention(source))
        check_attention_arguments(source)
        checks.append("upstream attention positional/keyword options and argument rejection")
        check_cpu_rms_norm(source)
        checks.append("public RMSNorm returns the upstream tensor for AR and Cam fallback precision")
    REPORT.info("%s", json.dumps({"status": "passed", "checks": checks, "full_generation": "not_run"}, indent=2))


if __name__ == "__main__":
    main()
