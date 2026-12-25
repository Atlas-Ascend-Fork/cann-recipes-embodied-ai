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
"""Validate deployment, pinned dependencies and optional CPU attention semantics."""

import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from reporting import require, result_logger

REPORT = result_logger(__name__)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_deployment(root, source):
    manifest = json.loads((root / "adaptor_manifest.json").read_text())
    replay = subprocess.run(
        [
            sys.executable,
            str(root / "adaptor_patches/apply.py"),
            "--source",
            str(source),
            "--check",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    reported = (replay.stderr.strip() or replay.stdout.strip()).splitlines()
    require(
        replay.returncode == 0,
        "Replaying the recipe against the pinned source failed",
        source=str(source),
        exit_code=replay.returncode,
        error=reported[-1] if reported else "",
    )
    for item in manifest["files"]:
        path = source / item["path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(
            actual == item["sha256"],
            "Deployed file does not match the manifest digest",
            path=str(path),
            expected_sha256=item["sha256"],
            actual_sha256=actual,
        )
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
    for name in ("generate.py", "generate_fast.py"):
        require(
            (source / name).is_file(),
            "Native entrypoint is missing from the deployed source",
            entrypoint=name,
            source=str(source),
        )


def check_pins(root):
    pins = dict(
        line.split("==", 1)
        for line in (root / "constraints-npu.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )
    names = set()
    for name in ("requirements-npu.txt", "requirements-runtime.txt"):
        names.update(
            line.strip() for line in (root / name).read_text().splitlines() if line.strip() and not line.startswith("#")
        )
    require(
        names == set(pins),
        "Dependency groups and the constraints file do not cover the same distributions",
        unpinned=sorted(names - set(pins)),
        unused_pins=sorted(set(pins) - names),
    )


def check_cpu_attention(root, checks):
    import torch

    attention = load(root / "wan/npu_backend/attention.py", "recipe_attention").attention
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
        expected = cpu_attention_reference(q, k, v, actual, causal, window, qlens, klens)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    checks.append("CPU attention: ragged lengths, bottom-right causal, windows, empty/all-masked rows")
    for kwargs in [{"dropout_p": 0.1}, {"deterministic": True}]:
        try:
            attention(q, k, v, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Unsupported attention option accepted instead of raising ValueError (options={kwargs!r})"
            )
    checks.append("unsupported attention options fail explicitly")


def cpu_attention_reference(q, k, v, actual, causal, window, qlens, klens):
    import torch

    expected = torch.zeros_like(actual)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.source.resolve()
    check_deployment(root, source)
    check_pins(root)
    checks = [
        "patch replay and deployed file hashes",
        "Python syntax and native entrypoints",
        "dependency groups use one complete set of version pins",
    ]
    if args.cpu:
        check_cpu_attention(root, checks)
    REPORT.info(
        "%s",
        json.dumps(
            {"status": "passed", "checks": checks, "full_generation": "not_run"},
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
