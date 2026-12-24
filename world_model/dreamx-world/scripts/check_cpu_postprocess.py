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

"""Check CPU correction against the pinned upstream, including chunk boundaries."""

import argparse
import ast
import importlib
import json
import logging
import shutil
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)

git_executable = shutil.which("git")
if git_executable is None:
    raise RuntimeError("Git must be installed and available on PATH")


def load_reference(source):
    sys.path.insert(0, str(source))
    module = importlib.import_module("utils.postprocess")
    backend = importlib.import_module("utils.cpu_postprocess")
    upstream = subprocess.check_output(
        [git_executable, "-C", str(source), "show", "HEAD:utils/postprocess.py"]
    ).decode()
    namespace = {}
    exec(compile(upstream, "<pinned-upstream-postprocess>", "exec"), namespace)
    reference = namespace.get("postprocess_video_frames")
    if reference is None:
        raise AssertionError("Pinned upstream is missing postprocess_video_frames")
    original_ast = next(n for n in ast.parse(upstream).body if isinstance(n, ast.FunctionDef))
    retained_ast = next(
        n
        for n in ast.parse((source / "utils/postprocess.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_postprocess_video_frames_reference"
    )
    retained_ast.name = original_ast.name
    if not (ast.dump(original_ast) == ast.dump(retained_ast)):
        raise AssertionError("Check failed: ast.dump(original_ast) == ast.dump(retained_ast)")
    return module, backend, reference


def check_chunks(module, reference, rng):
    checks = []
    for frames, strength in product((0, 1, 2, 8, 9, 10, 20, 21, 22, 33, 34), (0.0, 0.3, 1.0)):
        x = torch.from_numpy(rng.uniform(0, 255, (2, frames, 3, 31, 47)).astype(np.float32)).permute(0, 1, 3, 4, 2)
        for explicit in (False, True):
            ref = torch.from_numpy(rng.uniform(0, 255, (31, 47, 3)).astype(np.float32)) if explicit else None
            before = x.clone()
            expected = reference(x, ref, strength)
            actual = module.postprocess_video_frames(x, ref, strength)
            if not (torch.equal(actual, expected)):
                raise AssertionError((frames, strength, explicit))
            if not (torch.equal(x, before)):
                raise AssertionError("Input was mutated")
            if not (actual.dtype == expected.dtype and actual.shape == expected.shape):
                raise AssertionError("Check failed: actual.dtype == expected.dtype and actual.shape == expected.shape")
            if frames <= 1 and actual is not x:
                raise AssertionError("Check failed: actual is x")
            checks.append(dict(frames=frames, strength=strength, explicit_reference=explicit, exact=True))
    return checks


def check_edge_cases(module, backend, reference, rng, checks):
    for kind in ("constant", "constant_channel", "out_of_range", "contiguous", "uint8", "float64"):
        x = torch.from_numpy(rng.uniform(0, 255, (1, 34, 25, 37, 3)).astype(np.float32))
        if kind == "constant":
            x.fill_(128)
        elif kind == "constant_channel":
            x[..., 0] = 0
        elif kind == "out_of_range":
            x = x * 2 - 128
        elif kind == "uint8":
            x = x.byte()
        elif kind == "float64":
            x = x.double()
        expected = reference(x, x[0, 0], 0.3)
        actual = module.postprocess_video_frames(x, x[0, 0], 0.3)
        if not (torch.equal(actual, expected)):
            raise AssertionError(kind)
        checks.append(dict(case=kind, exact=True))
    x = torch.rand(1, 34, 31, 47, 3) * 255
    with patch.object(backend, "_correct_frame", side_effect=RuntimeError("worker failed")):
        try:
            module.postprocess_video_frames(x)
        except RuntimeError as error:
            if not (str(error) == "worker failed"):
                raise AssertionError("Unexpected worker error") from error
        else:
            raise AssertionError("Worker exception was not propagated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    module, backend, reference = load_reference(source)
    # Only this isolated test process adjusts thread settings.
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(42)
    checks = check_chunks(module, reference, rng)
    check_edge_cases(module, backend, reference, rng, checks)
    # Full production frame size, strided native layout, two dependency boundaries.
    x = torch.from_numpy(rng.uniform(0, 255, (1, 33, 3, 704, 1280)).astype(np.float32)).permute(0, 1, 3, 4, 2)
    cv2.setNumThreads(192)
    start = time.perf_counter()
    expected = reference(x, color_correction_strength=1.0)
    reference_s = time.perf_counter() - start
    start = time.perf_counter()
    actual = module.postprocess_video_frames(x, color_correction_strength=1.0)
    parallel_s = time.perf_counter() - start
    if not (torch.equal(actual, expected)):
        raise AssertionError("Check failed: torch.equal(actual, expected)")
    REPORT.info(
        "%s",
        json.dumps(
            dict(
                status="passed",
                upstream_reference_body_unchanged=True,
                checks=checks,
                workers=4,
                fallback_and_worker_exception="passed",
                full_resolution=dict(
                    shape=list(x.shape),
                    opencv_threads=cv2.getNumThreads(),
                    reference_s=reference_s,
                    parallel_s=parallel_s,
                    float32_bitwise_equal=True,
                ),
            ),
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
