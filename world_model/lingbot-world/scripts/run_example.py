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
"""Run an upstream CLI once; measure loading, generation and encoding separately.

Launch with torchrun. Arguments after ``--`` are passed to the native CLI.
No warmup, profiler, layer hooks or changes to model configuration are added.
"""

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--entry", choices=["generate", "generate_fast"], required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    source = options.source.resolve()
    metrics = options.metrics.resolve()
    sys.path.insert(0, str(source))
    import torch
    import torch.distributed as dist
    from wan.runtime import ACCELERATOR

    entry = importlib.import_module(options.entry)
    native_args = options.native_args
    if native_args[:1] == ["--"]:
        native_args = native_args[1:]
    sys.argv = [str(source / (options.entry + ".py")), *native_args]
    args = getattr(entry, "_parse_args")()
    rank = int(os.environ.get("RANK", 0))
    result = {
        "entry": options.entry,
        "rank": rank,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "warmup_requests": 0,
        "profiler": False,
        "timing_scope": (
            "generate(): conditioning through decoded output; excludes image file read, loading and encoding"
        ),
        "deployment_sha256": hashlib.sha256((source / ".npu-adaptation.json").read_bytes()).hexdigest(),
    }

    def timed(function, name):
        @wraps(function)
        def call(*a, **kw):
            ACCELERATOR.synchronize()
            if name == "generation_s" and dist.is_initialized():
                dist.barrier()
                ACCELERATOR.synchronize()
            start = time.perf_counter()
            output = function(*a, **kw)
            ACCELERATOR.synchronize()
            result[name] = time.perf_counter() - start
            if name == "generation_s" and output is not None:
                result["output_shape_cthw"] = list(output.shape)
                # Validate after stopping the generation timer.
                result["output_finite"] = bool(torch.isfinite(output).all().item())
                if not result["output_finite"]:
                    raise RuntimeError("Generated output contains NaN or Inf")
            return output

        return call

    pipeline = entry.wan.WanI2VFast if options.entry == "generate_fast" else entry.wan.WanI2V
    start = time.perf_counter()
    with (
        patch.object(pipeline, "__init__", timed(pipeline.__init__, "loading_s")),
        patch.object(pipeline, "generate", timed(pipeline.generate, "generation_s")),
        patch.object(entry, "save_video", timed(entry.save_video, "encoding_s")),
    ):
        entry.generate(args)
    result["native_cli_s"] = time.perf_counter() - start
    metrics.parent.mkdir(parents=True, exist_ok=True)
    rank_file = metrics.with_name(f"{metrics.stem}.rank{rank}{metrics.suffix}")
    rank_file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
