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
"""Two-rank HCCL/Ulysses checks for random Animate and S2V backbones."""

import argparse
import copy
import json
import os
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU backend
from model_fixtures import make_animate, make_s2v, run_animate, run_s2v
from reporting import require, result_logger

REPORT = result_logger(__name__)


def finite_shape(name, output):
    finite = output.isfinite()
    require(
        finite.all(),
        f"Sharded {name} backbone produced non-finite values",
        shape=tuple(output.shape),
        non_finite_elements=int((~finite).sum()),
    )
    return list(output.shape)


def forward(model, *args, **kwargs):
    from wan.distributed.sequence_parallel import sp_attn_forward
    from wan.modules.s2v.model_s2v import sp_attn_forward_s2v

    model.head.head.weight.normal_(std=0.04)
    expected = model(*args, **kwargs)[0]
    sharded = copy.deepcopy(model)
    sharded.use_context_parallel = True
    fn = sp_attn_forward_s2v if type(model).__name__ == "WanModel_S2V" else sp_attn_forward
    for block in sharded.blocks:
        block.self_attn.forward = types.MethodType(fn, block.self_attn)
    actual = sharded(*args, **kwargs)[0]
    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    REPORT.info("%s SP max_error %s", type(model).__name__, float((actual - expected).abs().max()))
    return [actual]


def animate():
    m = make_animate().eval().npu()
    return finite_shape("Animate", run_animate(forward, m)[0])


def s2v():
    m = make_s2v(zero_timestep=True).eval().npu()
    return finite_shape("S2V", run_s2v(forward, m)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    dist.barrier(device_ids=[rank])
    torch.manual_seed(42)
    try:
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
            result = {"animate": animate(), "s2v": s2v()}
        if rank == 0:
            payload = {
                "status": "passed",
                "ranks": dist.get_world_size(),
                "full_weights": False,
                "shapes": result,
            }
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(payload, indent=2) + "\n")
            REPORT.info("%s", json.dumps(payload, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
