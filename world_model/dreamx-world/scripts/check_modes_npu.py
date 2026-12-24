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

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import torch
import torch_npu
import torchair
from accelerate import cpu_offload, cpu_offload_with_hook
from diffusers import FlowMatchEulerDiscreteScheduler
from model_fixtures import camera_model_fixture
from models.wan_transformer3d import Wan2_2Transformer3DModel
from utils.fm_solvers import FlowDPMSolverMultistepScheduler
from utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from utils.fp8_optimization import replace_parameters_by_name

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def recording_backend(graphs, compile_graph):
    def compile_and_record(graph, inputs):
        graphs.append(len(list(graph.graph.nodes)))
        return compile_graph(graph, inputs)

    return compile_and_record


torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(42)
result = {}
parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
output = Path(parser.parse_args().output)
output.parent.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    model = camera_model_fixture(Wan2_2Transformer3DModel)
    model = model.npu()
    x = torch.randn(2, 4, 3, 4, 4, device="npu", dtype=torch.bfloat16)
    ctx = torch.randn(2, 8, 32, device="npu", dtype=torch.bfloat16)
    t = torch.full((2, 12), 500.0, device="npu", dtype=torch.bfloat16)
    camera = {
        "viewmats": torch.eye(4, device="npu").repeat(2, 12, 1, 1).bfloat16(),
        "K": torch.eye(3, device="npu").repeat(2, 12, 1, 1).bfloat16(),
    }

    def forward(m):
        with torch.autocast("npu", dtype=torch.bfloat16):
            return m(x, t, ctx, seq_len=12, y_camera=camera)

    expected = forward(model)
    for mode in ("model_offload", "sequential_offload", "compile"):
        try:
            candidate = copy.deepcopy(model)
            hook = None
            compiled_graphs = []
            if mode == "model_offload":
                candidate, hook = cpu_offload_with_hook(candidate, execution_device=torch.device("npu:0"))
            elif mode == "sequential_offload":
                replace_parameters_by_name(candidate, ["modulation"], device=torch.device("npu:0"))
                candidate.time_embedding.float()
                candidate.time_projection.float()
                candidate = cpu_offload(candidate, execution_device=torch.device("npu:0"))
            else:
                native_backend = torchair.get_npu_backend()

                backend = recording_backend(compiled_graphs, native_backend)
                from unittest.mock import patch

                from wan.npu_backend.compilation import compile_transformer

                with patch.object(torchair, "get_npu_backend", return_value=backend):
                    compile_transformer(candidate)
            errors = []
            for _ in range(2):
                actual = forward(candidate)
                torch.npu.synchronize()
                torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.03)
                errors.append(float((actual - expected).abs().max()))
                if hook:
                    hook.offload()
            if mode == "compile":
                if not (compiled_graphs):
                    raise AssertionError("Check failed: compiled_graphs")
                x.add_(0.125)
                camera["viewmats"][:, :, 0, 3] = 0.05
                changed_expected = forward(model)
                changed_actual = forward(candidate)
                torch.testing.assert_close(changed_actual, changed_expected, atol=0.012, rtol=0.03)
                errors.append(float((changed_actual - changed_expected).abs().max()))
            result[mode] = {"status": "passed", "max_abs": errors, "compiled_graph_nodes": compiled_graphs}
        except Exception as exc:
            import traceback

            traceback.print_exc()
            result[mode] = {"status": "failed", "error": str(exc)[:3000]}
        output.write_text(json.dumps(result, indent=2))
    for cls in (FlowMatchEulerDiscreteScheduler, FlowUniPCMultistepScheduler, FlowDPMSolverMultistepScheduler):
        try:
            cpu, npu = cls(), cls()
            cpu.set_timesteps(4, device="cpu")
            npu.set_timesteps(4, device="npu")
            sample = torch.randn(1, 4, 3, 4, 4)
            actual = sample.npu()
            expected = sample.clone()
            for tc, tn in zip(cpu.timesteps, npu.timesteps):
                prediction = torch.randn_like(sample)
                expected = cpu.step(prediction, tc, expected, return_dict=False)[0]
                actual = npu.step(prediction.npu(), tn, actual, return_dict=False)[0]
            torch.testing.assert_close(actual.cpu(), expected, atol=2e-4, rtol=2e-4)
            result[cls.__name__] = {"status": "passed", "max_abs": float((actual.cpu() - expected).abs().max())}
        except Exception as exc:
            import traceback

            traceback.print_exc()
            result[cls.__name__] = {"status": "failed", "error": str(exc)[:3000]}
        output.write_text(json.dumps(result, indent=2))
REPORT.info("%s", json.dumps(result, indent=2))

if __name__ == "__main__":
    raise SystemExit(any(v["status"] != "passed" for v in result.values()))
