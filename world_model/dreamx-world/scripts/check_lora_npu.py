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
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from model_fixtures import TINY_DIT_CONFIG
from models.wan_transformer3d import Wan2_2Transformer3DModel
from safetensors.torch import save_file
from utils.lora_peft import configure_lora_for_model
from utils.lora_utils import merge_lora, unmerge_lora
from wan.modules.causal_camera_model_2_2_prope_infinity import CausalWanModel

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)

torch.set_num_threads(2)
torch.npu.set_device(0)
torch.manual_seed(42)
parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
output = Path(parser.parse_args().output)
output.parent.mkdir(parents=True, exist_ok=True)
checks = []
with tempfile.TemporaryDirectory() as taskdir, torch.no_grad():
    cam = Wan2_2Transformer3DModel(
        model_type="ti2v", add_control_adapter=True, cam_method="prope", **TINY_DIT_CONFIG
    ).eval()
    state = {
        "blocks.0.self_attn.q.lora_A.weight": torch.randn(4, 128) * 0.03,
        "blocks.0.self_attn.q.lora_B.weight": torch.randn(128, 4) * 0.03,
    }
    path = Path(taskdir) / "synthetic-cam-lora.safetensors"
    save_file(state, str(path))
    cpu = SimpleNamespace(transformer=cam)
    npu = SimpleNamespace(transformer=copy.deepcopy(cam).npu())
    before = cam.blocks[0].self_attn.q.weight.clone()
    for name, fn in [("merge", merge_lora), ("unmerge", unmerge_lora)]:
        fn(cpu, str(path), 0.55, device="cpu", dtype=torch.float32)
        fn(npu, str(path), 0.55, device="npu", dtype=torch.float32)
        a = cpu.transformer.blocks[0].self_attn.q.weight
        b = npu.transformer.blocks[0].self_attn.q.weight.cpu()
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        if name == "merge":
            if not (not torch.equal(a, before)):
                raise AssertionError("Check failed: not torch.equal(a, before)")
        else:
            torch.testing.assert_close(a, before, atol=2e-6, rtol=2e-6)
        checks.append({"kind": "cam_" + name, "max_abs": float((a - b).abs().max())})
    ar = CausalWanModel(
        model_type="ti2v", local_attn_size=6, sink_size=3, add_control_adapter=True, attn_compress=4, **TINY_DIT_CONFIG
    ).eval()
    ar = configure_lora_for_model(ar, "generator", {"rank": 4, "alpha": 4, "dropout": 0}, False).npu()
    count = 0
    maxerror = 0.0
    for module in ar.modules():
        if not hasattr(module, "lora_A"):
            continue
        torch.nn.init.normal_(module.lora_A["default"].weight, std=0.03)
        torch.nn.init.normal_(module.lora_B["default"].weight, std=0.03)
        x = torch.randn(2, 7, module.in_features, device="npu")
        expected = (
            module.base_layer(x) + module.lora_B["default"](module.lora_A["default"](x)) * module.scaling["default"]
        )
        actual = module(x)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        maxerror = max(maxerror, float((actual - expected).abs().max()))
        count += 1
    if not (count > 0):
        raise AssertionError("Check failed: count > 0")
    checks.append({"kind": "ar_peft", "linear_modules": count, "max_abs": maxerror})
result = {
    "status": "passed",
    "scope": "synthetic LoRA load/merge/unmerge and real AR target modules; not pretrained adapter quality",
    "checks": checks,
}
output.write_text(json.dumps(result, indent=2))
REPORT.info("%s", json.dumps(result, indent=2))
