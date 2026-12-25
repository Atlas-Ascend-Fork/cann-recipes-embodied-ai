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
import copy
import json

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from reporting import require, result_logger
from wan.modules.t5 import umt5_xxl

REPORT = result_logger(__name__)


kwargs = dict(
    encoder_only=True,
    vocab_size=128,
    dim=128,
    dim_attn=128,
    dim_ffn=256,
    num_heads=4,
    encoder_layers=2,
    decoder_layers=2,
    num_buckets=32,
    shared_pos=False,
    dropout=0.0,
)
torch.manual_seed(42)
torch.set_num_threads(4)
cpu = umt5_xxl(**kwargs, dtype=torch.bfloat16, device="cpu").eval()
meta = umt5_xxl(**kwargs, dtype=torch.bfloat16, device="meta").eval()
meta.load_state_dict(copy.deepcopy(cpu.state_dict()), strict=True, assign=True)
for k, v in cpu.state_dict().items():
    torch.testing.assert_close(meta.state_dict()[k], v, rtol=0, atol=0)
npu = meta.to("npu:0")
ids = torch.arange(32).view(1, 32)
mask = torch.ones_like(ids)
mask[:, 24:] = 0
with torch.no_grad():
    expected = cpu(ids, mask)
    actual = npu(ids.npu(), mask.npu()).cpu()
torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.04)
npu.cpu()
remaining = sorted({str(p.device) for p in npu.parameters() if p.device.type != "cpu"})
require(
    not remaining,
    "Parameters stayed off the host after the CPU offload call",
    remaining_devices=remaining,
    parameters=sum(1 for _ in npu.parameters()),
)
REPORT.info(
    "%s",
    json.dumps(
        {
            "status": "passed",
            "max_abs_error": float((actual.float() - expected.float()).abs().max()),
            "checks": [
                "meta checkpoint tensors exact",
                "NPU text encoder vs CPU",
                "CPU offload",
            ],
        }
    ),
)
