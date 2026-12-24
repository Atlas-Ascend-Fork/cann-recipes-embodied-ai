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

"""Actual causal backbone + PRoPE + rolling KV cache against CPU reference."""

# These tests intentionally verify private dispatch/cache contracts.

import copy
import json
import logging
import sys
from types import SimpleNamespace

import torch
import torch_npu
from model_fixtures import TINY_DIT_CONFIG
from pipeline.pipeline_causal_camera import CausalCameraInferencePipeline
from utils.scheduler import FlowMatchScheduler
from utils.wan_wrapper import WanDiffusionCameraWrapper
from wan.modules import model_2_2
from wan.modules.attention import attention
from wan.modules.causal_camera_model_2_2_prope_infinity import (
    CausalWanModel,
    block_relativistic_rope,
)
from wan.npu_ops import attention as npu_attention

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)

# CPU reference for the CUDA FlashAttention cross-attention entry point only.
model_2_2.flash_attention = attention

torch.npu.set_device(0)
torch.manual_seed(42)
device = torch.device("npu:0")
report = []
with torch.no_grad():
    cpu = (
        CausalWanModel(
            model_type="ti2v",
            local_attn_size=6,
            sink_size=3,
            add_control_adapter=True,
            attn_compress=4,
            **TINY_DIT_CONFIG,
        )
        .eval()
        .bfloat16()
    )
    torch.nn.init.normal_(cpu.head.head.weight, std=0.03)
    npu = copy.deepcopy(cpu).to(device)

    def caches(dev):
        kv = [
            dict(
                k=torch.zeros(1, 24, 4, 32, dtype=torch.bfloat16, device=dev),
                v=torch.zeros(1, 24, 4, 32, dtype=torch.bfloat16, device=dev),
                global_end_index=torch.tensor(0, device=dev),
                local_end_index=torch.tensor(0, device=dev),
            )
            for _ in range(2)
        ]
        cross = [
            dict(
                k=torch.zeros(1, 8, 4, 32, dtype=torch.bfloat16, device=dev),
                v=torch.zeros(1, 8, 4, 32, dtype=torch.bfloat16, device=dev),
                is_init=False,
            )
            for _ in range(2)
        ]
        return kv, cross

    ck, cc = caches("cpu")
    nk, nc = caches(device)
    context = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    for chunk in range(4):
        x = torch.randn(1, 4, 3, 4, 4, dtype=torch.bfloat16)
        t = torch.full((1, 12), 500.0, dtype=torch.bfloat16)
        view = torch.eye(4).repeat(1, 12, 1, 1).bfloat16()
        view[:, :, 0, 3] = torch.linspace(0, 0.1, 12)
        K = torch.eye(3).repeat(1, 12, 1, 1).bfloat16()
        K[:, :, 0, 0] = 0.5
        K[:, :, 1, 1] = 0.9
        K[:, :, :2, 2] = 0.5
        cam = dict(viewmats=view, K=K)
        expected = cpu(
            x, t, context, seq_len=12, y_camera=cam, kv_cache=ck, crossattn_cache=cc, current_start=chunk * 12
        )
        actual = npu(
            x.to(device),
            t.to(device),
            context.to(device),
            seq_len=12,
            y_camera={k: v.to(device) for k, v in cam.items()},
            kv_cache=nk,
            crossattn_cache=nc,
            current_start=chunk * 12,
        ).cpu()
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.045, rtol=0.06)
        for a, b in zip(nk, ck):
            if not (
                int(a["global_end_index"]) == int(b["global_end_index"])
                and int(a["local_end_index"]) == int(b["local_end_index"])
            ):
                raise AssertionError("Validation condition failed")
            torch.testing.assert_close(a["k"].cpu().float(), b["k"].float(), atol=0.05, rtol=0.05)
        report.append(dict(chunk=chunk, max_abs_error=float((actual.float() - expected.float()).abs().max())))
    # Ragged attention uses valid-key lengths and keeps padded queries zero.
    q, k, v = [torch.randn(2, n, 4, 32, dtype=torch.bfloat16) for n in (5, 7, 7)]
    out = npu_attention(q.to(device), k.to(device), v.to(device), torch.tensor([3, 5]), torch.tensor([4, 7])).cpu()
    for b, (nq, nk) in enumerate([(3, 4), (5, 7)]):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[b:b + 1, :nq].float().transpose(1, 2),
            k[b:b + 1, :nk].float().transpose(1, 2),
            v[b:b + 1, :nk].float().transpose(1, 2),
        ).transpose(1, 2)
        torch.testing.assert_close(out[b:b + 1, :nq].float(), ref, atol=0.02, rtol=0.02)
        if not (out[b, nq:].count_nonzero() == 0):
            raise AssertionError("Check failed: out[b, nq:].count_nonzero() == 0")
    scheduler = FlowMatchScheduler()
    owner = SimpleNamespace(scheduler=scheduler)
    flow = torch.randn(3, 4, 4, 4, dtype=torch.bfloat16)
    xt = torch.randn_like(flow)
    ts = torch.tensor([0.0, 250.0, 750.0])
    flow_to_x0 = getattr(WanDiffusionCameraWrapper, "_convert_flow_pred_to_x0")
    ref = flow_to_x0(owner, flow, xt, ts)
    actual = flow_to_x0(owner, flow.to(device), xt.to(device), ts.to(device)).cpu()
    torch.testing.assert_close(actual, ref, atol=0.016, rtol=0.016)
REPORT.info(
    "%s",
    json.dumps(
        dict(
            status="passed",
            tests=[
                "actual two-layer causal backbone",
                "PRoPE camera conditioning",
                "four chunks and rolling KV eviction",
                "variable-length attention",
                "flow-to-x0 conversion",
                "pipeline imports",
            ],
            checks=report,
        ),
        indent=2,
    ),
)
