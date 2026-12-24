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

"""Check Cam native operators and a small real backbone; no pretrained weights."""

# These tests intentionally verify private dispatch/cache contracts.

import copy
import json
import logging
import sys
from unittest.mock import patch

import torch
import torch_npu
from model_fixtures import TINY_DIT_CONFIG
from models import wan_transformer3d as cam
from wan.npu_ops import attention as reference_attention

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def original_norm(x, weight, eps):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def norm_case(dtype, shape):
    layer = cam.WanRMSNorm(shape[-1], eps=1e-6).to("npu", dtype)
    layer.weight.copy_(torch.randn_like(layer.weight) * 0.2 + 1)
    x = torch.randn(*shape, device="npu", dtype=dtype)
    with patch.object(torch_npu, "npu_rms_norm", wraps=torch_npu.npu_rms_norm) as op:
        actual = layer(x)
        if not (op.call_count == 1):
            raise AssertionError("Check failed: op.call_count == 1")
    expected = original_norm(x, layer.weight, layer.eps)
    tolerance = 0.04 if dtype == torch.bfloat16 else 3e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    return {
        "shape": list(shape),
        "dtype": str(dtype),
        "max_abs_error": float((actual.float() - expected.float()).abs().max()),
    }


def norm_checks():
    checks = []
    for dtype in (torch.bfloat16, torch.float32):
        for shape in ((1, 18480, 3072), (2, 17, 128)):
            checks.append(norm_case(dtype, shape))
        tolerance = 0.04 if dtype == torch.bfloat16 else 3e-6
        # Last-axis stride and mixed dtypes exercise the real Cam dispatch.
        layer = cam.WanRMSNorm(128, eps=1e-5).to("npu", dtype)
        x = torch.randn(2, 7, 256, device="npu", dtype=dtype)[..., ::2]
        torch.testing.assert_close(layer(x), original_norm(x, layer.weight, layer.eps), atol=tolerance, rtol=tolerance)
        with patch.object(torch_npu, "npu_rms_norm", side_effect=AssertionError("unexpected fusion")):
            if not (layer(x[:, :0]).shape == x[:, :0].shape):
                raise AssertionError("Check failed: layer(x[:, :0]).shape == x[:, :0].shape")
            if dtype == torch.bfloat16:
                layer.float()
                torch.testing.assert_close(layer(x), original_norm(x, layer.weight, layer.eps), atol=0, rtol=0)
    layer = cam.WanRMSNorm(128).to("npu", torch.float16)
    x = torch.randn(2, 7, 128, device="npu", dtype=torch.float16)
    with patch.object(torch_npu, "npu_rms_norm", side_effect=AssertionError("FP16 fusion")):
        torch.testing.assert_close(layer(x), original_norm(x, layer.weight, layer.eps), atol=0, rtol=0)
    return checks


def fallback_checks():
    for device in ("cpu", "npu"):
        layer = cam.WanRMSNorm(128).to(device)
        x = torch.randn(2, 8, 128, device=device, requires_grad=True)
        with patch.object(torch_npu, "npu_rms_norm", side_effect=AssertionError("gradient/CPU fusion")):
            actual = layer(x)
            expected = original_norm(x, layer.weight, layer.eps)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            a = torch.autograd.grad(actual.sum(), (x, layer.weight), retain_graph=True)
            b = torch.autograd.grad(expected.sum(), (x, layer.weight))
            for left, right in zip(a, b):
                torch.testing.assert_close(left, right, atol=0, rtol=0)


def rope_case(grids, lengths, grid, dtype, freqs, table, padding):
    x = torch.randn(len(grids), int(lengths.max()) + padding, 24, 128, dtype=dtype)
    expected = cam.rope_apply(x, grid, freqs)
    with patch.object(torch_npu, "npu_rotary_mul", wraps=torch_npu.npu_rotary_mul) as op:
        actual = cam.rope_apply(x.npu(), grid.npu(), table).cpu()
        if not (op.call_count == len(grids)):
            raise AssertionError("Check failed: op.call_count == len(grids)")
        if not (all(c.kwargs["rotary_mode"] == "interleave" for c in op.call_args_list)):
            raise AssertionError(
                "Check failed: all((c.kwargs['rotary_mode'] == 'interleave' for c in op.call_args_list))"
            )
        if not (all(v.dtype == torch.float32 for c in op.call_args_list for v in c.args)):
            raise AssertionError(
                "Check failed: all((v.dtype == torch.float32 for c in op.call_args_list for v in c.args))"
            )
    tolerance = 0.008 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    for index, length in enumerate(lengths.tolist()):
        if not (torch.equal(actual[index, length:], x[index, length:])):
            raise AssertionError("Check failed: torch.equal(actual[index, length:], x[index, length:])")
    return {
        "grids": grids,
        "dtype": str(dtype),
        "max_abs_error": float((actual.float() - expected.float()).abs().max()),
    }


def rope_checks():
    freqs = torch.cat([cam.rope_params(1024, 44), cam.rope_params(1024, 42), cam.rope_params(1024, 42)], 1)
    table = torch.view_as_real(freqs).float().npu()
    checks = []
    for grids, padding in (([[21, 22, 40]], 0), ([[3, 2, 5], [2, 2, 5]], 7)):
        grid = torch.tensor(grids)
        lengths = grid.prod(-1)
        for dtype in (torch.bfloat16, torch.float32):
            checks.append(rope_case(grids, lengths, grid, dtype, freqs, table, padding))
    return checks


def backbone_pair():
    cpu = (
        cam.Wan2_2Transformer3DModel(model_type="ti2v", add_control_adapter=True, cam_method="prope", **TINY_DIT_CONFIG)
        .eval()
        .bfloat16()
    )
    torch.nn.init.normal_(cpu.head.head.weight, std=0.03)
    # Exercise camera influence instead of leaving its zero-initialized output silent.
    for block in cpu.blocks:
        torch.nn.init.normal_(block.cam_self_attn.out_proj.weight, std=0.03)
    cpu.time_embedding.float()
    cpu.time_projection.float()
    npu = copy.deepcopy(cpu).npu()
    # CPU LayerNorm requires FP32 affine parameters for the native x.float()
    # expression; these parameters are identity-initialized in this fixture.
    for module in cpu.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.float()
    cpu.head.head.float()  # CPU reference consumes the FP32 timestep modulation.
    return cpu, npu


def check_frequency_cache(npu, cached):
    if cached is None:
        cached = getattr(npu, "_npu_rope_freqs")
    if not (getattr(npu, "_npu_rope_freqs") is cached and cached.dtype == torch.float32):
        raise AssertionError("FP32 frequency cache identity changed")
    if not (npu.freqs.device.type == "cpu" and npu.freqs.is_complex()):
        raise AssertionError("Check failed: npu.freqs.device.type == 'cpu' and npu.freqs.is_complex()")
    if not ("_npu_rope_freqs" not in dict(npu.named_buffers())):
        raise AssertionError("Check failed: '_npu_rope_freqs' not in dict(npu.named_buffers())")
    return cached


def backbone_checks():
    cpu, npu = backbone_pair()
    checks = []
    cached = None
    for batch, per_token in ((1, False), (2, True), (1, True)):
        x = torch.randn(batch, 4, 3, 4, 4, dtype=torch.bfloat16)
        context = torch.randn(batch, 8, 32, dtype=torch.bfloat16)
        t = torch.full((batch, 12) if per_token else (batch,), 500.0, dtype=torch.bfloat16)
        view = torch.eye(4).repeat(batch, 12, 1, 1).bfloat16()
        view[:, :, 0, 3] = torch.linspace(0, 0.1, 12)
        intrinsic = torch.eye(3).repeat(batch, 12, 1, 1).bfloat16()
        intrinsic[:, :, 0, 0] = 0.5
        intrinsic[:, :, 1, 1] = 0.9
        intrinsic[:, :, :2, 2] = 0.5
        camera = {"viewmats": view, "K": intrinsic}
        # Substitute only CPU's CUDA-only attention entry; NPU uses the actual Cam adapter.
        with patch.object(cam, "attention", reference_attention):
            expected = cpu(x, t, context, seq_len=12, y_camera=camera)
        with (
            patch.object(torch_npu, "npu_rms_norm", wraps=torch_npu.npu_rms_norm) as norm,
            patch.object(torch_npu, "npu_rotary_mul", wraps=torch_npu.npu_rotary_mul) as rope,
            patch.object(torch_npu, "npu_fusion_attention", wraps=torch_npu.npu_fusion_attention) as attn,
        ):
            with torch.autocast("npu", dtype=torch.bfloat16):
                actual = npu(
                    x.npu(), t.npu(), context.npu(), seq_len=12, y_camera={k: v.npu() for k, v in camera.items()}
                ).cpu()
            if not (norm.call_count > 0 and rope.call_count > 0 and attn.call_count > 0):
                raise AssertionError("Expected RMSNorm, RoPE and attention fusion calls")
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.045, rtol=0.06)
        cached = check_frequency_cache(npu, cached)
        if not (torch.isfinite(actual).all() and actual.abs().max() > 0):
            raise AssertionError("Check failed: torch.isfinite(actual).all() and actual.abs().max() > 0")
        checks.append(
            {
                "batch": batch,
                "per_token_timestep": per_token,
                "max_abs_error": float((actual.float() - expected.float()).abs().max()),
                "rmsnorm_calls": norm.call_count,
                "rope_calls": rope.call_count,
                "attention_calls": attn.call_count,
                "frequency_cache_reused": True,
            }
        )
    npu.bfloat16()
    if not (getattr(npu, "_npu_rope_freqs") is cached and cached.dtype == torch.float32):
        raise AssertionError("FP32 frequency cache identity changed")
    return checks


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(42)
    with torch.inference_mode():
        norms = norm_checks()
        ropes = rope_checks()
        backbones = backbone_checks()
    fallback_checks()
    REPORT.info(
        "%s",
        json.dumps(
            {
                "status": "passed",
                "rmsnorm": norms,
                "rope": ropes,
                "backbone": backbones,
                "fallbacks": ["CPU", "empty", "mixed dtype", "FP16", "autograd"],
                "full_weight_generation": "not_run",
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
