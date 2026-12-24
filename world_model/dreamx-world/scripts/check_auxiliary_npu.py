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

"""Validate upstream direct VAE and device utility entrypoints on NPU."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from utils import memory, utils
from utils.misc import set_seed
from wan.modules.vae_2_2 import Wan2_2_VAE
from wan.npu_backend.precision import (
    cat_complex_frequencies,
    index_complex_frequencies,
    to_fp64,
)

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--vae-path", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(42)
with torch.no_grad():
    real = torch.randn(4, 3, 2, device="npu")
    wide = to_fp64(real)
    if not (wide.dtype == torch.float64):
        raise AssertionError("Check failed: wide.dtype == torch.float64")
    torch.testing.assert_close(wide.cpu(), real.cpu().double(), atol=0, rtol=0)
    complex_value = torch.view_as_complex(wide)
    for axis in (0, 1, -1):
        actual = cat_complex_frequencies([complex_value, complex_value], dim=axis)
        expected = torch.cat([complex_value.cpu(), complex_value.cpu()], dim=axis)
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    indices = torch.tensor([3, 0, 2], device="npu")
    torch.testing.assert_close(
        index_complex_frequencies(complex_value, indices).cpu(), complex_value.cpu()[indices.cpu()], atol=0, rtol=0
    )
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.SiLU())
    pixels_small = torch.randn(2, 8, device="npu")
    expected = torch.nn.functional.silu(
        torch.nn.functional.linear(pixels_small, model[0].weight.npu(), model[0].bias.npu())
    )
    memory.DynamicSwapInstaller.install_model(model, device=memory.gpu)
    torch.testing.assert_close(model(pixels_small), expected)
    memory.DynamicSwapInstaller.uninstall_model(model)
    if not (model[0].weight.device.type == "cpu"):
        raise AssertionError("Check failed: model[0].weight.device.type == 'cpu'")
    if not (memory.get_cuda_free_memory_gb() > 0):
        raise AssertionError("Check failed: memory.get_cuda_free_memory_gb() > 0")
    memory.move_model_to_device_with_memory_preservation(model, memory.gpu)
    if not (model[0].weight.device.type == "npu"):
        raise AssertionError("Check failed: model[0].weight.device.type == 'npu'")
    memory.offload_model_from_device_for_memory_preservation(model, memory.gpu, preserved_memory_gb=1e9)
    if not (model[0].weight.device.type == "cpu"):
        raise AssertionError("Check failed: model[0].weight.device.type == 'cpu'")
    memory.load_model_as_complete(model, memory.gpu)
    memory.unload_complete_models()
    if not (not memory.gpu_complete_modules and model[0].weight.device.type == "cpu"):
        raise AssertionError("Check failed: not memory.gpu_complete_modules and model[0].weight.device.type == 'cpu'")
    set_seed(42)
    random_first = torch.randn(8, device="npu")
    set_seed(42)
    if not (torch.equal(random_first, torch.randn(8, device="npu"))):
        raise AssertionError("Check failed: torch.equal(random_first, torch.randn(8, device='npu'))")
    import inference_ar_forcing as ar
    import inference_dreamx5b as cam

    with patch.object(ar, "parse_args", return_value=None), patch.dict(os.environ, WORLD_SIZE="2"):
        try:
            ar.main()
        except NotImplementedError:
            pass
        else:
            raise AssertionError("AR multiprocess launch was accepted")
    for method, mode in [
        ("plucker", None),
        ("prope", "model_full_load_and_qfloat8"),
        ("prope", "model_cpu_offload_and_qfloat8"),
    ]:
        try:
            cam.setup_models(SimpleNamespace(cam_method=method, GPU_memory_mode=mode))
        except NotImplementedError:
            pass
        else:
            raise AssertionError("Unsupported Cam mode was accepted")
    vae = Wan2_2_VAE(vae_pth=args.vae_path, dtype=torch.bfloat16)
    if not (torch.device(vae.device).type == "npu"):
        raise AssertionError("Check failed: torch.device(vae.device).type == 'npu'")
    pixels = torch.randn(3, 1, 64, 128, device="npu")
    latent = vae.encode([pixels])[0]
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        expected = vae.model.encode(pixels.unsqueeze(0), vae.scale).float().squeeze(0)
    torch.testing.assert_close(latent, expected, atol=0, rtol=0)
    video = vae.decode([latent])[0]
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        expected = vae.model.decode(latent.unsqueeze(0), vae.scale).float().clamp(-1, 1).squeeze(0)
    torch.testing.assert_close(video, expected, atol=0, rtol=0)
    if not (tuple(video.shape) == (3, 1, 64, 128) and torch.isfinite(video).all()):
        raise AssertionError("Check failed: tuple(video.shape) == (3, 1, 64, 128) and torch.isfinite(video).all()")
    if not (utils.get_autocast_dtype() == torch.bfloat16):
        raise AssertionError("Check failed: utils.get_autocast_dtype() == torch.bfloat16")
    # Excel is an upstream optional reporting dependency, not an inference dependency.
    with (
        patch.object(utils, "_write_to_excel") as write,
        patch.object(torch.npu, "synchronize", wraps=torch.npu.synchronize) as sync,
    ):
        decorated = utils.timer_record("npu_check")(lambda x: x + 1)
        actual = decorated(torch.ones(4, device="npu"))
        if not (sync.call_count == 2 and write.call_count == 1):
            raise AssertionError("Check failed: sync.call_count == 2 and write.call_count == 1")
        torch.testing.assert_close(actual, torch.full_like(actual, 2))
result = {
    "status": "passed",
    "direct_vae_device": str(vae.device),
    "runtime_checks": [
        "FP64 widening and complex concat/index",
        "dynamic parameter swap",
        "memory query and model move/offload",
        "seed reproducibility",
        "AR multiprocess and Cam Plucker/FP8 rejection before loading",
    ],
    "encode_decode_max_abs": 0.0,
    "decoded_shape": list(video.shape),
    "autocast_dtype": "bfloat16",
    "timer_syncs": 2,
    "scope": "Full VAE weights; Excel writer mocked, not validated",
}
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2))
REPORT.info("%s", json.dumps(result, indent=2))
