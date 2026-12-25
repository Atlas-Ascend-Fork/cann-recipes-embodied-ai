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
"""Exercise native pipeline control flow with tiny DiTs and explicit encoder fixtures.

The fixtures replace T5/VAE only; this is not full-weight/video quality validation.
"""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from PIL import Image
from reporting import require, result_logger
from wan.image2video import WanI2V
from wan.image2video_fast import WanI2VFast
from wan.modules.model import WanModel
from wan.modules.model_fast import WanModelFast
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan.utils.wasd_ijkl_to_c2ws import action_string_to_wasd_ijkl

REPORT = result_logger(__name__)

# Fixture geometry: the smallest sizes that still exercise the native control
# flow, not model-meaningful values. The latent shapes below are derived from
# them with the configured vae_stride (4, 8, 8), so a change here stays
# consistent with the expected output shapes.
IMAGE_SIZE = 32
MAX_AREA = IMAGE_SIZE * IMAGE_SIZE
FRAME_NUM = 9
CHUNK_SIZE = 3
TEMPORAL_STRIDE, SPATIAL_STRIDE = 4, 8
LATENT_CHANNELS = 16
LATENT_FRAMES = (FRAME_NUM - 1) // TEMPORAL_STRIDE + 1
LATENT_SIZE = IMAGE_SIZE // SPATIAL_STRIDE
BASE_OUTPUT_SHAPE = (LATENT_CHANNELS, LATENT_FRAMES, LATENT_SIZE, LATENT_SIZE)
UI_OUTPUT_SHAPE = (3, FRAME_NUM, IMAGE_SIZE, IMAGE_SIZE)
# Sampling settings shared by the cases below.
SAMPLING_STEPS = 4
GUIDE_SCALE = (2.0, 3.0)
TEXT_SEQ_LEN = 16
SEED = 42
ACTION_STRING = "w-3,ij-2,none-4"
# Classifier-free guidance runs a conditional and an unconditional forward per
# step, and the prompt pair is encoded once each.
CFG_PASSES = 2
BASE_EXPERT_FORWARDS = SAMPLING_STEPS * CFG_PASSES
BASE_TEXT_ENCODER_CALLS = 2


class TextFixture:
    def __init__(self):
        self.model = torch.nn.Identity()
        self.calls = []

    def __call__(self, prompts, device):
        self.calls.append((tuple(prompts), str(device)))
        return [
            torch.full(
                (8, 4096),
                -0.01 if p == "negative" else 0.01,
                dtype=torch.bfloat16,
                device=device,
            )
            for p in prompts
        ]


class VAEFixture:
    @staticmethod
    def encode(videos):
        return [
            torch.zeros(
                LATENT_CHANNELS,
                (v.shape[1] - 1) // TEMPORAL_STRIDE + 1,
                v.shape[2] // SPATIAL_STRIDE,
                v.shape[3] // SPATIAL_STRIDE,
                device=v.device,
            )
            for v in videos
        ]

    @staticmethod
    def decode(latents):
        # Expose denoised latents for deterministic controller comparisons.
        return [z.clone() for z in latents]


def make_pipe(fast=False, control="cam", t5_cpu=False):
    device = torch.device("npu:0")
    torch.manual_seed(SEED)
    cfg = SimpleNamespace(
        vae_stride=(TEMPORAL_STRIDE, SPATIAL_STRIDE, SPATIAL_STRIDE),
        patch_size=(1, 2, 2),
        dim=128,
        num_heads=4,
        num_layers=2,
    )
    pipe = (WanI2VFast if fast else WanI2V).__new__(WanI2VFast if fast else WanI2V)
    pipe.device, pipe.config = device, cfg
    pipe.rank, pipe.sp_size = 0, 1
    pipe.t5_cpu, pipe.init_on_cpu = t5_cpu, False
    pipe.num_train_timesteps, pipe.boundary = 1000, 0.5
    pipe.param_dtype, pipe.pipe_dtype = torch.bfloat16, torch.bfloat16
    pipe.vae_stride, pipe.patch_size = cfg.vae_stride, cfg.patch_size
    pipe.control_type, pipe.sample_neg_prompt = control, "negative"
    pipe.text_encoder, pipe.vae = TextFixture(), VAEFixture()
    kwargs = dict(
        model_type="i2v",
        control_type=control,
        text_len=TEXT_SEQ_LEN,
        in_dim=36,
        dim=128,
        ffn_dim=256,
        freq_dim=32,
        text_dim=4096,
        out_dim=LATENT_CHANNELS,
        num_heads=4,
        num_layers=2,
    )

    def model(cls):
        m = cls(**kwargs).eval().bfloat16()
        with torch.no_grad():
            m.head.head.weight.normal_(std=0.005)
        return m.to(device)

    if fast:
        pipe.model = model(WanModelFast)
        pipe.local_attn_size, pipe.sink_size = -1, 0
        pipe._t5_cache, pipe._cross_attn_initialized = {}, False
        pipe.scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    else:
        pipe.low_noise_model, pipe.high_noise_model = model(WanModel), model(WanModel)
    return pipe


def camera_files(path):
    # One pose per generated frame, translating along x so the trajectory is not
    # degenerate. ACTION_STRING's step counts also have to sum to FRAME_NUM.
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], FRAME_NUM, axis=0)
    poses[:, 0, 3] = np.arange(FRAME_NUM) * 0.01
    np.save(path / "poses.npy", poses)
    np.save(path / "intrinsics.npy", np.array([[500, 500, 416, 240]], dtype=np.float32))
    wasd, ijkl, _ = action_string_to_wasd_ijkl(ACTION_STRING)
    np.save(path / "wasd_action.npy", wasd)
    np.save(path / "ijkl_action.npy", ijkl)
    np.save(path / "action.npy", wasd)


def record_expert_call(calls, name):
    def hook(module, args):
        calls.append(name)

    return hook


def check_base(image, directory):
    reports = []
    for solver, offload, t5_cpu, mode in [
        ("unipc", False, False, "pose"),
        ("unipc", True, True, "string"),
        ("dpm++", False, True, "files"),
        ("dpm++", True, False, "none"),
        ("unipc", False, False, "act"),
    ]:
        check_base_case(image, directory, solver, offload, t5_cpu, mode, reports)
    return reports


def check_fast_warm_reload(pipe, image, directory, common, prewarm):
    """Cold, prewarmed, offloaded and reloaded runs must agree bitwise."""
    initial = pipe.generate("positive", image, action_path=str(directory), offload_model=False, **common)
    pipe.prewarm(image, **prewarm)
    require(getattr(pipe, "_warmed"), "Pipeline prewarm state was not retained")
    pipe.prewarm(image, **prewarm)
    warmed = pipe.generate("positive", image, action_path=str(directory), offload_model=True, **common)
    torch.testing.assert_close(warmed, initial, rtol=0, atol=0)
    model_device = next(pipe.model.parameters()).device
    require(
        model_device.type == "cpu",
        "offload_model=True did not move the DiT back to the host",
        model_device=str(model_device),
    )
    reloaded = pipe.generate("positive", image, action_path=str(directory), offload_model=False, **common)
    torch.testing.assert_close(reloaded, initial, rtol=0, atol=0)
    require(
        len(pipe.text_encoder.calls) == 1,
        "The cached prompt embedding was recomputed instead of reused",
        expected_calls=1,
        actual_calls=len(pipe.text_encoder.calls),
        prompts=[prompt for prompt, _ in pipe.text_encoder.calls],
    )
    return initial


def check_fast_cpu_text_branch(pipe, image, initial, common):
    """After clearing the cache, the no-camera run encodes the prompt on the host."""
    pipe.clear_text_cache()
    pipe.t5_cpu = True
    no_camera = pipe.generate("positive", image, action_path=None, offload_model=True, **common)
    finite = torch.isfinite(no_camera)
    require(
        finite.all() and no_camera.shape == initial.shape,
        "Generation without camera conditioning changed shape or produced non-finite values",
        actual_shape=tuple(no_camera.shape),
        expected_shape=tuple(initial.shape),
        non_finite_elements=int((~finite).sum()),
    )
    require(
        pipe.text_encoder.calls[-1][1] == "cpu",
        "t5_cpu=True did not encode the prompt on the host",
        encode_device=pipe.text_encoder.calls[-1][1],
    )


def check_fast(image, directory):
    pipe = make_pipe(fast=True)
    common = dict(
        max_area=MAX_AREA,
        frame_num=FRAME_NUM,
        chunk_size=CHUNK_SIZE,
        shift=1.0,
        seed=SEED,
        max_sequence_length=TEXT_SEQ_LEN,
    )
    prewarm = dict(
        max_area=MAX_AREA,
        frame_num=FRAME_NUM,
        chunk_size=CHUNK_SIZE,
        text_seq_len=TEXT_SEQ_LEN,
    )
    with torch.no_grad():
        initial = check_fast_warm_reload(pipe, image, directory, common, prewarm)
        check_fast_cpu_text_branch(pipe, image, initial, common)
    return {
        "prewarm_idempotent": True,
        "cold_warm_offload_reload_equal": True,
        "text_cache_reuse_and_clear": True,
        "no_camera_condition": True,
        "cpu_text_branch": True,
        "full_weight_generation": False,
    }


def verify_ui_output(pipe, image, directory, control, act2cam):
    """The vis_ui path must decode to RGB frames without changing the geometry."""
    with torch.no_grad():
        video = pipe.generate(
            "positive",
            image,
            action_path=str(directory),
            allow_act2cam=act2cam,
            vis_ui=True,
            max_area=MAX_AREA,
            frame_num=FRAME_NUM,
            shift=1.0,
            sampling_steps=SAMPLING_STEPS,
            guide_scale=GUIDE_SCALE,
            seed=SEED,
            offload_model=False,
        )
    finite = torch.isfinite(video)
    require(
        video.shape == UI_OUTPUT_SHAPE,
        "The vis_ui path changed the decoded frame geometry",
        control=control,
        act2cam=act2cam,
        actual_shape=tuple(video.shape),
        expected_shape=UI_OUTPUT_SHAPE,
    )
    require(
        finite.all(),
        "The vis_ui path produced non-finite frames",
        control=control,
        act2cam=act2cam,
        non_finite_elements=int((~finite).sum()),
    )


def check_base_ui(image, directory):
    class RGBFixture(VAEFixture):
        @staticmethod
        def decode(latents):
            return [
                torch.zeros(
                    3,
                    (z.shape[1] - 1) * TEMPORAL_STRIDE + 1,
                    z.shape[2] * SPATIAL_STRIDE,
                    z.shape[3] * SPATIAL_STRIDE,
                    device=z.device,
                )
                for z in latents
            ]

    modes = [("cam", False), ("cam", True), ("act", False)]
    for control, act2cam in modes:
        pipe = make_pipe(control=control)
        pipe.vae = RGBFixture()
        verify_ui_output(pipe, image, directory, control, act2cam)
        del pipe
        torch.npu.empty_cache()
    return {
        "modes": ["cam", "act2cam", "act"],
        "frames": FRAME_NUM,
        "ui_preserves_decoded_frame_count": True,
        "vae": "RGB fixture",
    }


def check_base_case(image, directory, solver, offload, t5_cpu, mode, reports):
    pipe = make_pipe(control="act" if mode == "act" else "cam", t5_cpu=t5_cpu)
    calls = []
    handles = []
    for name in ("low_noise_model", "high_noise_model"):
        handles.append(getattr(pipe, name).register_forward_pre_hook(record_expert_call(calls, name)))
    try:
        output = pipe.generate(
            "positive",
            image,
            action_path=None if mode == "none" else str(directory),
            allow_act2cam=mode in ("string", "files"),
            action_string=ACTION_STRING if mode == "string" else None,
            vis_ui=False,
            max_area=MAX_AREA,
            frame_num=FRAME_NUM,
            shift=1.0,
            sample_solver=solver,
            sampling_steps=SAMPLING_STEPS,
            guide_scale=GUIDE_SCALE,
            seed=SEED,
            offload_model=offload,
        )
        verify_base_output(pipe, output, calls, t5_cpu, offload)
        reports.append(
            {
                "solver": solver,
                "offload": offload,
                "t5_cpu": t5_cpu,
                "conditioning": mode,
                "cfg_forwards": len(calls),
                "finite": True,
            }
        )
    finally:
        for h in handles:
            h.remove()
    del pipe
    torch.npu.empty_cache()


def verify_base_output(pipe, output, calls, t5_cpu, offload):
    finite = torch.isfinite(output)
    require(
        output.shape == BASE_OUTPUT_SHAPE,
        "Decoded latents do not have the shape the fixture geometry implies",
        actual_shape=tuple(output.shape),
        expected_shape=BASE_OUTPUT_SHAPE,
    )
    require(finite.all(), "Decoded latents contain non-finite values", non_finite_elements=int((~finite).sum()))
    require(
        len(calls) == BASE_EXPERT_FORWARDS and set(calls) == {"low_noise_model", "high_noise_model"},
        "The expert schedule does not match one CFG pair per sampling step across both experts",
        expected_forwards=BASE_EXPERT_FORWARDS,
        actual_forwards=len(calls),
        experts_called=sorted(set(calls)),
    )
    require(
        len(pipe.text_encoder.calls) == BASE_TEXT_ENCODER_CALLS,
        "The prompt pair was not encoded exactly once each",
        expected_calls=BASE_TEXT_ENCODER_CALLS,
        actual_calls=len(pipe.text_encoder.calls),
        prompts=[prompt for prompt, _ in pipe.text_encoder.calls],
    )
    if t5_cpu:
        devices = sorted({device for _, device in pipe.text_encoder.calls})
        require(devices == ["cpu"], "t5_cpu=True did not keep prompt encoding on the host", encode_devices=devices)
    if offload:
        for name in ("low_noise_model", "high_noise_model"):
            device = next(getattr(pipe, name).parameters()).device
            require(
                device.type == "cpu",
                "offload_model=True left an expert on the device",
                expert=name,
                expert_device=str(device),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (120, 80, 40))
    with tempfile.TemporaryDirectory(prefix="lingbot-control-test-") as tmp:
        directory = Path(tmp)
        camera_files(directory)
        result = {
            "status": "passed",
            "base": check_base(image, directory),
            "fast": check_fast(image, directory),
            "base_ui": check_base_ui(image, directory),
            "scope": "Native controller and tiny DiTs; T5/VAE are fixtures, not full model acceptance",
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.info("%s", json.dumps(result))


if __name__ == "__main__":
    main()
