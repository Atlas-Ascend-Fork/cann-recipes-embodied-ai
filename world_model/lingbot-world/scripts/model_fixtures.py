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

"""Shared reduced-width model configurations and synthetic inputs for validation."""

import torch


def make_animate(**options):
    from wan.modules.animate.model_animate import WanAnimateModel

    config = dict(in_dim=16, dim=128, ffn_dim=256, freq_dim=32, text_dim=64, text_len=8, num_heads=4, num_layers=5)
    config.update(options)
    return WanAnimateModel(**config)


def animate_inputs():
    args = (
        [torch.randn(16, 3, 4, 4, device="npu")],
        torch.tensor([100.0], device="npu"),
        torch.randn(1, 257, 1280, device="npu"),
        [torch.randn(5, 64, device="npu")],
    )
    kwargs = dict(
        seq_len=12,
        pose_latents=torch.randn(1, 16, 2, 4, 4, device="npu"),
        face_pixel_values=torch.randn(1, 3, 5, 512, 512, device="npu"),
    )
    return args, kwargs


def run_animate(forward, model=None):
    args, kwargs = animate_inputs()
    if model is None:
        return forward(*args, **kwargs)
    return forward(model, *args, **kwargs)


def make_s2v(**options):
    from wan.modules.s2v.model_s2v import WanModel_S2V

    config = dict(
        cond_dim=4,
        audio_dim=128,
        audio_inject_layers=[0],
        enable_motioner=False,
        dim=128,
        ffn_dim=256,
        freq_dim=32,
        text_dim=64,
        text_len=8,
        num_heads=4,
        num_layers=2,
    )
    config.update(options)
    return WanModel_S2V(**config)


def s2v_inputs():
    args = (
        [torch.randn(16, 2, 4, 4, device="npu")],
        torch.tensor([100.0], device="npu"),
        [torch.randn(5, 64, device="npu")],
    )
    kwargs = dict(
        seq_len=16,
        ref_latents=[torch.randn(16, 1, 4, 4, device="npu")],
        motion_latents=[torch.randn(16, 1, 4, 4, device="npu")],
        cond_states=[torch.randn(4, 2, 4, 4, device="npu")],
        audio_input=torch.randn(1, 25, 128, 9, device="npu"),
        motion_frames=[1, 1],
    )
    return args, kwargs


def run_s2v(forward, model=None):
    args, kwargs = s2v_inputs()
    if model is None:
        return forward(*args, **kwargs)
    return forward(model, *args, **kwargs)
