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

"""Shared dimensions for reduced, two-layer DiT regression fixtures."""

TINY_DIT_CONFIG = {
    "in_dim": 4,
    "out_dim": 4,
    "dim": 128,
    "ffn_dim": 256,
    "freq_dim": 32,
    "text_dim": 32,
    "text_len": 8,
    "num_heads": 4,
    "num_layers": 2,
}


def camera_model_fixture(model_type):
    """Build a BF16 camera model with nonzero output and control branches."""
    import torch

    model = (
        model_type(
            model_type="ti2v", window_size=[-1, -1], add_control_adapter=True, cam_method="prope", **TINY_DIT_CONFIG
        )
        .eval()
        .bfloat16()
    )
    torch.nn.init.normal_(model.head.head.weight, std=0.03)
    for block in model.blocks:
        torch.nn.init.normal_(block.cam_self_attn.out_proj.weight, std=0.03)
    return model
