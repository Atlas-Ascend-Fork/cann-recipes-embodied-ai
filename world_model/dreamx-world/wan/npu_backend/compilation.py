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

"""Compile Cam DiT blocks while preserving camera projection precision."""

import torch


def compile_transformer(model):
    import torchair

    backend = torchair.get_npu_backend()
    for index, block in enumerate(model.blocks):
        if hasattr(block, "cam_self_attn"):
            # On the validated stack, compiling PRoPE changes the projection
            # result beyond tolerance. Keep this branch eager, including its
            # sequence-parallel implementation when enabled by the caller.
            block.cam_self_attn.forward = torch.compiler.disable(block.cam_self_attn.forward)
        model.blocks[index] = torch.compile(block, backend=backend)
