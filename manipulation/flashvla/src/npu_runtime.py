# Copyright (c) 2026 Ji_Xingyu.
# SPDX-License-Identifier: Apache-2.0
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
"""Explicit Ascend compatibility for unmodified upstream FlashVLA inference.

Baseline and candidates preserve native mixed precision, with HF32 disabled.
"""

import sys
import torch


def initialize():
    import torch_npu  # noqa: F401

    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    from lerobot.utils import device_utils

    if getattr(device_utils, 'flashvla_npu_initialized', False):
        return
    old_available = device_utils.is_torch_device_available
    old_amp = device_utils.is_amp_available
    old_dtype = device_utils.get_safe_dtype

    def available(device):
        if str(device).split(':')[0] == 'npu':
            index = torch.device(device).index
            return torch.npu.is_available() and (index is None or index < torch.npu.device_count())
        return old_available(device)

    def amp(device):
        return True if str(device).split(':')[0] == 'npu' else old_amp(device)

    def safe_dtype(dtype, device):
        if str(device).split(':')[0] == 'npu' and dtype == torch.float64:
            return torch.float32
        return old_dtype(dtype, device)

    device_utils.is_torch_device_available = available
    device_utils.is_amp_available = amp
    device_utils.get_safe_dtype = safe_dtype
    for name in ['lerobot.configs.policies']:
        module = sys.modules.get(name)
        if module is not None:
            module.is_torch_device_available = available
            module.is_amp_available = amp
    import flashvla.policies.pi05.utils as utils

    previous = utils.get_safe_dtype

    def model_dtype(dtype, device):
        if str(device).split(':')[0] == 'npu' and dtype == torch.float64:
            return torch.float32
        return previous(dtype, device)

    utils.get_safe_dtype = model_dtype
    device_utils.flashvla_npu_initialized = True
