# Copyright (c) 2026 LeeSeunghun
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

"""Preserve finiteness checks while reducing device-to-host decisions."""

import torch


def assert_finite_inputs(data):
    floating = [
        (name, value)
        for name, value in data.items()
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex())
    ]
    if not floating:
        return
    if len({value.device for _, value in floating}) == 1:
        flags = torch.stack([torch.isfinite(value).all() for _, value in floating])
        if bool(flags.all()):
            return
    # Only a failing or mixed-device request needs individual synchronization.
    # Retain the offending input name instead of weakening validation.
    for name, value in floating:
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite values")
