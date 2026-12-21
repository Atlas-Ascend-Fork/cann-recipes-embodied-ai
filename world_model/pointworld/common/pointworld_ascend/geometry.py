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

"""Geometry metadata belongs to the current Point, never a global cache."""

import torch

from .config import current_options


def grid_bounds(point):
    """Reuse the three bounds needed by serialization and sparse setup."""
    if current_options().attention_preparation and "_ascend_bounds" in point:
        return point["_ascend_bounds"]
    # Ascend baseline: FP32 max is the public PTv3 reduction policy. Grid
    # coordinates are bounded by 16 bits, so this conversion is exact.
    bounds = tuple(point.grid_coord.float().amax(0).int().cpu().tolist())
    if current_options().attention_preparation:
        point["_ascend_bounds"] = bounds
    return bounds


def coordinate_min(coord):
    # PointWorld optimization: only the values are used, so do not compute an
    # unused argmin array. Keep the original path when preparing the baseline.
    return coord.amin(0) if current_options().attention_preparation else coord.min(0)[0]


def row_batch_ids(batch_size, points, device):
    if current_options().attention_preparation:
        return torch.arange(batch_size, device=device).view(-1, 1).expand(-1, points).reshape(-1)
    return torch.arange(batch_size, device=device).repeat_interleave(points)
