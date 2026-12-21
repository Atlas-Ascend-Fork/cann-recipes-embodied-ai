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

"""Project a small image grid before sampling features at many scene points."""

import torch
import torch.nn.functional as F


def sample_projected(patch_grid, grid, valid, scene_exists, projection, batch, cameras):
    """Sample projected tokens and average over the cameras that see each point."""
    projected = projection(patch_grid)
    sampled = (
        F.grid_sample(
            projected.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        .squeeze(-1)
        .permute(0, 2, 1)
    )
    points = grid.shape[1]
    valid_flat = valid.reshape(batch * cameras, points)
    summed = (sampled * valid_flat.unsqueeze(-1)).reshape(batch, cameras, points, -1).sum(1)
    counts = valid.sum(1).unsqueeze(-1)
    features = summed / counts.clamp(min=1)
    if projection.bias is not None:
        # An unseen point has zero features before projection, so it gets the bias.
        features = torch.where(counts > 0, features, projection.bias.to(projected.dtype))
    return features.to(projected.dtype).masked_fill(~scene_exists.unsqueeze(-1), 0.0)
