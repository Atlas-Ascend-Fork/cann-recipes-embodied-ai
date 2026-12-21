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

"""Use the public Ascend Hilbert kernel and PointWorld's Morton lookup table."""

SPATIAL_DIMENSIONS = 3  # Encode x, y and z, each with `depth` bits.
MIN_DEPTH = 1
MAX_DEPTH = 16  # The released Morton LUT supports at most 16 bits per axis.


def encode_npu(grid, batch, depth, order):
    if (
        order not in {"z", "z-trans", "hilbert", "hilbert-trans"}
        or not MIN_DEPTH <= depth <= MAX_DEPTH
    ):
        raise ValueError("Unsupported serialization order or depth")
    transposed = order.endswith("-trans")
    if order.startswith("hilbert"):
        from ptv3.serialization.ascend_hilbert import triton_encode_hilbert

        code = triton_encode_hilbert(grid, depth, transposed)
    else:
        # Ascend baseline: retain the Pointcept/O-CNN Morton LUT path.
        from ptv3.serialization.z_order import xyz2key

        coords = grid[:, [1, 0, 2]] if transposed else grid
        x, y, z = coords.long().unbind(-1)
        code = xyz2key(x, y, z, b=None, depth=depth)
    # Place the batch prefix above all interleaved coordinate bits.
    return code if batch is None else (batch.long() << (SPATIAL_DIMENSIONS * depth)) | code
