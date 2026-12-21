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

"""Lexicographic PointWorld pooling over public Ascend scatter operators.

Ascend baseline: one-dimensional CPU unique, exact-range FP32 sorting, and
reuse of sorted group IDs. PointWorld compatibility: M2 groups [batch,x,y,z]
must remain lexicographic; substituting Morton keys changes the model.
"""

import torch


class _PublicMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, ids):
        import mx_driving

        output, argmax = mx_driving.scatter_max(src, ids)
        ctx.save_for_backward(argmax)
        ctx.rows = src.shape[0]
        return output

    @staticmethod
    def backward(ctx, gradient):
        (argmax,) = ctx.saved_tensors
        # PointWorld compatibility: the tested SDK backward needs this
        # row/channel routing repair. Keep the public forward and tie winners.
        # Its missing-winner sentinel is N; discard the extra row after scatter.
        result = gradient.new_zeros((ctx.rows + 1, gradient.shape[1]))
        result.scatter_(0, argmax.long(), gradient)
        return result[: ctx.rows], None


def contiguous_gradient(gradient):
    # Reductions can send zero-stride gradients to the SDK's backward.
    return gradient.contiguous()


def exact_sort_keys(keys, bits):
    """The public FP32 sort is exact only when every integer fits in 24 bits."""
    return torch.argsort(keys.float() if bits <= 24 else keys)


def inverse_permutation(order):
    if order.ndim != 2 or order.dtype != torch.int64:
        raise ValueError("Expected an int64 [orders, points] permutation")
    return torch.zeros_like(order).scatter_(
        1,
        order,
        torch.arange(order.shape[1], device=order.device).expand_as(order),
    )


def packed_keys(grid, batch, depth):
    """Pack [batch,x,y,z] into signed int64 without changing its sort order."""
    if not 1 <= depth <= 16:
        raise ValueError("Pooling depth must be in [1, 16]")
    x, y, z = grid.to(torch.int64).unbind(-1)
    return (((batch.to(torch.int64) << depth) | x) << depth | y) << depth | z


def grid_unique(grid, batch, depth):
    if grid.ndim != 2 or grid.shape[1] != 3 or batch.shape != grid.shape[:1]:
        raise ValueError("Expected grid [N,3] and batch [N]")
    if not 1 <= depth <= 16:
        raise ValueError("Pooling depth must be in [1, 16]")
    if grid.dtype not in (torch.int32, torch.int64) or batch.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("Pooling coordinates and batch IDs must be integers")
    keys = packed_keys(grid.cpu(), batch.cpu(), depth)
    unique, cluster, counts = torch.unique(
        keys, sorted=True, return_inverse=True, return_counts=True
    )
    mask = (1 << depth) - 1
    xyz = torch.stack(
        ((unique >> (2 * depth)) & mask, (unique >> depth) & mask, unique & mask), dim=1
    )
    return xyz.to(grid.device), cluster.to(grid.device), counts.to(grid.device)


def segment_csr(src, ptr, reduce="max", ids=None):
    """Preserve the FP32 sparse/pooling boundary under BF16 model autocast."""
    if src.device.type != "npu":
        from torch_scatter import segment_csr as native

        return native(src, ptr, reduce=reduce)
    import mx_driving

    groups = ptr.numel() - 1
    if ids is None:
        ids = torch.repeat_interleave(
            torch.arange(groups, device=src.device, dtype=torch.int32),
            ptr[1:] - ptr[:-1],
            output_size=src.shape[0],
        )
    x = src.float().contiguous()
    ids = ids.to(torch.int32).contiguous()
    if reduce == "max":
        output = _PublicMax.apply(x, ids)
    elif reduce == "mean":
        output = mx_driving.scatter_mean(x, ids)
        if output.requires_grad:
            output.register_hook(contiguous_gradient)
    elif reduce == "sum":
        output = mx_driving.scatter_add(x, ids)
    else:
        raise NotImplementedError(f"Unsupported PointWorld reduction: {reduce}")
    return output.to(src.dtype)
