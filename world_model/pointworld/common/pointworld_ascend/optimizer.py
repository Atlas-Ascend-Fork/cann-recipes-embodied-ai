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

"""Retain public NpuFusedAdamW storage, with guarded PointWorld fast paths.

Ascend baseline: NpuFusedAdamW already combines parameters and gradients. That
public optimization is not attributed to this example. Additional changes use
a fused FP32 AdamW update and a vector-norm clipping expression on the validated
TorchNPU implementation. Other versions/settings retain the public methods.
"""

import hashlib
import inspect
import textwrap
import warnings

import torch
from torch.optim.adamw import adamw

_CLIP_SOURCE = "1858351a1de30f1b54dc174b8bfb50a7881aa8e8d772214a8c628d437ad4e8ac"
_STEP_SOURCE = "d920630a9d040a66abd189de15b040c98be349aa67133c8d49209b61e997032d"
_STATE_SOURCE = "c0aa2f5dc57f454aa11bf5da295df8c4da384ed88c3c578a82ddbe784c183a38"


def _source_reason(optimizer_class, method_name, expected):
    method = getattr(optimizer_class, method_name, None)
    if not callable(method):
        return f"{method_name} is unavailable"
    try:
        source = textwrap.dedent(inspect.getsource(method))
    except (OSError, TypeError):
        return f"{method_name} source cannot be verified"
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        return f"{method_name} differs from the validated implementation"
    return None


def _clip_l2(grads, masks, max_norm):
    """Count only true parameter elements; keep combined-buffer padding masks."""
    norms = [
        torch.linalg.vector_norm(grad.float() * mask, ord=2).square()
        for grad, mask in zip(grads, masks)
        if grad is not None
    ]
    total = torch.stack(norms).sum().sqrt()
    coefficient = float(max_norm) / (total + 1e-6)
    # Match the installed public NaN branch: NaN < 1 is false, so no scaling.
    coefficient = torch.where(coefficient < 1, coefficient, 1.0)
    for grad in grads:
        if grad is not None:
            grad.mul_(coefficient)
    return total


def _supports_fused_step(group, combined):
    if group["amsgrad"] or group.get("maximize", False) or group.get("differentiable", False):
        return False
    return all(
        parameter is None
        or (
            parameter.device.type == "npu"
            and parameter.dtype == torch.float32
            and torch.npu.get_device_name(parameter.device).startswith("Ascend910B")
        )
        for parameter in combined
    )


def _supports_vector_norm_clip(grads, masks, norm_type):
    if float(norm_type) != 2.0 or not grads or len(grads) != len(masks):
        return False
    return any(grad is not None for grad in grads)


def make_optimizer(model, learning_rate, weight_decay, optimized=True):
    import torch_npu
    from torch_npu.optim import NpuFusedAdamW

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    clip_reason = _source_reason(NpuFusedAdamW, "_clip_grad_norm_fused_", _CLIP_SOURCE)
    step_reason = _source_reason(NpuFusedAdamW, "_group_step", _STEP_SOURCE) or _source_reason(
        NpuFusedAdamW, "_combine_group_param_states", _STATE_SOURCE
    )
    if not getattr(torch_npu, "__version__", "").startswith("2.7.1"):
        step_reason = step_reason or "fused AdamW is validated on TorchNPU 2.7.1"
    if torch.__version__.partition("+")[0] != "2.7.1":
        step_reason = step_reason or "fused AdamW is validated on PyTorch 2.7.1"
    validated_clip = optimized and clip_reason is None
    validated_step = optimized and step_reason is None
    status = {
        "requested_profile": "optimized" if optimized else "public",
        "validated_clip_source": validated_clip,
        "validated_step_source": validated_step,
        "clip_fallback_reason": clip_reason if optimized else "public profile requested",
        "step_fallback_reason": step_reason if optimized else "public profile requested",
        "native_clips": 0,
        "vector_norm_clips": 0,
        "native_group_steps": 0,
        "fused_group_steps": 0,
    }

    def fallback_warning(reason):
        warnings.warn(
            f"PointWorld optimizer: {reason}; using the NPU public method for this operation.",
            RuntimeWarning,
            stacklevel=3,
        )

    if optimized:
        for reason in (clip_reason, step_reason):
            if reason is not None:
                fallback_warning(reason)

    class PointWorldAdamW(NpuFusedAdamW):
        """Per-instance extension: installed optimizer classes remain unchanged."""

        def _clip_grad_norm_fused_(self, grads, masks, max_norm, norm_type):
            if not _supports_vector_norm_clip(grads, masks, norm_type):
                self.pointworld_fastpath_status["native_clips"] += 1
                return super()._clip_grad_norm_fused_(grads, masks, max_norm, norm_type)
            self.pointworld_fastpath_status["vector_norm_clips"] += 1
            return _clip_l2(grads, masks, max_norm)

        def _group_step(self, group_index):
            group = self.param_groups[group_index]
            combined = self.combined_params_indexed_by_group[group_index]
            if not _supports_fused_step(group, combined):
                if self.pointworld_fastpath_status["native_group_steps"] == 0:
                    reason = "fused AdamW requires FP32 Ascend910B parameters and standard AdamW settings"
                    self.pointworld_fastpath_status["step_fallback_reason"] = reason
                    fallback_warning(reason)
                self.pointworld_fastpath_status["native_group_steps"] += 1
                super()._group_step(group_index)
                return
            self.pointworld_fastpath_status["fused_group_steps"] += 1
            for parameter in group["params"]:
                if parameter.grad is not None:
                    if parameter.grad.is_sparse:
                        raise RuntimeError("NpuFusedAdamW does not support sparse gradients")
                    self.state[parameter]["step"] += 1
            grads = self.combined_grads_indexed_by_group[group_index]
            states = self.combined_param_states_indexed_by_group[group_index]
            beta1, beta2 = group["betas"]
            for parameter, grad, state in zip(combined, grads, states):
                if parameter is None or grad is None:
                    continue
                state["step"] += 1
                if "_kernel_step" not in state:
                    state["_kernel_step"] = torch.empty(
                        (), dtype=torch.float32, device=parameter.device
                    )
                # The functional update increments its step tensor before dispatching.
                state["_kernel_step"].fill_(state["step"] - 1)
                # Keep the combined parameter, gradient and moment storage owned by
                # NpuFusedAdamW while using PyTorch's fused AdamW dispatch.
                adamw(
                    [parameter],
                    [grad],
                    [state["exp_avg"]],
                    [state["exp_avg_sq"]],
                    [],
                    [state["_kernel_step"]],
                    lr=group["lr"],
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    amsgrad=False,
                    maximize=False,
                    fused=True,
                )

    # Each extension depends only on its own validated public implementation.
    # In particular, a missing clipping hook must not disable a valid AdamW path
    # or create an override that delegates to a nonexistent parent method.
    if not validated_clip:
        del PointWorldAdamW._clip_grad_norm_fused_
    if not validated_step:
        del PointWorldAdamW._group_step
    optimizer_class = PointWorldAdamW if validated_clip or validated_step else NpuFusedAdamW
    optimizer = optimizer_class(params, lr=learning_rate, weight_decay=weight_decay)
    optimizer.pointworld_fastpath_status = status
    return optimizer


def clip_grad_norm(optimizer, model, max_norm):
    if hasattr(optimizer, "clip_grad_norm_fused_"):
        return optimizer.clip_grad_norm_fused_(max_norm, norm_type=2.0)
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
