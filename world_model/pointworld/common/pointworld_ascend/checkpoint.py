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

"""Strict checkpoint loading at the CUDA/Ascend sparse-weight boundary."""

from collections import OrderedDict
from copy import copy


def released_state_for_model(model, state):
    """Convert only recognized sparse convolution weights, never all 5D tensors.

    PointWorld compatibility: CUDA spconv stores [out,kD,kH,kW,in], whereas
    DrivingSDK uses [kD,kH,kW,in,out]. Existing NPU-layout checkpoints remain
    unchanged. Any unrelated mismatch is reported by strict load_state_dict.
    """
    # PyTorch's ordered state dictionary carries module versions alongside its
    # tensor entries. A shallow copy retains both when converting weights.
    converted = copy(state) if isinstance(state, OrderedDict) else OrderedDict(state)
    for name, module in model.named_modules():
        if (
            not type(module).__module__.startswith("mx_driving")
            or not hasattr(module, "weight")
            or module.weight.ndim != 5
        ):
            continue
        key = f"{name}.weight" if name else "weight"
        weight = converted.get(key)
        if weight is None or weight.shape == module.weight.shape:
            continue
        candidate = weight.permute(1, 2, 3, 4, 0).contiguous()
        if candidate.shape == module.weight.shape:
            converted[key] = candidate
    return converted


def load_released_state(model, state):
    """Require every parameter and persistent buffer to match."""
    return model.load_state_dict(released_state_for_model(model, state), strict=True)


def transpose_sparse_moments(moments, weight_shape, name):
    converted = dict(moments)
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key not in moments:
            continue
        value = moments[key]
        if value.shape != weight_shape:
            raise ValueError(f"Optimizer {key} shape does not match saved weight {name}")
        converted[key] = value.permute(1, 2, 3, 4, 0).contiguous()
    return converted


def normalize_adamw_steps(state):
    """Use NpuFusedAdamW's integer counter for scalar steps saved by PyTorch."""
    normalized = dict(state)
    for saved_id, entry in state.items():
        step = entry.get("step")
        if not hasattr(step, "numel"):
            continue
        if step.numel() != 1:
            raise ValueError("AdamW checkpoint step must be a nonnegative integer")
        value = step.item()
        if value < 0 or not float(value).is_integer():
            raise ValueError("AdamW checkpoint step must be a nonnegative integer")
        normalized[saved_id] = {**entry, "step": int(value)}
    return normalized


def released_optimizer_state_for_model(model, optimizer, state, model_state):
    """Migrate AdamW moments with the same sparse-weight layout as the model.

    PyTorch maps saved parameter IDs to current groups in order. Preserve that
    contract, and only transpose moments for weights converted from CUDA spconv.
    NPU-to-NPU resume and unrelated parameters retain their original state.
    """
    converted_model = released_state_for_model(model, model_state)
    changed = {name for name in model_state if converted_model[name] is not model_state[name]}
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    saved_groups = state["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups):
        # The released Small/DROID checkpoint has two empty legacy groups.
        # Removing only empty groups preserves every parameter ID, moment and
        # active group's hyperparameters; never merge nonempty groups.
        saved_groups = [group for group in saved_groups if group["params"]]
    if len(saved_groups) != len(optimizer.param_groups) or any(
        len(saved["params"]) != len(current["params"])
        for saved, current in zip(saved_groups, optimizer.param_groups)
    ):
        raise ValueError("Checkpoint optimizer parameter groups do not match the model")
    converted = dict(state)
    converted["param_groups"] = saved_groups
    saved_state = state["state"]
    fused_adamw = any(
        cls.__name__ == "NpuFusedAdamW" and cls.__module__ == "torch_npu.optim.npu_fused_adamw"
        for cls in type(optimizer).__mro__
    )
    converted["state"] = normalize_adamw_steps(saved_state) if fused_adamw else dict(saved_state)
    for saved, current in zip(saved_groups, optimizer.param_groups):
        for saved_id, parameter in zip(saved["params"], current["params"]):
            name = names[id(parameter)]
            if name not in changed or saved_id not in saved_state:
                continue
            converted["state"][saved_id] = transpose_sparse_moments(
                converted["state"][saved_id], model_state[name].shape, name
            )
    return converted
