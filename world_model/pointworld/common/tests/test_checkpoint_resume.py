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

"""A resumed AdamW step must preserve sparse-coordinate moment correspondence."""

import copy

import pytest
import torch

from pointworld_ascend.checkpoint import (
    load_released_state,
    released_optimizer_state_for_model,
)


class Sparse(torch.nn.Module):
    __module__ = "mx_driving.modules.sparse_modules"

    def __init__(self, shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(120.0).reshape(shape) / 100)


@pytest.mark.parametrize("legacy_empty_groups", [False, True])
def test_cuda_sparse_adamw_resume_matches_coordinate_aligned_update(legacy_empty_groups):
    source = Sparse((5, 2, 3, 2, 2))
    source_optimizer = torch.optim.AdamW(source.parameters(), lr=0.01, foreach=False)
    gradient = torch.linspace(-0.4, 0.9, 120).reshape_as(source.weight)
    for scale in (1.0, 0.3, -0.2):
        source.weight.grad = gradient * scale
        source_optimizer.step()
    weights = copy.deepcopy(source.state_dict())
    state = copy.deepcopy(source_optimizer.state_dict())
    if legacy_empty_groups:
        empty = {**state["param_groups"][0], "params": [], "lr": 0.5}
        state["param_groups"] = [copy.deepcopy(empty), empty, *state["param_groups"]]
    target = Sparse((2, 3, 2, 2, 5))
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=0.01, foreach=False)
    load_released_state(target, weights)
    converted = released_optimizer_state_for_model(target, target_optimizer, state, weights)
    assert len(converted["param_groups"]) == 1
    assert len(state["param_groups"]) == (3 if legacy_empty_groups else 1)
    target_optimizer.load_state_dict(converted)
    source.weight.grad = gradient * 0.7
    target.weight.grad = source.weight.grad.permute(1, 2, 3, 4, 0).contiguous()
    source_optimizer.step()
    target_optimizer.step()
    torch.testing.assert_close(target.weight, source.weight.permute(1, 2, 3, 4, 0))
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            target_optimizer.state[target.weight][key],
            source_optimizer.state[source.weight][key].permute(1, 2, 3, 4, 0),
        )
        assert state["state"][0][key].shape == source.weight.shape
    assert target_optimizer.state[target.weight]["step"] == 4


def test_npu_layout_optimizer_state_is_preserved():
    model = Sparse((2, 3, 2, 2, 5))
    optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    state = optimizer.state_dict()
    converted = released_optimizer_state_for_model(model, optimizer, state, model.state_dict())
    assert converted["state"][0] is state["state"][0]
    with pytest.raises(ValueError, match="parameter groups"):
        released_optimizer_state_for_model(
            model, optimizer, {**state, "param_groups": []}, model.state_dict()
        )
    with pytest.raises(ValueError, match="parameter groups"):
        released_optimizer_state_for_model(
            model,
            optimizer,
            {**state, "param_groups": state["param_groups"] * 2},
            model.state_dict(),
        )
