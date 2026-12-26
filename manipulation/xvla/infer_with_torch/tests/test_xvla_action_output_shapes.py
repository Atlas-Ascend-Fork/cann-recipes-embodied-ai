# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
"""Check XVLA action validation and cosine thresholds on CPU."""
import runpy
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def compare_actions():
    script = Path(__file__).resolve().parents[1] / "verify_xvla_accuracy_ascend.py"
    return runpy.run_path(str(script))["compare_actions"]


@pytest.mark.parametrize(
    "make_output, expected",
    [
        pytest.param(lambda x: x.squeeze(0), False, id="missing-batch"),
        pytest.param(lambda x: x.unsqueeze(0), False, id="extra-axis"),
        pytest.param(lambda x: x.reshape(1, 4, 3), False, id="reshaped"),
        pytest.param(lambda x: x.new_ones((1, 3, 5)), False, id="wrong-action-size"),
        pytest.param(torch.clone, True, id="identical"),
        pytest.param(torch.neg, False, id="opposite"),
    ],
)
def test_action_output(compare_actions, make_output, expected):
    reference = torch.arange(1, 13, dtype=torch.float32).reshape(1, 3, 4)
    assert compare_actions(reference, make_output(reference), threshold=0.99) is expected


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_rejects_nonfinite_output(compare_actions, value):
    reference = torch.ones(1, 3, 4)
    optimized = reference.clone()
    optimized[0, 0, 0] = value
    assert compare_actions(reference, optimized, threshold=0.99) is False


@pytest.mark.parametrize("threshold, expected", [(0.5, True), (0.51, False)])
def test_cosine_threshold_is_inclusive(compare_actions, threshold, expected):
    # Both vectors have unit norm and their dot product is exactly 0.5.
    reference = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    optimized = torch.full_like(reference, 0.5)
    assert compare_actions(reference, optimized, threshold=threshold) is expected
