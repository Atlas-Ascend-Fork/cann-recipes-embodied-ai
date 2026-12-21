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

import ast
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from addict import Dict

from pointworld_ascend import Options, configure, current_options, options_scope
from pointworld_ascend.attention import SequenceInfo, padding_from_counts
from pointworld_ascend.metrics import collect, reuse_single_domain
from pointworld_ascend.optimizer import _clip_l2
from pointworld_ascend.pooling import exact_sort_keys, grid_unique, inverse_permutation
from pointworld_ascend.sampling import sample_projected
from pointworld_ascend.validation import assert_finite_inputs


def test_options_restore_after_nested_exception():
    outer = Options.optimized()
    with options_scope(outer):
        with pytest.raises(RuntimeError), options_scope(Options()):
            assert current_options() == Options()
            raise RuntimeError("request failed")
        assert current_options() is outer
    assert current_options() == Options()
    with pytest.raises(TypeError):
        Options(reuse_rope=1)


def test_invalid_configuration_does_not_mutate_model():
    model = SimpleNamespace()
    configure(model, Options())
    with pytest.raises(TypeError):
        configure(model, {"reuse_rope": True})
    assert model.ascend_options == Options()


def test_checkpoint_changes_only_sparse_weight_layout():
    from pointworld_ascend.checkpoint import load_released_state, released_state_for_model

    class Sparse(torch.nn.Module):
        __module__ = "mx_driving.modules.sparse_modules"

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(2, 3, 4, 5, 6))

    model = torch.nn.Module()
    model.sparse = Sparse()
    model.other = torch.nn.Conv3d(2, 3, 3)
    versions = []

    def record_version(module, state, prefix, metadata, strict, missing, unexpected, errors):
        versions.append(metadata.get("version"))

    model.sparse.register_load_state_dict_pre_hook(record_version)
    state = model.state_dict()
    original_other = state["other.weight"]
    state["sparse.weight"] = torch.arange(720.0).reshape(6, 2, 3, 4, 5)
    converted = released_state_for_model(model, state)
    assert converted["other.weight"] is original_other
    torch.testing.assert_close(
        converted["sparse.weight"], state["sparse.weight"].permute(1, 2, 3, 4, 0)
    )
    load_released_state(model, state)
    assert versions == [1]
    assert model.sparse.weight.shape == (2, 3, 4, 5, 6)
    with pytest.raises(RuntimeError):
        load_released_state(model, {"sparse.weight": state["sparse.weight"]})


def test_options_do_not_leak_between_threads():
    def work(value):
        policy = Options(reuse_rope=value)
        with options_scope(policy):
            return current_options().reuse_rope

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(work, [False, True] * 5)) == [False, True] * 5
    assert current_options() == Options()


@pytest.mark.parametrize(
    "counts,patch",
    [
        ([1], 256),
        ([17], 256),
        ([256], 256),
        ([257], 256),
        ([513], 256),
        ([17, 31], 256),
        ([17, 513], 256),
        ([256, 512, 1001], 256),
        ([3, 4, 9], 4),
        ([1, 1, 1], 1),
    ],
)
def test_padding_against_original_method(reference_root, counts, patch):
    # Isolate the original upstream method without importing CUDA spconv. This
    # calls the released code itself, rather than another copy of the new math.
    tree = ast.parse((reference_root / "ptv3/ptv3.py").read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SerializedAttention"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_padding_and_inverse"
    )
    scope = {
        "torch": torch,
        "nn": torch.nn,
        "offset2bincount": lambda offset: torch.diff(offset, prepend=offset.new_zeros(1)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "upstream-padding", "exec"), scope)
    point = Dict(offset=torch.tensor(counts, dtype=torch.long).cumsum(0))
    upstream_padding = scope.get("get_padding_and_inverse")
    assert callable(upstream_padding)
    original = upstream_padding(SimpleNamespace(patch_size=patch), point)
    candidate = padding_from_counts(counts, patch, "cpu")
    for expected, actual in zip(original, candidate[:3]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert candidate[3].ends[-1] == candidate[0].numel()


@pytest.mark.parametrize("depth,batches", [(1, 1), (5, 4), (8, 22), (16, 32)])
def test_pooling_keeps_lexicographic_groups(depth, batches):
    generator = torch.Generator().manual_seed(43)
    grid = torch.randint(0, 1 << depth, (1000, 3), generator=generator)
    batch = torch.randint(0, batches, (1000,), generator=generator)
    grid[-20:] = grid[:20]
    batch[-20:] = batch[:20]
    original, inverse, counts = torch.unique(
        grid | (batch[:, None] << 48),
        dim=0,
        sorted=True,
        return_inverse=True,
        return_counts=True,
    )
    actual, actual_inverse, actual_counts = grid_unique(grid, batch, depth)
    torch.testing.assert_close(actual, original & ((1 << 48) - 1), rtol=0, atol=0)
    torch.testing.assert_close(actual_inverse, inverse, rtol=0, atol=0)
    torch.testing.assert_close(actual_counts, counts, rtol=0, atol=0)


def test_float_sort_guard_and_inverse():
    keys = torch.tensor([(1 << 26) + 3, (1 << 26) + 2, (1 << 26) + 1])
    assert exact_sort_keys(keys, 27).tolist() == [2, 1, 0]
    order = torch.stack([torch.randperm(131), torch.randperm(131)])
    inverse = inverse_permutation(order)
    torch.testing.assert_close(order.gather(1, inverse), torch.arange(131).expand_as(order))


@pytest.mark.parametrize("bias", [False, True])
def test_projection_before_sampling_preserves_bias_masks_and_gradients(bias):
    torch.manual_seed(17)
    batch, cameras, points = 2, 3, 23
    patches = torch.randn(batch * cameras, 3, 5, 7, dtype=torch.double)
    grid = torch.rand(batch * cameras, points, 1, 2, dtype=torch.double) * 1.6 - 0.8
    valid = torch.rand(batch, cameras, points) > 0.3
    valid[:, :, 0] = False
    exists = torch.ones(batch, points, dtype=torch.bool)
    exists[:, -1] = False
    original = torch.nn.Linear(7, 4, bias=bias).double()
    candidate = torch.nn.Linear(7, 4, bias=bias).double()
    candidate.load_state_dict(original.state_dict())
    sampled = (
        F.grid_sample(patches.permute(0, 3, 1, 2), grid, align_corners=True)
        .squeeze(-1)
        .permute(0, 2, 1)
    )
    sampled = sampled * valid.reshape(batch * cameras, points, 1)
    aggregate = sampled.reshape(batch, cameras, points, -1).sum(1)
    aggregate = aggregate / valid.sum(1).clamp(min=1).unsqueeze(-1)
    expected = original(aggregate).masked_fill(~exists.unsqueeze(-1), 0)
    actual = sample_projected(patches, grid, valid, exists, candidate, batch, cameras)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    expected.square().sum().backward()
    actual.square().sum().backward()
    for a, b in zip(candidate.parameters(), original.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("channels,threshold", [(1, 0.0), (1, 0.3), (3, 1.0)])
def test_all_metrics_against_released_code(reference_root, load_reference, channels, threshold):
    reference = load_reference(
        reference_root / "pointworld/metrics.py", "pointworld_reference_metrics"
    )
    torch.manual_seed(83)
    shape = (2, 3, 13)
    valid = torch.rand(shape) > 0.2
    moved = torch.rand(shape) > 0.4
    args = SimpleNamespace(confidence_thres=threshold)
    values = [
        args,
        torch.rand(shape),
        torch.rand(shape),
        moved,
        ~moved,
        valid,
        torch.rand(shape),
        torch.randn(*shape, channels),
        torch.rand(shape),
    ]
    expected = reference.collect_metrics(*values, var_floor=1e-6, var_ceiling=1e2)
    actual = collect(*values, variance_bounds=(1e-6, 1e2))
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(
            torch.tensor(actual[key]),
            torch.tensor(expected[key]),
            rtol=1e-6,
            atol=1e-7,
            equal_nan=True,
        )


def test_domain_reuse_requires_full_selection():
    args = SimpleNamespace(domains=["droid", "behavior"])
    assert reuse_single_domain(args, ["droid", "behavior"], ["loss"], {"loss": 2.0}) is None
    value = reuse_single_domain(args, ["droid", "droid"], ["loss"], {"loss": 2.0})
    assert value["droid/loss"] == 2.0
    assert torch.isnan(torch.tensor(value["behavior/loss"]))


@pytest.mark.parametrize("delta", [0.1, 1.0, 5.0])
def test_huber_rewrite_value_and_derivative(delta):
    x = torch.tensor([-11.0, -delta, 0.0, delta, 13.0], dtype=torch.double, requires_grad=True)
    a = F.huber_loss(x, torch.zeros_like(x), delta=delta, reduction="none")
    b = delta * F.smooth_l1_loss(x, torch.zeros_like(x), beta=delta, reduction="none")
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(
        torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0]
    )


def test_clipping_keeps_format_padding_out_of_norm():
    gradient = torch.tensor([3.0, 4.0, 999.0])
    norm = _clip_l2([gradient], [torch.tensor([1.0, 1.0, 0.0])], 2.0)
    assert norm == 5
    torch.testing.assert_close(gradient[:2], torch.tensor([3.0, 4.0]) * 2 / (5 + 1e-6))


def test_batched_input_check_retains_failure_name():
    assert_finite_inputs({"ids": torch.arange(4), "rgb": torch.rand(2, 3)})
    with pytest.raises(ValueError, match="depth"):
        assert_finite_inputs({"rgb": torch.rand(2, 3), "depth": torch.tensor([float("nan")])})


def test_invalid_sequence_metadata_rejected():
    for value in [[], [0], [4, 4], [7, 3]]:
        with pytest.raises(ValueError):
            SequenceInfo.from_ends(value)
