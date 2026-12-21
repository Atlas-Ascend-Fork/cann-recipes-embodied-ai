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

import copy
import sys

import pytest
import torch
import torch.nn.functional as F

from pointworld_ascend import Options, options_scope
from pointworld_ascend.attention import fusion_attention, padding_from_counts
from pointworld_ascend.pooling import grid_unique, segment_csr


@pytest.mark.parametrize("counts", [[256, 512], [31, 513], [17]])
def test_cann_attention_layouts_and_variable_patches(npu, counts):
    _, _, cu, info = padding_from_counts(counts, 256, npu)
    qkv = (torch.randn(info.ends[-1], 3, 4, 32, device=npu) * 0.2).bfloat16()
    expected = []
    start = 0
    for end in info.ends:
        q, k, v = qkv[start:end].float().permute(1, 2, 0, 3).unbind(0)
        expected.append(F.scaled_dot_product_attention(q, k, v).transpose(0, 1))
        start = end
    expected = torch.cat(expected).bfloat16()
    for policy in [Options(), Options.optimized()]:
        with options_scope(policy):
            actual = fusion_attention(qkv, cu, 256, sequence_info=info)
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.003)


@pytest.mark.parametrize(
    "rows,depth,batches", [(1000, 8, 1), (20000, 8, 1), (20000, 8, 4), (20000, 12, 4)]
)
def test_npu_grouping_matches_cpu_groups(npu, rows, depth, batches):
    torch.manual_seed(9)
    grid = torch.randint(0, 1 << depth, (rows, 3), dtype=torch.int32)
    batch = torch.randint(0, batches, (rows,))
    expected = grid_unique(grid, batch, depth)
    actual = grid_unique(grid.to(npu), batch.to(npu), depth)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["max", "mean"])
def test_sparse_pooling_forward_backward(npu, kind):
    values = torch.tensor([[1.0, 2.0, 4.0], [1.0, 5.0, 2.0], [3.0, -2.0, 8.0], [2.0, 9.0, 8.0]])
    source = values.to(npu).requires_grad_()
    ptr = torch.tensor([0, 2, 4], device=npu)
    ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=npu)
    result = segment_csr(source, ptr, reduce=kind, ids=ids)
    if kind == "mean":
        expected = values.reshape(2, 2, 3).mean(1)
    else:
        expected = values.reshape(2, 2, 3).max(1).values
    torch.testing.assert_close(result.cpu(), expected)
    result.sum().backward()
    assert torch.isfinite(source.grad).all()
    if kind == "mean":
        torch.testing.assert_close(source.grad.cpu(), torch.full_like(values, 0.5))
    else:
        # The public forward chooses ties. Verify routing uses that same winner
        # instead of assuming CPU and NPU have identical tie-breaking rules.
        import mx_driving

        _, winner = mx_driving.scatter_max(source.detach(), ids)
        expected_grad = torch.zeros(5, 3)
        expected_grad.scatter_(0, winner.long().cpu(), torch.ones(2, 3))
        torch.testing.assert_close(source.grad.cpu(), expected_grad[:4])


def test_optimizer_real_updates_match_public(npu):
    from pointworld_ascend.optimizer import clip_grad_norm, make_optimizer

    torch.manual_seed(51)
    a = torch.nn.Sequential(torch.nn.Linear(7, 11), torch.nn.GELU(), torch.nn.Linear(11, 3)).to(npu)
    b = torch.nn.Sequential(torch.nn.Linear(7, 11), torch.nn.GELU(), torch.nn.Linear(11, 3)).to(npu)
    b.load_state_dict(a.state_dict())
    public = make_optimizer(a, 1e-4, 0.01, optimized=False)
    optimized = make_optimizer(b, 1e-4, 0.01, optimized=True)
    for _ in range(8):
        inputs = torch.randn(13, 7, device=npu)
        target = torch.randn(13, 3, device=npu)
        norms = []
        for model, optimizer in [(a, public), (b, optimized)]:
            optimizer.zero_grad(set_to_none=False)
            loss = (model(inputs) - target).square().mean()
            loss.backward()
            norms.append(clip_grad_norm(optimizer, model, 0.5))
            optimizer.step()
        torch.testing.assert_close(norms[0].cpu(), norms[1].cpu(), rtol=2e-5, atol=2e-6)
        for pa, pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pa.cpu(), pb.cpu(), rtol=2e-5, atol=2e-6)
    import torch_npu

    if torch_npu.__version__.startswith("2.7.1") and torch.npu.get_device_name().startswith(
        "Ascend910B"
    ):
        assert optimized.pointworld_fastpath_status["fused_group_steps"] == 8
        assert optimized.pointworld_fastpath_status["vector_norm_clips"] == 8
        assert optimized.pointworld_fastpath_status["native_group_steps"] == 0
        assert optimized.pointworld_fastpath_status["native_clips"] == 0


@pytest.mark.parametrize("missing_clip_hook", [False, True])
def test_optimizer_matches_original_adamw_and_keeps_independent_fastpath(
    npu, monkeypatch, missing_clip_hook
):
    """Use original PyTorch AdamW as the oracle, including moments and clipping."""
    import torch_npu
    from torch_npu.optim import NpuFusedAdamW

    from pointworld_ascend.optimizer import clip_grad_norm, make_optimizer

    if missing_clip_hook:

        class WithoutPrivateClip(NpuFusedAdamW):
            _clip_grad_norm_fused_ = None

            def clip_grad_norm_fused_(self, max_norm, norm_type=2.0):
                params = [p for group in self.param_groups for p in group["params"]]
                return torch.nn.utils.clip_grad_norm_(params, max_norm, norm_type)

        monkeypatch.setattr(torch_npu.optim, "NpuFusedAdamW", WithoutPrivateClip)

    torch.manual_seed(251)
    original = torch.nn.Linear(7, 3)
    actual = copy.deepcopy(original).to(npu)
    expected_optimizer = torch.optim.AdamW(original.parameters(), lr=1e-4, weight_decay=0.01)
    if missing_clip_hook:
        with pytest.warns(RuntimeWarning, match="_clip_grad_norm_fused_ is unavailable"):
            actual_optimizer = make_optimizer(actual, 1e-4, 0.01)
    else:
        actual_optimizer = make_optimizer(actual, 1e-4, 0.01)
    for _ in range(8):
        expected_optimizer.zero_grad(set_to_none=False)
        actual_optimizer.zero_grad(set_to_none=False)
        for expected_param, actual_param in zip(original.parameters(), actual.parameters()):
            gradient = torch.randn_like(expected_param)
            expected_param.grad = gradient
            if actual_param.grad is None:
                actual_param.grad = gradient.to(npu)
            else:
                actual_param.grad.copy_(gradient)
        expected_norm = torch.nn.utils.clip_grad_norm_(original.parameters(), 0.5)
        actual_norm = clip_grad_norm(actual_optimizer, actual, 0.5)
        torch.testing.assert_close(actual_norm.cpu(), expected_norm, rtol=2e-5, atol=2e-6)
        expected_optimizer.step()
        actual_optimizer.step()
        for expected_param, actual_param in zip(original.parameters(), actual.parameters()):
            torch.testing.assert_close(actual_param.cpu(), expected_param, rtol=2e-5, atol=2e-6)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    actual_optimizer.state[actual_param][key].cpu(),
                    expected_optimizer.state[expected_param][key],
                    rtol=2e-5,
                    atol=2e-6,
                )
            assert (
                actual_optimizer.state[actual_param]["step"]
                == expected_optimizer.state[expected_param]["step"]
            )
    status = actual_optimizer.pointworld_fastpath_status
    assert status["fused_group_steps"] == 8
    assert status["native_group_steps"] == 0
    assert status["vector_norm_clips"] == (0 if missing_clip_hook else 8)


def test_sparse_feature_replacement_keeps_only_valid_maps(npu):
    from mx_driving.modules.sparse_structure import SparseConvTensor

    from pointworld_ascend.sparse import replace_feature

    indices = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.int32, device=npu)
    source = SparseConvTensor(torch.randn(2, 32, device=npu), indices, [4, 4, 4], 1)
    marker = object()
    source.indice_dict["current_geometry"] = marker
    for policy in [Options(), Options.optimized()]:
        with options_scope(policy):
            result = replace_feature(source, source.features + 1)
        assert result.indices is source.indices
        if policy.preserve_sparse_maps:
            assert result.indice_dict is not source.indice_dict
            assert result.indice_dict["current_geometry"] is marker
        else:
            assert not result.indice_dict


@pytest.mark.parametrize("source_optimized", [False, True])
def test_optimizer_checkpoint_round_trip_between_profiles(npu, source_optimized):
    """A public optimizer checkpoint must resume in either contribution profile."""
    from pointworld_ascend.optimizer import clip_grad_norm, make_optimizer

    torch.manual_seed(151)
    uninterrupted = torch.nn.Linear(7, 3).to(npu)
    resumed = torch.nn.Linear(7, 3).to(npu)
    source = make_optimizer(uninterrupted, 1e-4, 0.01, optimized=source_optimized)

    def update(model, optimizer, inputs, target):
        optimizer.zero_grad(set_to_none=False)
        (model(inputs) - target).square().mean().backward()
        clip_grad_norm(optimizer, model, 0.5)
        optimizer.step()

    for _ in range(3):
        update(
            uninterrupted, source, torch.randn(13, 7, device=npu), torch.randn(13, 3, device=npu)
        )
    resumed.load_state_dict(uninterrupted.state_dict())
    destination = make_optimizer(resumed, 1e-4, 0.01, optimized=not source_optimized)
    destination.load_state_dict(copy.deepcopy(source.state_dict()))
    for _ in range(3):
        inputs = torch.randn(13, 7, device=npu)
        target = torch.randn(13, 3, device=npu)
        update(uninterrupted, source, inputs, target)
        update(resumed, destination, inputs, target)
        for original, restored in zip(uninterrupted.parameters(), resumed.parameters()):
            torch.testing.assert_close(original.cpu(), restored.cpu(), rtol=2e-5, atol=2e-6)
    source_steps = [state["step"] for state in source.state.values()]
    resumed_steps = [state["step"] for state in destination.state.values()]
    assert source_steps == resumed_steps


@pytest.mark.parametrize("optimized", [False, True])
def test_original_adamw_tensor_steps_resume_without_counter_aliasing(npu, optimized):
    from pointworld_ascend.checkpoint import released_optimizer_state_for_model
    from pointworld_ascend.optimizer import make_optimizer

    torch.manual_seed(153)
    original = torch.nn.Linear(7, 3)
    expected = torch.optim.AdamW(original.parameters(), lr=1e-4, weight_decay=0.01, foreach=False)
    for _ in range(3):
        for parameter in original.parameters():
            parameter.grad = torch.randn_like(parameter)
        expected.step()
    weights = copy.deepcopy(original.state_dict())
    saved = copy.deepcopy(expected.state_dict())
    actual = copy.deepcopy(original).to(npu)
    resumed = make_optimizer(actual, 1e-4, 0.01, optimized=optimized)
    resumed.load_state_dict(released_optimizer_state_for_model(actual, resumed, saved, weights))
    for iteration in range(3):
        for oracle, restored in zip(original.parameters(), actual.parameters()):
            oracle.grad = torch.randn_like(oracle)
            if restored.grad is None:
                restored.grad = oracle.grad.to(npu)
            else:
                restored.grad.copy_(oracle.grad)
        expected.step()
        resumed.step()
        for oracle, restored in zip(original.parameters(), actual.parameters()):
            torch.testing.assert_close(restored.cpu(), oracle, rtol=2e-5, atol=2e-6)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    resumed.state[restored][key].cpu(),
                    expected.state[oracle][key],
                    rtol=2e-5,
                    atol=2e-6,
                )
            assert resumed.state[restored]["step"] == 4 + iteration
    assert all(entry["step"].item() == 3 for entry in saved["state"].values())


@pytest.mark.parametrize("depth", [1, 8, 9, 16])
def test_curve_kernels_against_released_integer_oracles(
    npu, request, reference_root, load_reference, monkeypatch, depth
):
    from pointworld_ascend.serialization import encode_npu

    patched = request.config.getoption("--pointworld-patched")
    if patched is None:
        pytest.skip("Pass --pointworld-patched to test the prepared SDK kernel")
    kernel = load_reference(patched / "ptv3/serialization/ascend_hilbert.py", "device_hilbert")
    monkeypatch.setitem(sys.modules, "ptv3.serialization.ascend_hilbert", kernel)
    z = load_reference(reference_root / "ptv3/serialization/z_order.py", "reference_z")
    # Load the actual reused LUT module directly: importing the pristine
    # package's __init__ also loads the CUDA-only spconv model. Keep a separate
    # module instance for the NPU path so its device cache is independent.
    device_z = load_reference(reference_root / "ptv3/serialization/z_order.py", "device_z")
    monkeypatch.setitem(sys.modules, "ptv3.serialization.z_order", device_z)
    h = load_reference(reference_root / "ptv3/serialization/hilbert.py", "reference_h")
    torch.manual_seed(109)
    grid = torch.randint(0, 1 << depth, (515, 3), dtype=torch.int32)
    batch = torch.randint(0, 22, (515,), dtype=torch.int64)
    batch[-1] = 1 << 14
    for order in ("z", "z-trans", "hilbert", "hilbert-trans"):
        coords = grid[:, [1, 0, 2]] if order.endswith("trans") else grid
        if order.startswith("z"):
            expected = z.xyz2key(*coords.long().unbind(-1), b=None, depth=depth)
        else:
            expected = h.encode(coords, num_dims=3, num_bits=depth)
        expected = (batch << (3 * depth)) | expected
        actual = encode_npu(grid.to(npu), batch.to(npu), depth, order)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
