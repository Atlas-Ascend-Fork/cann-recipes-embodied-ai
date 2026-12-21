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

"""Failure cases found during review, independent of external checkpoints."""

import ast
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from compare import compare
from pointworld_ascend.attention import prepare_padding
from pointworld_ascend.config import Options, options_scope
from pointworld_ascend.metrics import collect
from pointworld_ascend.optimizer import clip_grad_norm, make_optimizer


def test_prediction_comparison_excludes_context_and_unsupervised_points():
    public = {
        "scene_flows": torch.tensor([[[[1.0, 0.0, 0.0], [900.0, 0.0, 0.0], [900.0, 0.0, 0.0]]]])
    }
    optimized = {
        "scene_flows": torch.tensor([[[[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]])
    }
    batch = {
        "gt_scene_flows": torch.zeros(1, 1, 3, 3),
        "scene_context_mask": torch.tensor([[[[False], [True], [False]]]]),
        "scene_exists": torch.ones(1, 1, 3, 1, dtype=torch.bool),
        "scene_supervised_mask": torch.tensor([[[[True], [True], [False]]]]),
        "scene_moved_mask": torch.ones(1, 1, 3, 1, dtype=torch.bool),
        "scene_static_mask": torch.zeros(1, 1, 3, 1, dtype=torch.bool),
    }
    result = compare(public, optimized, batch)
    assert result["supervised_points"] == 1
    assert result["absolute_difference"]["mean"] == 1.0
    assert result["absolute_difference"]["max"] == 2.0
    assert result["scene_flow_epe"]["public"]["all"] == 1.0
    assert result["scene_flow_epe"]["optimized"]["all"] == 2.0
    assert result["scene_flow_epe"]["optimized"]["static"] is None


def empty_metrics(collect_metrics, points, channels, **variance):
    shape = (1, 2, points)
    zeros = torch.zeros(shape)
    valid = torch.zeros(shape, dtype=torch.bool)
    return collect_metrics(
        SimpleNamespace(confidence_thres=0.3),
        zeros,
        zeros,
        valid,
        ~valid,
        valid,
        zeros,
        torch.zeros(*shape, channels),
        zeros,
        **variance,
    )


@pytest.mark.parametrize("points", [0, 5])
@pytest.mark.parametrize("channels", [1, 3])
def test_metrics_without_supervised_points(points, channels):
    result = empty_metrics(collect, points, channels, variance_bounds=(1e-6, 1e2))
    assert result["total_loss"] == 0
    assert math.isnan(result["moved_percentage"])
    assert math.isnan(result["static_percentage"])
    assert math.isnan(result["confidence/mean"])
    assert math.isnan(result["l2/mean"])
    if points:
        assert result["supervised_percentage"] == 0
    else:
        assert math.isnan(result["supervised_percentage"])


@pytest.mark.parametrize("points", [0, 5])
def test_public_metrics_without_supervised_points(reference_root, load_reference, tmp_path, points):
    name = Path("pointworld/metrics.py")
    target = tmp_path / name
    target.parent.mkdir()
    target.write_bytes((reference_root / name).read_bytes())
    patch = Path(__file__).resolve().parents[1] / "patches/pointworld.patch"
    subprocess.run(
        ["git", "apply", "--ignore-space-change", f"--include={name.as_posix()}", str(patch)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    module = load_reference(target, "patched_metrics")
    with options_scope(Options()):
        public = empty_metrics(module.collect_metrics, points, 1, var_floor=1e-6, var_ceiling=1e2)
    optimized = empty_metrics(collect, points, 1, variance_bounds=(1e-6, 1e2))
    assert public.keys() == optimized.keys()
    for key, value in optimized.items():
        if math.isnan(value):
            assert math.isnan(public[key]), key
        else:
            assert public[key] == value, key


def test_optimizer_without_private_clip_hook_uses_public_implementation(monkeypatch):
    class PublicOptimizer:
        def __init__(self, params, **kwargs):
            self.params = params

        @staticmethod
        def clip_grad_norm_fused_(max_norm, norm_type):
            return torch.tensor(max_norm + norm_type)

    extension = ModuleType("torch_npu")
    optim = ModuleType("torch_npu.optim")
    optim.NpuFusedAdamW = PublicOptimizer
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    monkeypatch.setitem(sys.modules, "torch_npu.optim", optim)
    model = torch.nn.Linear(2, 1)
    with pytest.warns(RuntimeWarning, match="PointWorld optimizer"):
        optimizer = make_optimizer(model, 1e-4, 0.01, optimized=True)
    assert isinstance(optimizer, PublicOptimizer)
    assert not hasattr(optimizer, "_clip_grad_norm_fused_")
    assert not hasattr(optimizer, "_group_step")
    assert optimizer.params == list(model.parameters())
    assert clip_grad_norm(optimizer, model, 5.0).item() == 7.0
    assert "unavailable" in optimizer.pointworld_fastpath_status["clip_fallback_reason"]
    assert "unavailable" in optimizer.pointworld_fastpath_status["step_fallback_reason"]


def test_attention_padding_keeps_three_value_contract_on_cache_hit():
    class Point(dict):
        __getattr__ = dict.__getitem__

    point = Point(offset=torch.tensor([5]), feat=torch.zeros(5, 2))
    pad, unpad, cu = prepare_padding(point, 4, "scene_")
    cached_pad, cached_unpad, cached_cu = prepare_padding(point, 4, "scene_")
    assert cached_pad is pad and cached_unpad is unpad and cached_cu is cu
    assert point["scene_attention_sequence_info"].ends == (4, 8)
    torch.testing.assert_close(pad[unpad], torch.arange(5))


def _patched_scene_methods(reference_root, tmp_path):
    original = reference_root / "scene_featurizer.py"
    target = tmp_path / original.name
    target.write_bytes(original.read_bytes())
    patch = Path(__file__).resolve().parents[1] / "patches/pointworld.patch"
    subprocess.run(
        ["git", "apply", "--ignore-space-change", "--include=scene_featurizer.py", str(patch)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    tree = ast.parse(target.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SceneEncoder2D"
    )
    required = {"_resolve_dinov3_repo", "_resolve_dinov3_weights"}
    functions = (node for node in cls.body if isinstance(node, ast.FunctionDef))
    methods = [node for node in functions if node.name in required]
    scope = {"Path": Path}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(target), "exec"), scope)
    return scope


def test_dino_weights_follow_selected_repository(reference_root, tmp_path):
    methods = _patched_scene_methods(reference_root, tmp_path)
    dino = tmp_path / "external-dino"
    checkpoints = dino / "checkpoints"
    checkpoints.mkdir(parents=True)
    (dino / "hubconf.py").write_text("")
    checkpoint = checkpoints / "dinov3_vitl16_pretrain-test.pth"
    checkpoint.write_bytes(b"path fixture; no model load")
    resolve_repo = methods.get("_resolve_dinov3_repo")
    resolve_weights = methods.get("_resolve_dinov3_weights")
    assert callable(resolve_repo) and callable(resolve_weights)

    class Encoder(SimpleNamespace):
        _resolve_dinov3_repo = resolve_repo
        resolve_weights_path = resolve_weights

    model = Encoder(repo_root=tmp_path / "pointworld", args=SimpleNamespace(dinov3_repo=str(dino)))
    assert model.resolve_weights_path(checkpoint.name) == str(checkpoint)
    assert model.resolve_weights_path("missing.pth") == str(checkpoint)
    checkpoint.unlink()
    with pytest.raises(ValueError, match=str(checkpoints)):
        model.resolve_weights_path("missing.pth")
    model.args.dinov3_from_full_checkpoint = True
    assert model.resolve_weights_path("missing.pth") is None
