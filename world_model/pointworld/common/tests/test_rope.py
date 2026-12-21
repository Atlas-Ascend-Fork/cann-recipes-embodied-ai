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
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
import torch

from pointworld_ascend import Options, current_options, options_scope


@pytest.mark.parametrize("missing_module", ["pointworld_ascend", "pointworld_recipe_dependency"])
def test_patched_dino_optional_recipe_import(request, missing_module):
    patched = request.config.getoption("--dinov3-patched")
    if patched is None:
        pytest.skip("Pass --dinov3-patched for standalone DINO compatibility")
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys
        import torch

        class WithoutRecipe(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'pointworld_ascend':
                    name = sys.argv[2]
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)

        sys.meta_path.insert(0, WithoutRecipe())
        sys.path.insert(0, sys.argv[1])
        from dinov3.models.vision_transformer import DinoVisionTransformer
        torch.set_num_threads(1)
        model = DinoVisionTransformer(
            img_size=32, patch_size=16, embed_dim=32, depth=2,
            num_heads=2, pos_embed_rope_dtype='fp32',
        ).eval()
        model.init_weights()
        with torch.inference_mode():
            outputs = model.get_intermediate_layers(torch.zeros(1, 3, 32, 32), n=2)
        assert len(outputs) == 2
        assert all(output.shape == (1, 4, 32) for output in outputs)
        assert all(torch.isfinite(output).all() for output in outputs)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", program, str(patched.resolve()), missing_module],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if missing_module == "pointworld_ascend":
        assert completed.returncode == 0, completed.stdout + completed.stderr
    else:
        assert completed.returncode != 0
        assert f"ModuleNotFoundError: No module named {missing_module!r}" in completed.stderr


def _method(path, name):
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DinoVisionTransformer"
    )
    node = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    scope = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "List": List,
        "current_options": current_options,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    method = scope.get(name)
    assert callable(method), name
    return method


@pytest.mark.parametrize("training", [False, True])
def test_rope_reuse_preserves_original_tables_and_rng(request, load_reference, training):
    original = request.config.getoption("--dinov3-reference")
    patched = request.config.getoption("--dinov3-patched")
    if original is None or patched is None:
        pytest.skip("Pass both DINO source paths to check the actual patched model method")
    relative = Path("dinov3/layers/rope_position_encoding.py")
    native = load_reference(original / relative, "reference_rope")
    candidate = load_reference(patched / relative, "patched_rope")
    kwargs = dict(
        embed_dim=64,
        num_heads=1,
        dtype=torch.float32,
        shift_coords=0.2,
        jitter_coords=2.0,
        rescale_coords=1.7,
    )

    class Block:
        def __init__(self, trace):
            self.trace = trace

        def __call__(self, x, rope):
            self.trace.append(tuple(t.clone() for t in rope))
            return x + rope[0].mean() + rope[1].mean()

    models = []
    for root, module in [(original, native), (patched, candidate)]:
        trace = []
        rope = module.RopePositionEmbedding(**kwargs).train(training)
        model = SimpleNamespace(
            rope_embed=rope,
            blocks=[Block(trace) for _ in range(24)],
            prepare_tokens_with_masks=lambda x: (x, (3, 5)),
        )
        method = _method(
            root / "dinov3/models/vision_transformer.py", "_get_intermediate_layers_not_chunked"
        )
        torch.manual_seed(61)
        with options_scope(Options.optimized()):
            outputs = method(model, torch.zeros(1, 20, 64), n=24)
        rng_tail = torch.rand(7)
        models.append((trace, outputs, rng_tail))
    for a, b in zip(models[0][0], models[1][0]):
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    for a, b in zip(models[0][1], models[1][1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(models[0][2], models[1][2], rtol=0, atol=0)


def test_fused_rotary_value_and_backward(npu, request):
    patched = request.config.getoption("--dinov3-patched")
    if patched is None:
        pytest.skip("Pass --dinov3-patched for the fused rotary check")
    path = patched / "dinov3/layers/attention.py"
    tree = ast.parse(path.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("rope_rotate_half", "rope_apply")
    ]
    scope = {"torch": torch, "Tensor": torch.Tensor, "current_options": current_options}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    rope_apply = scope.get("rope_apply")
    assert callable(rope_apply)
    x = torch.randn(2, 4, 19, 64, device=npu, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    angle = torch.randn(19, 32, device=npu).repeat(1, 2)
    sin, cos = angle.sin(), angle.cos()
    with options_scope(Options()):
        original = rope_apply(x, sin, cos)
    with options_scope(Options.optimized()):
        candidate = rope_apply(y, sin, cos)
    torch.testing.assert_close(original.cpu(), candidate.cpu(), rtol=1e-6, atol=1e-6)
    original.sum().backward()
    candidate.sum().backward()
    torch.testing.assert_close(x.grad.cpu(), y.grad.cpu(), rtol=1e-6, atol=1e-6)
