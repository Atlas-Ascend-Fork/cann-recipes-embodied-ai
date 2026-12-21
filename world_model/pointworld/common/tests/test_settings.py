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

"""Keep released configuration as the source of truth for the NPU recipe."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import configure_resident_data, require_optimizer_fastpaths, resolve_training_settings


@pytest.fixture
def patched_arguments(reference_root, load_reference, tmp_path):
    original = reference_root / "arguments.py"
    patched = tmp_path / "arguments.py"
    patched.write_bytes(original.read_bytes())
    patch = Path(__file__).resolve().parents[1] / "patches/pointworld.patch"
    subprocess.run(
        ["git", "apply", "--ignore-space-change", "--include=arguments.py", str(patch)],
        cwd=tmp_path,
        check=True,
    )
    return load_reference(patched, "patched_arguments")


def test_patch_preserves_all_original_argument_defaults(
    reference_root, load_reference, patched_arguments
):
    original = reference_root / "arguments.py"
    expected = load_reference(original, "reference_arguments").parse_args(skip_command_line=True)
    actual = patched_arguments.parse_args(skip_command_line=True)
    # The released -1 seed selects a fresh timestamp/PID seed on each call.
    for key, value in vars(expected).items():
        if key == "seed":
            continue
        if key == "og_args":
            for name, default in vars(value).items():
                assert getattr(actual.og_args, name) == default, name
        else:
            assert getattr(actual, key) == value, key
    settings, sources = resolve_training_settings(
        SimpleNamespace(learning_rate=None, weight_decay=None, clip_max_norm=None), actual
    )
    assert settings == dict(
        learning_rate=expected.base_lr,
        weight_decay=expected.weight_decay,
        clip_max_norm=expected.grad_clip_max_norm,
    )
    assert all(source.startswith("arguments.py:") for source in sources.values())


def test_dino_full_checkpoint_flag_requires_model_path(patched_arguments, monkeypatch):
    invocation = "import runpy, sys\nrunpy.run_path(sys.argv.pop(1))['parse_args']()"
    argv = ["--dinov3-from-full-checkpoint"]
    result = subprocess.run(
        [sys.executable, "-c", invocation, patched_arguments.__file__, *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert "--dinov3-from-full-checkpoint requires --model_path" in result.stderr
    monkeypatch.setattr(sys, "argv", ["train.py", *argv, "--model_path", "/test/model.pt"])
    args = patched_arguments.parse_args()
    assert args.dinov3_from_full_checkpoint and args.model_path == "/test/model.pt"


def test_runner_inherits_settings_and_keeps_explicit_overrides():
    config = SimpleNamespace(base_lr=0.003, weight_decay=0.04, grad_clip_max_norm=1.25)
    args = SimpleNamespace(learning_rate=None, weight_decay=0.07, clip_max_norm=None)
    settings, sources = resolve_training_settings(args, config)
    assert settings == dict(learning_rate=0.003, weight_decay=0.07, clip_max_norm=1.25)
    assert sources["weight_decay"] == "benchmark CLI"


def test_resident_runner_preserves_multidomain_normalization(tmp_path):
    config = SimpleNamespace(norm_stats_path="stats/droid_behavior")
    domains = {"domains": ["droid", "behavior"]}
    configure_resident_data(config, domains, [{"__domain__": ["behavior"]}], tmp_path)
    assert config.domains == ["droid", "behavior"]
    assert Path(config.norm_stats_path) == tmp_path / "stats/droid_behavior"


def test_resident_runner_rejects_batch_outside_checkpoint_domains(tmp_path):
    config = SimpleNamespace(norm_stats_path="stats/droid")
    with pytest.raises(ValueError, match="do not match checkpoint domains"):
        configure_resident_data(
            config, {"domains": ["droid"]}, [{"__domain__": ["behavior"]}], tmp_path
        )


@pytest.mark.parametrize(
    "change",
    [
        {"validated_clip_source": False},
        {"vector_norm_clips": 7, "native_clips": 1},
        {"fused_group_steps": 7},  # Includes a scaler-skipped update.
        {"fused_group_steps": 7, "native_group_steps": 1},
    ],
)
def test_optimizer_qualification_rejects_fallback_or_skipped_update(change):
    status = dict(
        validated_clip_source=True,
        validated_step_source=True,
        vector_norm_clips=8,
        fused_group_steps=8,
        native_clips=0,
        native_group_steps=0,
    )
    status.update(change)
    with pytest.raises(RuntimeError, match="did not execute every update"):
        require_optimizer_fastpaths(status, updates=8, groups=1)
