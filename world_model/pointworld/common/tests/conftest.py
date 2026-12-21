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

"""Use actual released source as the oracle; never download it inside tests."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption("--pointworld-reference", type=Path)
    parser.addoption("--pointworld-patched", type=Path)
    parser.addoption("--dinov3-reference", type=Path)
    parser.addoption("--dinov3-patched", type=Path)
    parser.addoption("--run-npu", action="store_true")
    parser.addoption(
        "--require-complete",
        action="store_true",
        help="Require pinned references and NPU execution; reject skips or deselected cases",
    )


def pytest_configure(config):
    if not config.getoption("--require-complete"):
        return
    if not config.getoption("--run-npu"):
        raise pytest.UsageError("--require-complete requires --run-npu")
    common = Path(__file__).resolve().parents[1]
    if [Path(arg).resolve() for arg in config.args] != [common / "tests"]:
        raise pytest.UsageError("--require-complete requires the entire recipe tests directory")
    if config.getoption("collectonly") or config.getoption("setuponly"):
        raise pytest.UsageError("--require-complete requires running the collected tests")
    if config.getoption("ignore") or config.getoption("ignore_glob"):
        raise pytest.UsageError("--require-complete does not allow excluding test paths")
    git_path = shutil.which("git")
    if git_path is None:
        raise pytest.UsageError("--require-complete requires Git")
    git = str(Path(git_path).resolve())
    lock = json.loads((common / "sources.lock.json").read_text())
    for option, source, patch_name in (
        ("--pointworld-reference", "pointworld", None),
        ("--pointworld-patched", "pointworld", "pointworld.patch"),
        ("--dinov3-reference", "dinov3", None),
        ("--dinov3-patched", "dinov3", "dinov3-pointworld.patch"),
    ):
        path = config.getoption(option)
        if path is None:
            raise pytest.UsageError(f"--require-complete requires {option}")
        revision = lock[source]["revision"]
        patch = None if patch_name is None else common / "patches" / patch_name
        verify_checkout(git, path.resolve(), revision, patch, option)


def verify_checkout(git, root, expected_revision, patch, option):
    try:
        top, revision = subprocess.check_output(
            [git, "rev-parse", "--show-toplevel", "HEAD"], cwd=root, text=True
        ).splitlines()
        if Path(top).resolve() != root or revision != expected_revision:
            raise pytest.UsageError(f"{option} must be the pinned checkout ({expected_revision})")
        if patch is None:
            subprocess.run([git, "diff", "--quiet", "HEAD"], cwd=root, check=True)
        else:
            subprocess.run(
                [git, "apply", "--reverse", "--check", "--ignore-space-change", str(patch)],
                cwd=root,
                check=True,
                capture_output=True,
            )
    except (OSError, subprocess.CalledProcessError) as exc:
        kind = "pristine" if patch is None else "patched"
        raise pytest.UsageError(f"{option} is not a verified {kind} checkout") from exc


def pytest_sessionfinish(session, exitstatus):
    if not session.config.getoption("--require-complete"):
        return
    reporter = session.config.pluginmanager.getplugin("terminalreporter")
    stats = reporter.stats if reporter is not None else {}
    incomplete = {
        key: len(stats.get(key, [])) for key in ("skipped", "deselected", "xfailed", "xpassed")
    }
    passed = len(stats.get("passed", []))
    if not passed or passed != session.testscollected or any(incomplete.values()):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        if reporter is not None:
            reporter.write_sep(
                "!",
                f"Required component validation: {passed}/{session.testscollected} passed; "
                f"{incomplete}",
            )


@pytest.fixture(scope="session")
def reference_root(request):
    root = request.config.getoption("--pointworld-reference")
    if root is None:
        pytest.skip("Pass --pointworld-reference to compare with released PointWorld")
    root = root.resolve()
    if not (root / "ptv3/ptv3.py").is_file():
        raise ValueError("--pointworld-reference must be a pristine released checkout")
    return root


@pytest.fixture(scope="session")
def load_reference():
    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture(scope="session")
def npu(request):
    if not request.config.getoption("--run-npu"):
        pytest.skip("Pass --run-npu on a reserved Ascend device")
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        pytest.fail("--run-npu was requested but no NPU is available")
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    return torch.device("npu:0")
