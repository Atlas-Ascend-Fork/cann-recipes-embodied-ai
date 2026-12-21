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

"""Exercise revision checks and real Git patch application on tiny repositories."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import prepare as preparation


def git(root, *args):
    git_path = shutil.which("git")
    if git_path is None:
        raise RuntimeError("Patch preparation tests require Git")
    return subprocess.check_output(
        [str(Path(git_path).resolve()), *args], cwd=root, text=True
    ).strip()


def init_checkout(root):
    root.mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")
    git(root, "config", "user.name", "Patch test")
    git(root, "config", "user.email", "patch-test@example.invalid")


def sdk_fixture(root):
    from sdk_hilbert import SDK_MODULE

    init_checkout(root)
    patch_path = "model_examples/PointTransformerV3/Ptv3.patch"
    patch = root / patch_path
    patch.parent.mkdir(parents=True)
    patch.write_text(
        f"""diff --git a/{SDK_MODULE} b/{SDK_MODULE}
--- a/{SDK_MODULE}
+++ b/{SDK_MODULE}
@@ -1 +1,8 @@
 import torch
+
+def triton_encode_hilbert(xyz, num_bits, trans=False):
+    return xyz
+
+@triton.jit
+def encode_hilbert_kernel(xyz):
+    pass
""",
        encoding="utf-8",
        newline="\n",
    )
    (root / "LICENSE").write_text("SDK test license notice\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-qm", "SDK fixture")
    return {"revision": git(root, "rev-parse", "HEAD"), "hilbert_patch": patch_path}


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    common = tmp_path / "common"
    (common / "patches").mkdir(parents=True)
    lock = {}
    roots = []
    for name, filename in [
        ("pointworld", "pointworld.patch"),
        ("dinov3", "dinov3-pointworld.patch"),
    ]:
        root = tmp_path / name
        init_checkout(root)
        if name == "pointworld":
            default = root / "ptv3/serialization/default.py"
            default.parent.mkdir(parents=True)
            default.write_bytes(b"import torch\n")
        (root / "module.py").write_bytes(
            b"value = 1\r\n" if name == "pointworld" else b"value = 1\n"
        )
        git(root, "add", ".")
        git(root, "commit", "-qm", "reference")
        lock[name] = {"revision": git(root, "rev-parse", "HEAD")}
        (common / "patches" / filename).write_text(
            "--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
        )
        roots.append(root)
    lock["drivingsdk_runtime"] = sdk_fixture(tmp_path / "sources/DrivingSDK")
    (common / "sources.lock.json").write_text(json.dumps(lock))
    monkeypatch.setattr(preparation, "ROOT", common)
    return roots, lock


def test_pinned_patches_are_checked_and_idempotent(checkouts):
    roots, lock = checkouts
    hilbert = roots[0] / "ptv3/serialization/ascend_hilbert.py"
    checked = preparation.prepare(*roots, check_only=True)
    assert not any(item["already_applied"] for item in checked["patches"])
    assert not hilbert.exists()
    assert all((root / "module.py").read_text() == "value = 1\n" for root in roots)
    preparation.prepare(*roots)
    repeated = preparation.prepare(*roots)
    assert repeated["hilbert"]["already_installed"]
    code = hilbert.read_text(encoding="utf-8")
    assert "# SDK test license notice" in code
    assert "@triton.jit\ndef encode_hilbert_kernel" in code
    assert all(item["already_applied"] for item in repeated["patches"])
    assert all((root / "module.py").read_text() == "value = 2\n" for root in roots)
    assert [item["revision"] for item in repeated["patches"]] == [
        lock[name]["revision"] for name in ("pointworld", "dinov3")
    ]


def test_wrong_second_revision_leaves_first_tree_unchanged(checkouts):
    roots, _ = checkouts
    git(roots[1], "commit", "--allow-empty", "-qm", "untested revision")
    with pytest.raises(RuntimeError, match="dinov3: expected revision"):
        preparation.prepare(*roots)
    assert all((root / "module.py").read_text() == "value = 1\n" for root in roots)


def test_unapplicable_second_patch_leaves_first_tree_unchanged(checkouts):
    roots, _ = checkouts
    (roots[1] / "module.py").write_text("unrelated = 3\n")
    with pytest.raises(RuntimeError, match="Patch does not match"):
        preparation.prepare(*roots)
    assert (roots[0] / "module.py").read_text() == "value = 1\n"
