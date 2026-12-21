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

"""Prepare the public DrivingSDK Hilbert encoder for the PointWorld checkout."""

import ast
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

DESTINATION = Path("ptv3/serialization/ascend_hilbert.py")
SDK_MODULE = "pointcept/models/utils/serialization/default.py"
ENTRY_POINTS = {"triton_encode_hilbert", "encode_hilbert_kernel"}


def hilbert_patch(sdk_patch):
    """Select the serialization file from the SDK's multi-file Pointcept patch."""
    marker = b"diff --git "
    signature = f"a/{SDK_MODULE} b/{SDK_MODULE}".encode()
    sections = sdk_patch.split(marker)
    for section in sections[1:]:
        if section.splitlines()[0] == signature:
            return marker + section
    raise ValueError(f"DrivingSDK patch does not contain {SDK_MODULE}")


def hilbert_functions(source):
    """Keep the two upstream definitions verbatim, including the Triton decorator."""
    lines = source.splitlines(keepends=True)
    functions = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef) or node.name not in ENTRY_POINTS:
            continue
        line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
        start = line - 1
        stop = node.end_lineno
        functions[node.name] = "".join(lines[start:stop])
    if functions.keys() != ENTRY_POINTS:
        raise ValueError("DrivingSDK patch did not produce both Hilbert functions")
    return "\n\n".join(functions.values())


def render_module(git, pointworld, pointworld_revision, drivingsdk, sdk_revision, patch_path):
    """Materialize the pinned SDK patch without applying unrelated Pointcept changes."""
    origin = "ptv3/serialization/default.py"
    original = subprocess.check_output(
        [git, "show", f"{pointworld_revision}:{origin}"], cwd=pointworld
    )
    sdk_patch = subprocess.check_output(
        [git, "show", f"{sdk_revision}:{patch_path}"], cwd=drivingsdk
    )
    notice = subprocess.check_output(
        [git, "show", f"{sdk_revision}:LICENSE"], cwd=drivingsdk, encoding="utf-8"
    )
    with TemporaryDirectory() as directory:
        reference = Path(directory) / "serialization/default.py"
        reference.parent.mkdir()
        reference.write_bytes(original)
        subprocess.run(
            [git, "apply", "-p4", "--ignore-space-change"],
            cwd=directory,
            input=hilbert_patch(sdk_patch),
            check=True,
            capture_output=True,
        )
        functions = hilbert_functions(reference.read_text(encoding="utf-8"))

    license_header = "\n".join(f"# {line}" if line else "#" for line in notice.splitlines())
    provenance = f"# Source: Ascend/DrivingSDK {sdk_revision}, {patch_path}\n"
    imports = (
        "import torch\nimport triton\nimport triton.language as tl\nfrom torch import Tensor\n"
    )
    return (provenance + license_header + "\n\n" + imports + "\n\n" + functions).encode("utf-8")
