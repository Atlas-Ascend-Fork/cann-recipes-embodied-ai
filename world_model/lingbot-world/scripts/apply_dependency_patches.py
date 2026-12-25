#!/usr/bin/env python3
# Copyright 2026 LingBot-World NPU recipe contributors.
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

# SPDX-License-Identifier: Apache-2.0
"""Apply/check the exact pinned Diffusers FLUX constructor fix."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import subprocess
from pathlib import Path

from reporting import result_logger

REPORT = result_logger(__name__)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "dependency_patches"
    spec = json.loads((folder / "manifest.json").read_text())
    distribution = metadata.distribution(spec["package"])
    if distribution.version != spec["version"]:
        raise RuntimeError("Dependency patch requires the exact pinned package version")
    root = Path(distribution.locate_file("")).resolve()
    target = root / spec["file"]
    patch = folder / spec["patch"]
    if digest(patch) != spec["patch_sha256"]:
        raise RuntimeError("Dependency patch digest mismatch")
    actual = digest(target)
    if actual == spec["sha256"]:
        REPORT.info("%s", "Pinned Diffusers FLUX fix: verified")
        return
    if actual != spec["upstream_sha256"]:
        raise RuntimeError("Unknown Diffusers source; refusing to overwrite local changes")
    if args.check:
        raise RuntimeError("Apply the pinned Diffusers fix with scripts/apply_dependency_patches.py")
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=root, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    if digest(target) != spec["sha256"]:
        raise RuntimeError("Patched dependency digest mismatch")
    REPORT.info("%s", "Pinned Diffusers FLUX fix: applied")


if __name__ == "__main__":
    main()
