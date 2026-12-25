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
"""Verify the CANN toolkit, Conda environment, pinned packages and NPU access."""

import argparse
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
from pathlib import Path

from reporting import result_logger

REPORT = result_logger(__name__)

# The toolkit records its version in an arch-specific install descriptor under
# ASCEND_HOME_PATH, for example
# /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info
TOOLKIT_INFO_GLOB = "*/ascend_toolkit_install.info"
TOOLKIT_VERSION_KEY = "version"


def check_cann(expected):
    """Return the installed CANN version after checking it matches the recipe."""
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home or not Path(home).is_dir():
        raise RuntimeError(
            "ASCEND_HOME_PATH is not set to a CANN installation. "
            f"Source the toolkit's set_env.sh for CANN {expected} first (found: {home!r})."
        )
    descriptors = sorted(Path(home).glob(TOOLKIT_INFO_GLOB))
    versions = {}
    for descriptor in descriptors:
        for line in descriptor.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == TOOLKIT_VERSION_KEY:
                versions[str(descriptor)] = value.strip()
    if not versions:
        raise RuntimeError(
            f"Could not determine the CANN version: no {TOOLKIT_INFO_GLOB} under {home} "
            f"declares a {TOOLKIT_VERSION_KEY}. Expected CANN {expected}."
        )
    mismatched = {path: found for path, found in versions.items() if found != expected}
    if mismatched:
        raise RuntimeError(
            f"This recipe is validated against CANN {expected}, but the loaded toolkit reports "
            + ", ".join(f"{found} ({path})" for path, found in mismatched.items())
            + ". Load the matching toolkit, or update environment.json if you intend to run "
            "on another version and accept that it is unvalidated."
        )
    return next(iter(versions.values()))


def check_versions(expected):
    actual = {}
    errors = []
    for name, version in expected.items():
        try:
            actual[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: missing (expected {version})")
            continue
        if actual[name].split("+")[0] != version:
            errors.append(f"{name}: expected {version}, found {actual[name]}")
    if errors:
        raise RuntimeError("Package version check failed:\n" + "\n".join(errors))
    return actual


def report_devices(actual, config, cann):
    import torch
    import torch_npu  # noqa: F401
    import torchaudio  # noqa: F401
    import torchvision  # noqa: F401

    if not torch.npu.is_available():
        raise RuntimeError("NPU is unavailable. Load the matching CANN set_env.sh and check driver access.")
    REPORT.info(
        "%s",
        json.dumps(
            {
                "status": "passed",
                "python": sys.version.split()[0],
                "conda_prefix": sys.prefix,
                "packages": actual,
                "cann_environment": os.environ.get("ASCEND_HOME_PATH"),
                "cann_version": cann,
                "expected_cann_version": config["cann"],
                "visible_npus": torch.npu.device_count(),
                "note": "Toolkit version, package, import and device check; driver compatibility is not checked.",
            },
            indent=2,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--framework-only",
        action="store_true",
        help="Check only the framework before installing model dependencies.",
    )
    parser.add_argument(
        "--cann-only",
        action="store_true",
        help="Check only the loaded CANN toolkit, before the environment exists.",
    )
    args = parser.parse_args()
    config = json.loads((Path(__file__).resolve().parents[1] / "environment.json").read_text())
    cann = check_cann(config["cann"])
    if args.cann_only:
        REPORT.info("%s", json.dumps({"status": "passed", "cann_version": cann}))
        return
    if sys.version_info[:2] != tuple(map(int, config["python"].split("."))):
        raise RuntimeError(f"Expected Python {config['python']}, found {sys.version.split()[0]}")
    if not (Path(sys.prefix) / "conda-meta").is_dir():
        raise RuntimeError("Activate the model's dedicated Conda environment.")
    root = Path(__file__).resolve().parents[1]
    expected = dict(
        line.split("==", 1)
        for line in (root / "constraints-npu.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )
    if args.framework_only:
        names = [
            line.strip()
            for line in (root / "requirements-runtime.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        expected = {name: expected[name] for name in names}
    actual = check_versions(expected)
    if not args.framework_only:
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/apply_dependency_patches.py"),
                "--check",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    report_devices(actual, config, cann)


if __name__ == "__main__":
    main()
