#!/usr/bin/env python3
# Copyright 2026 DreamX-World NPU recipe contributors.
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

"""Verify the Conda environment, pinned packages and NPU availability."""

import argparse
import importlib.metadata as metadata
import json
import logging
import os
import sys
from pathlib import Path

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def requirement_lines(path):
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    ]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--framework-only", action="store_true", help="Check only the framework before installing model dependencies."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "environment.json").read_text())
    if sys.version_info[:2] != tuple(map(int, config["python"].split("."))):
        raise RuntimeError(f"Expected Python {config['python']}, found {sys.version.split()[0]}")
    if not (Path(sys.prefix) / "conda-meta").is_dir():
        raise RuntimeError("Activate the model's dedicated Conda environment.")
    expected = dict(line.split("==", 1) for line in requirement_lines(root / config["package_constraints"]))
    if args.framework_only:
        expected = {name: expected[name] for name in requirement_lines(root / "requirements-runtime.txt")}
    actual = check_versions(expected)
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
                "visible_npus": torch.npu.device_count(),
                "note": (
                    f"Package/import/device check only; confirm CANN {config['cann']} "
                    "and driver compatibility separately."
                ),
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
