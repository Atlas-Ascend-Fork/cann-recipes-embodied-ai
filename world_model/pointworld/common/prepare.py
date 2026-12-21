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

"""Apply the PointWorld and DINO patches to clean, user-selected checkouts."""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from sdk_hilbert import DESTINATION, render_module

ROOT = Path(__file__).resolve().parent
# The locked PointWorld revision contains CRLF PTv3 files. Keep distributed
# patches LF-only and ignore whitespace differences in their context lines.
APPLY = ["apply", "--ignore-space-change"]
APPLY_FORWARD = [*APPLY, "--whitespace=error"]


def verify_revision(git, checkout, name, revision):
    """Reject an untested revision before either source tree is modified."""
    result = subprocess.run(
        [git, "rev-parse", "--show-toplevel", "HEAD"],
        cwd=checkout,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()
    if result.returncode or len(lines) != 2 or Path(lines[0]).resolve() != checkout:
        raise RuntimeError(f"{name}: {checkout} must be the root of a Git checkout")
    if lines[1] != revision:
        raise RuntimeError(
            f"{name}: expected revision {revision}, found {lines[1]}. "
            "Use the revision in sources.lock.json before preparing the recipe."
        )
    return lines[1]


def plan_patch(git, checkout, patch):
    """Check both trees before making any change; allow repeated invocation."""
    reverse = subprocess.run(
        [git, *APPLY, "--reverse", "--check", str(patch)],
        cwd=checkout,
        capture_output=True,
        text=True,
    )
    if reverse.returncode == 0:
        return False
    forward = subprocess.run(
        [git, *APPLY_FORWARD, "--check", str(patch)],
        cwd=checkout,
        capture_output=True,
        text=True,
    )
    if forward.returncode:
        raise RuntimeError(f"Patch does not match {checkout}:\n{forward.stderr}")
    return True


def install_module(path, contents):
    """Create the prepared module while respecting any file already at the destination."""
    created = False
    try:
        with path.open("xb") as output:
            created = True
            output.write(contents)
    except FileExistsError:
        if path.read_bytes() != contents:
            raise
    except OSError:
        if created:
            path.unlink()
        raise


def apply_preparation(git, pending, module_path, module):
    completed = []
    try:
        for directory, patch in pending:
            subprocess.run([git, *APPLY_FORWARD, str(patch)], cwd=directory, check=True)
            completed.append((directory, patch))
        install_module(module_path, module)
    except (OSError, subprocess.CalledProcessError):
        for directory, patch in reversed(completed):
            subprocess.run([git, *APPLY, "--reverse", str(patch)], cwd=directory, check=True)
        raise


def prepare(pointworld, dinov3, check_only=False, *, drivingsdk=None):
    git_path = shutil.which("git")
    if git_path is None:
        raise RuntimeError("Preparing PointWorld requires Git")
    git = str(Path(git_path).resolve())
    lock = json.loads((ROOT / "sources.lock.json").read_text(encoding="utf-8"))
    source = Path(pointworld).resolve()
    sdk = Path(drivingsdk or ROOT.parent / "sources/DrivingSDK").resolve()
    jobs = [
        (source, ROOT / "patches/pointworld.patch"),
        (Path(dinov3).resolve(), ROOT / "patches/dinov3-pointworld.patch"),
    ]
    revisions = [
        verify_revision(git, directory, name, lock[name]["revision"])
        for name, (directory, _) in zip(("pointworld", "dinov3"), jobs)
    ]
    pending = [(directory, patch) for directory, patch in jobs if plan_patch(git, directory, patch)]
    sdk_info = lock["drivingsdk_runtime"]
    sdk_revision = verify_revision(git, sdk, "DrivingSDK", sdk_info["revision"])
    module = render_module(git, source, revisions[0], sdk, sdk_revision, sdk_info["hilbert_patch"])
    module_path = source / DESTINATION
    installed = module_path.exists()
    if installed and module_path.read_bytes() != module:
        raise RuntimeError(f"Hilbert module differs from the pinned SDK source: {module_path}")
    if not check_only:
        apply_preparation(git, pending, module_path, module)
    return {
        "check_only": check_only,
        "hilbert": {
            "path": str(module_path),
            "source_revision": sdk_revision,
            "sha256": hashlib.sha256(module).hexdigest(),
            "already_installed": installed,
        },
        "patches": [
            {
                "checkout": str(directory),
                "revision": revision,
                "patch": patch.name,
                "sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
                "already_applied": (directory, patch) not in pending,
            }
            for (directory, patch), revision in zip(jobs, revisions)
        ],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointworld", type=Path, required=True)
    parser.add_argument("--dinov3", type=Path, required=True)
    parser.add_argument(
        "--drivingsdk", type=Path, help="Default: sources/DrivingSDK in this recipe"
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    result = prepare(args.pointworld, args.dinov3, args.check_only, drivingsdk=args.drivingsdk)
    logging.info("%s", json.dumps(result, indent=2))
