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
"""Apply the NPU patch and overlays to a pinned upstream checkout."""

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
        raise ValueError(f"Unsafe recipe path: {relative}")
    target = root / path
    current = target
    while current != root:
        if current.is_symlink():
            raise ValueError(f"Refusing symlink: {current}")
        current = current.parent
    if target.exists() and not target.is_file():
        raise ValueError(f"Expected file: {target}")
    return target


def git_runner(source):
    executable = shutil.which("git")
    if executable is None:
        raise RuntimeError("Git executable is required")

    def git(*argv, **kwargs):
        env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
        env.update(kwargs.pop("env", {}))
        result = subprocess.run([executable, "-C", str(source), *argv], capture_output=True, env=env, **kwargs)
        if result.returncode:
            raise RuntimeError(result.stderr.decode().strip())
        return result

    return git


def source_state(source, manifest, git):
    if Path(git("rev-parse", "--show-toplevel").stdout.decode().strip()).resolve() != source:
        raise ValueError("--source must be the root of the upstream Git worktree")
    head = git("rev-parse", "HEAD").stdout.decode().strip()
    if head != manifest["upstream"]["commit"]:
        raise ValueError(f"Wrong upstream commit: expected {manifest['upstream']['commit']}, got {head}")
    if git("diff", "--cached", "--name-only").stdout:
        raise ValueError("Staged changes exist; use a separate upstream checkout")
    entries = manifest["files"]
    if len({i["path"] for i in entries}) != len(entries):
        raise ValueError("Duplicate manifest paths")
    known = {i["path"] for i in entries}
    dirty = set(git("diff", "--name-only", "-z").stdout.decode().strip("\0").split("\0")) - {""}
    if dirty - known:
        raise ValueError(f"Unrelated tracked edits exist: {sorted(dirty - known)}")
    actual = {}
    for item in entries:
        target = safe_path(source, item["path"])
        actual[item["path"]] = digest(target.read_bytes()) if target.exists() else None
    current = {i["path"]: i["sha256"] for i in entries}
    upstream = {i["path"]: i.get("upstream_sha256") for i in entries}
    states = [("already_applied", current), ("ready", upstream)]
    state = next((label for label, expected in states if actual == expected), None)
    if state is None:
        changed = [p for p, value in actual.items() if value != current.get(p)]
        raise ValueError(f"Unknown or partially patched source; refusing to overwrite local edits: {sorted(changed)}")
    return head, entries, known, state


def replay_payloads(recipe, manifest, entries, known, git):
    # Always reconstruct patch results from the pinned HEAD in a private index.
    payloads = {}
    with tempfile.TemporaryDirectory(prefix="npu-patch-check-") as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))
        git("read-tree", "HEAD", env=env)
        for item in manifest["patches"]:
            path = safe_path(recipe, item["path"])
            if digest(path.read_bytes()) != item["sha256"]:
                raise ValueError(f"Patch checksum mismatch: {path}")
            git("apply", "--unidiff-zero", "--cached", str(path), env=env)
        patch_paths = set(
            git("diff", "--cached", "--name-only", "-z", "HEAD", env=env).stdout.decode().strip("\0").split("\0")
        ) - {""}
        if patch_paths - known:
            raise ValueError(f"Patch writes undeclared paths: {sorted(patch_paths - known)}")
        for item in entries:
            payloads[item["path"]] = replay_entry(recipe, item, git, env)
    return payloads


def install_payloads(source, entries, payloads, manifest, head, raw):
    backups = {}
    stamp = safe_path(source, ".npu-adaptation.json")
    for path in [safe_path(source, p) for p in payloads] + [stamp]:
        backups[path] = (path.read_bytes(), path.stat().st_mode & 0o777) if path.exists() else None
    try:
        for item in entries:
            path = safe_path(source, item["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            data = payloads.get(item["path"])
            if data is None:
                raise ValueError(f"Missing payload: {path}")
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
            path.chmod(int(item["mode"], 8))
        stamp.write_text(
            json.dumps(
                {
                    "model": manifest["model"],
                    "upstream_commit": head,
                    "manifest_sha256": digest(raw),
                },
                indent=2,
            )
            + "\n"
        )
    except Exception:
        for path, backup in backups.items():
            if backup is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(backup[0])
                path.chmod(backup[1])
        raise


def replay_entry(recipe, item, git, env):
    path = item["path"]
    if item.get("upstream_sha256"):
        upstream_data = git("show", f"HEAD:{path}").stdout
        if digest(upstream_data) != item["upstream_sha256"]:
            raise ValueError(f"Upstream checksum mismatch: {path}")
    if item["kind"] == "overlay":
        data = safe_path(recipe, item.get("source", path)).read_bytes()
    else:
        data = git("show", f":{path}", env=env).stdout
    if digest(data) != item["sha256"]:
        raise ValueError(f"Replayed payload checksum mismatch: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate replay and source state without writes",
    )
    args = parser.parse_args()
    recipe = Path(__file__).resolve().parents[1]
    raw = (recipe / "adaptor_manifest.json").read_bytes()
    manifest = json.loads(raw)
    source = args.source.resolve(strict=True)
    if source == recipe:
        raise ValueError("Use a separate pinned upstream checkout, not the recipe directory")

    git = git_runner(source)
    head, entries, known, state = source_state(source, manifest, git)
    payloads = replay_payloads(recipe, manifest, entries, known, git)
    if args.check:
        REPORT.info(
            "%s",
            json.dumps(
                {
                    "status": state,
                    "files": len(entries),
                    "writes": False,
                    "patch_replay": "passed",
                }
            ),
        )
        return
    install_payloads(source, entries, payloads, manifest, head, raw)
    REPORT.info(
        "%s",
        json.dumps(
            {
                "status": "already_applied" if state == "already_applied" else "applied",
                "previous_state": state,
                "model": manifest["model"],
                "files": len(entries),
            }
        ),
    )


if __name__ == "__main__":
    main()
