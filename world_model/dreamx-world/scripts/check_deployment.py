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

"""Exercise installation, idempotence, local-edit refusal and write rollback.

Uses a temporary checkout; the supplied upstream worktree is never modified.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


class DeploymentChecks:
    """Exercise a recipe in an isolated checkout, including failure paths."""

    def __init__(self, upstream, directory):
        self.recipe = Path(__file__).resolve().parents[1]
        self.manifest = json.loads((self.recipe / "adaptor_manifest.json").read_text())
        self.installer = self.recipe / "adaptor_patches/apply.py"
        self.directory = directory
        self.source = directory / "source"
        self.git_executable = shutil.which("git")
        if self.git_executable is None:
            raise RuntimeError("Git must be installed and available on PATH")
        subprocess.run(
            [self.git_executable, "clone", "--shared", "--no-checkout", str(upstream), str(self.source)],
            check=True,
            capture_output=True,
        )
        self.git("checkout", "--detach", self.manifest["upstream"]["commit"])
        self.head = self.git("rev-parse", "HEAD")
        self.index_entries = self.git("ls-files", "--stage", "-z")
        self.owned = [self.source / item["path"] for item in self.manifest["files"]]
        self.owned.append(self.source / ".npu-adaptation.json")
        self.checks = []

    @staticmethod
    def expect_write_failure(module):
        try:
            module.main()
        except OSError as error:
            if str(error) != "injected installation failure":
                raise AssertionError("Unexpected installation error") from error
        else:
            raise AssertionError("Expected the injected failure")

    def git(self, *argv):
        return subprocess.check_output([self.git_executable, "-C", str(self.source), *argv], stderr=subprocess.STDOUT)

    def snapshot(self):
        return {
            str(path.relative_to(self.source)): (path.read_bytes(), path.stat().st_mode & 0o777)
            if path.exists()
            else None
            for path in self.owned
        }

    def apply(self, *flags, success=True):
        result = subprocess.run(
            [sys.executable, str(self.installer), "--source", str(self.source), *flags],
            capture_output=True,
            text=True,
        )
        if (result.returncode == 0) != success:
            raise AssertionError(result.stdout + result.stderr)
        return result

    def check_rollback(self):
        pristine = self.snapshot()
        if json.loads(self.apply("--check").stdout)["status"] != "ready" or self.snapshot() != pristine:
            raise AssertionError("Dry run changed the pristine checkout")
        self.checks.append("dry run leaves upstream files unchanged")
        spec = importlib.util.spec_from_file_location("recipe_installer", self.installer)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original_write = Path.write_bytes
        writes = 0

        def fail_once(path, data):
            nonlocal writes
            if path in self.owned:
                writes += 1
                if writes == 2:
                    raise OSError("injected installation failure")
            return original_write(path, data)

        with patch.object(sys, "argv", [str(self.installer), "--source", str(self.source)]):
            with patch.object(Path, "write_bytes", fail_once):
                self.expect_write_failure(module)
        if self.snapshot() != pristine:
            raise AssertionError("Rollback did not restore original bytes and modes")
        self.checks.append("partial write failure restores original bytes and modes")

    def check_install(self):
        self.apply()
        for item in self.manifest["files"]:
            if hashlib.sha256((self.source / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise AssertionError(f"Installed hash mismatch: {item['path']}")
        installed = self.snapshot()
        if json.loads(self.apply().stdout)["status"] != "already_applied" or self.snapshot() != installed:
            raise AssertionError("Reapplication changed installed files")
        self.checks.append("fresh replay and idempotent reapplication")
        return installed

    def check_dispatch(self):
        bin_dir = self.directory / "bin"
        bin_dir.mkdir()
        recorder = bin_dir / "python"
        recorder.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            'with open(os.environ["DISPATCH_RECORD"], "w") as stream:\n'
            '    json.dump({"argv": sys.argv[1:], "npu": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), '
            '"cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}, stream)\n'
        )
        recorder.chmod(0o755)
        for script, entry in [
            ("inference_ar_forcing.sh", "inference_ar_forcing.py"),
            ("inference_dreamx_5b.sh", "inference_dreamx5b.py"),
        ]:
            for selected, visible in [("npu", "4,5"), ("npu", None), ("cuda", "4,5")]:
                self.check_dispatch_case(bin_dir, script, entry, selected, visible)
        self.checks.append("native shell NPU/CUDA device dispatch and unset-device default; interpreter mocked")

    def check_dispatch_case(self, bin_dir, script, entry, selected, visible):
        record = self.directory / "dispatch.json"
        env = dict(
            os.environ,
            PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
            DREAMX_DEVICE=selected,
            CUDA_VISIBLE_DEVICES="-1",
            DISPATCH_RECORD=str(record),
        )
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        if visible is not None:
            env["ASCEND_RT_VISIBLE_DEVICES"] = visible
        # The upstream Cam script has no shebang or executable bit. Run a
        # temporary Bash entrypoint containing its unchanged, validated body.
        entrypoint = self.directory / script
        entrypoint.write_bytes(b"#!/bin/bash\n" + (self.source / script).read_bytes())
        entrypoint.chmod(0o755)
        subprocess.run([str(entrypoint)], cwd=self.source, env=env, capture_output=True, check=True)
        dispatched = json.loads(record.read_text())
        if dispatched["argv"][0] != entry:
            raise AssertionError("Wrong Python entrypoint")
        if selected == "npu":
            if dispatched["npu"] != (visible or "0") or dispatched["cuda"] != "-1":
                raise AssertionError("Incorrect NPU device dispatch")
        elif dispatched["cuda"] == "-1" or dispatched["npu"] != visible:
            raise AssertionError("Incorrect CUDA device dispatch")

    def check_refusal(self):
        for target in (self.owned[0], self.source / "README.md"):
            saved = target.read_bytes()
            target.write_bytes(saved + b"\nlocal edit\n")
            before = self.snapshot()
            self.apply(success=False)
            if self.snapshot() != before or target.read_bytes() != saved + b"\nlocal edit\n":
                raise AssertionError("Refusal changed local edits")
            target.write_bytes(saved)
        self.checks.append("local edits refused without overwriting files")
        if self.git("rev-parse", "HEAD") != self.head:
            raise AssertionError("Installation changed HEAD")
        # Git may refresh stat-cache bytes; compare staged paths, blobs and modes.
        if self.git("ls-files", "--stage", "-z") != self.index_entries:
            raise AssertionError("Installation changed staged entries")
        self.checks.append("installation and refusal preserve HEAD and staged entries")

    def check_staged_refusal(self, installed):
        self.git("add", self.manifest["files"][0]["path"])
        index = self.source / ".git/index"
        staged = index.read_bytes()
        self.apply(success=False)
        if index.read_bytes() != staged or self.snapshot() != installed:
            raise AssertionError("Refusal changed the staged index or installed files")
        self.checks.append("staged changes refused without changing the staged index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dreamx-deployment-") as directory:
        fixture = DeploymentChecks(args.source.resolve(), Path(directory))
        fixture.check_rollback()
        installed = fixture.check_install()
        fixture.check_dispatch()
        fixture.check_refusal()
        fixture.check_staged_refusal(installed)
    REPORT.info("%s", json.dumps({"status": "passed", "checks": fixture.checks}, indent=2))


if __name__ == "__main__":
    main()
