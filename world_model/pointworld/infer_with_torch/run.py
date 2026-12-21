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

"""Run the run.py entry point with model-local Ascend adapters."""

import argparse
import runpy
import sys
from pathlib import Path


def main():
    if any(arg == "--mode" or arg.startswith("--mode=") for arg in sys.argv[1:]):
        argparse.ArgumentParser().error(
            "This entry point selects inference; use the separate workflow for other modes."
        )

    common = Path(__file__).resolve().parents[1] / "common"
    sys.path.insert(0, str(common))
    sys.argv[1:1] = ["--mode", "inference"]
    runpy.run_path(str(common / "run.py"), run_name="__main__")


if __name__ == "__main__":
    main()
