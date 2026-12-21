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

"""Launch the released PointWorld trainer after explicit NPU initialization.

Example: torchrun --nproc-per-node=2 train_npu.py --pointworld /path/PointWorld
         --device npu --ascend-profile optimized [released training arguments]
"""

import argparse
import os
import runpy
import sys
from pathlib import Path


def main(entrypoint="train.py"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointworld", type=Path, required=True)
    parser.add_argument("--dinov3-repo", type=Path)
    args, remaining = parser.parse_known_args()
    import torch
    import torch_npu  # noqa: F401 -- explicit registration, no migration wrapper

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    root = args.pointworld.resolve()
    sys.path.insert(0, str(root))
    if args.dinov3_repo is not None:
        dinov3 = args.dinov3_repo.resolve()
        sys.path.insert(0, str(dinov3))
        remaining = ["--dinov3-repo", str(dinov3), *remaining]
    # Upstream resolves robot assets and default normalization paths from its root.
    # Pass absolute paths for external checkpoints, datasets and log directories.
    os.chdir(root)
    sys.argv = [str(root / entrypoint), *remaining]
    runpy.run_path(str(root / entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
