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

"""Export one CPU batch from the released PointWorld DROID dataloader."""

import argparse
import os
import random
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pointworld", type=Path, required=True, help="Prepared PointWorld checkout"
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Released Small/DROID checkpoint"
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="DROID WebDataset root")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True, help="New .pt file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    return args


def build_export_config(checkpoint_path, data_dir):
    import numpy as np
    import torch
    from arguments import parse_args as model_args
    from pointworld.checkpoint_contract import (
        apply_model_contract_to_args,
        read_checkpoint_contract,
    )

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model_contract, data_contract = read_checkpoint_contract(
        checkpoint, context="DROID batch export"
    )
    del checkpoint
    if data_contract["domains"] != ["droid"]:
        raise ValueError("Batch export requires a DROID-only checkpoint")

    config = model_args(skip_command_line=True)
    apply_model_contract_to_args(config, model_contract, context="DROID batch export")
    config.device = "cpu"
    config.domains = ["droid"]
    config.data_dirs = [str(data_dir)]
    config.batch_size = 1
    config.num_workers = 0
    config.eval_num_workers = 0
    config.seed = 42
    config.deterministic_data = True
    config.deterministic_train = True
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    return config


def main():
    args = parse_args()
    source = args.pointworld.resolve()
    checkpoint_path = args.checkpoint.resolve()
    data_dir = args.data_dir.resolve()
    output = args.output.resolve()

    import torch

    sys.path.insert(0, str(source))
    os.chdir(source)
    from dataset_components.dataloader import build_dataloader

    config = build_export_config(checkpoint_path, data_dir)
    loader, _ = build_dataloader(config, mode=args.split, override_splits=args.split)
    if loader is None:
        raise ValueError(f"No DROID {args.split} shards in {data_dir}")
    batch = next(iter(loader), None)
    if batch is None:
        raise ValueError(f"No DROID {args.split} samples in {data_dir}")
    with output.open("xb") as stream:
        torch.save(batch, stream)


if __name__ == "__main__":
    main()
