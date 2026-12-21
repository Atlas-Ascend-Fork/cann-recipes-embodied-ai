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

"""Compare saved inference predictions on the released supervision mask, on CPU."""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch


def compare(public, optimized, batch):
    reference = public["scene_flows"].float()
    candidate = optimized["scene_flows"].float()
    target = batch["gt_scene_flows"].float()
    if reference.shape != candidate.shape or reference.shape != target.shape:
        raise ValueError("Both predictions and the target must have the same shape")
    if not all(torch.isfinite(value).all() for value in (reference, candidate, target)):
        raise ValueError("Predictions and targets must be finite")
    valid = (
        ~batch["scene_context_mask"].squeeze(-1).bool()
        & batch["scene_exists"].squeeze(-1).bool()
        & batch["scene_supervised_mask"].squeeze(-1).bool()
    )
    if not valid.any():
        raise ValueError("The batch has no supervised prediction points")
    difference = (candidate[valid] - reference[valid]).abs().flatten()
    record = {
        "shape": list(reference.shape),
        "mask": "~scene_context_mask & scene_exists & scene_supervised_mask",
        "supervised_points": int(valid.sum()),
        "absolute_difference": {
            "mean": float(difference.mean()),
            "p99": float(torch.quantile(difference, 0.99)),
            "max": float(difference.max()),
        },
        "scene_flow_epe": {},
        "scope": "Saved batch only; source coordinate units; no dataset accuracy claim",
    }
    for name, prediction in (("public", reference), ("optimized", candidate)):
        errors = torch.linalg.vector_norm(prediction - target, dim=-1)
        record["scene_flow_epe"][name] = {}
        for selection, mask in (
            ("all", valid),
            ("moved", valid & batch["scene_moved_mask"].squeeze(-1).bool()),
            ("static", valid & batch["scene_static_mask"].squeeze(-1).bool()),
        ):
            record["scene_flow_epe"][name][selection] = (
                float(errors[mask].mean()) if mask.any() else None
            )
    return record


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = compare(
        *[
            torch.load(path, map_location="cpu", weights_only=True)
            for path in (args.public, args.optimized, args.batch)
        ]
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    logging.info("%s", json.dumps(record, indent=2))
