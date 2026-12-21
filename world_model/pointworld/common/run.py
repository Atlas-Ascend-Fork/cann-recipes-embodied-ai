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

"""Run full PointWorld forward or real training updates on resident batches.

The caller supplies a released full checkpoint and preprocessed collated batch
files from PointWorld's dataloader. No checkpoint, observation, or input is
downloaded or synthesized by this runner. Data loading/H2D is outside timing.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.nn import Module

    from pointworld_ascend.config import Options

# This runner's resident-batch measurement protocol, not paper/model settings.
# Warmup excludes first-call setup; threads bound CPU work and the seed makes
# comparisons repeatable. Override these values for the target measurement.
DEFAULT_WARMUP = 5
DEFAULT_ITERATIONS = 20
DEFAULT_THREADS = 4
DEFAULT_SEED = 919


@dataclass(frozen=True)
class ResidentWorkload:
    model: Module
    batches: list[dict]
    options: Options
    config: argparse.Namespace
    model_contract: dict
    data_contract: dict


def require_optimizer_fastpaths(status, updates, groups):
    """Reject a compatibility fallback when qualifying optimized training."""
    expected_counts = {
        "vector_norm_clips": updates,
        "fused_group_steps": updates * groups,
        "native_clips": 0,
        "native_group_steps": 0,
    }
    executed = status or {}
    sources_validated = executed.get("validated_clip_source") and executed.get(
        "validated_step_source"
    )
    counts_match = all(executed.get(name) == count for name, count in expected_counts.items())
    if not sources_validated or not counts_match:
        raise RuntimeError(f"Required optimizer fast paths did not execute every update: {status}")


def resolve_training_settings(args, config):
    """Read the released parser's defaults unless explicitly overridden here."""
    fields = {
        "learning_rate": "base_lr",
        "weight_decay": "weight_decay",
        "clip_max_norm": "grad_clip_max_norm",
    }
    values = {}
    sources = {}
    for name, upstream_name in fields.items():
        override = getattr(args, name)
        values[name] = getattr(config, upstream_name) if override is None else override
        sources[name] = f"arguments.py:{upstream_name}" if override is None else "benchmark CLI"
    return values, sources


def configure_resident_data(config, data_contract, batches, pointworld):
    """Preserve the checkpoint's domains and normalization selection."""
    observed = {domain for batch in batches for domain in batch["__domain__"]}
    expected = list(data_contract["domains"])
    if not observed or not observed.issubset(expected):
        raise ValueError(
            f"Batch domains {sorted(observed)} do not match checkpoint domains {expected}"
        )
    config.domains = expected
    stats = Path(config.norm_stats_path)
    if not stats.is_absolute():
        stats = pointworld.resolve() / stats
    config.norm_stats_path = str(stats)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointworld", type=Path, required=True)
    parser.add_argument("--dinov3", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--profile", choices=["public", "optimized"], default="optimized")
    parser.add_argument("--mode", choices=["inference", "train"], default="inference")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--learning-rate", type=float, help="Default: released --base_lr")
    parser.add_argument("--weight-decay", type=float, help="Default: released --weight_decay")
    parser.add_argument(
        "--clip-max-norm", type=float, help="Default: released --grad_clip_max_norm"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-prediction", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--require-optimizer-fastpaths",
        action="store_true",
        help="Fail unless every training update uses validated fused AdamW and vector-norm clipping",
    )
    args = parser.parse_args()
    if args.require_optimizer_fastpaths and (args.mode != "train" or args.profile != "optimized"):
        parser.error("--require-optimizer-fastpaths requires --mode train --profile optimized")
    if args.warmup < 0 or args.iterations < 1 or args.threads < 1:
        parser.error("warmup must be nonnegative; iterations/threads must be positive")
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.save_prediction:
        if args.save_prediction.exists():
            parser.error("--save-prediction must be a new file")
        if args.save_prediction.resolve() == args.output.resolve():
            parser.error("prediction and JSON output must use different paths")
    return args


def configure_npu(args):
    import torch

    if torch.device(args.device).type != "npu":
        raise ValueError("This example runs on Ascend; use released PointWorld for CUDA")

    torch.set_num_threads(args.threads)
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.npu.config.allow_internal_format = False


def load_workload(args):
    import torch

    sys.path[:0] = [str(args.pointworld.resolve()), str(args.dinov3.resolve())]
    from arguments import parse_args as model_args
    from pointworld.base import BaseModel
    from pointworld.checkpoint_contract import (
        apply_model_contract_to_args,
        read_checkpoint_contract,
    )

    from pointworld_ascend import Options, configure
    from pointworld_ascend.checkpoint import load_released_state

    options = Options() if args.profile == "public" else Options.optimized()
    # The Namespace allowlist matches the released full PointWorld checkpoint.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    batches = [torch.load(path, map_location="cpu", weights_only=True) for path in args.batch]
    config = model_args(skip_command_line=True)
    # Restore the canonical model/data contract before constructing the model.
    contract, data_contract = read_checkpoint_contract(
        checkpoint, context="released PointWorld checkpoint"
    )
    apply_model_contract_to_args(config, contract, context="released PointWorld checkpoint")
    config.device = args.device
    config.distributed = False
    config.disable_compile = True
    config.dinov3_repo = str(args.dinov3.resolve())
    config.dinov3_from_full_checkpoint = True
    configure_resident_data(config, data_contract, batches, args.pointworld)
    data_info = {
        "robot_features_dim": batches[0]["robot_features"].shape[-1],
        "scene_features_dim": batches[0]["scene_features"].shape[-1],
    }
    model = BaseModel(config, data_info)
    load_released_state(model, checkpoint["model"])
    del checkpoint
    configure(model, options)
    model.to(args.device).train(args.mode == "train")
    # Each call uses a current supplied batch, including all masks and cameras.
    batches = [
        {
            key: value.to(args.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        for batch in batches
    ]
    return ResidentWorkload(model, batches, options, config, contract, data_contract)


def create_training_components(args, model, settings):
    if args.mode != "train":
        return None, None

    from torch_npu.npu.amp import GradScaler

    from pointworld_ascend.optimizer import make_optimizer

    optimizer = make_optimizer(
        model,
        settings["learning_rate"],
        settings["weight_decay"],
        optimized=args.profile == "optimized",
    )
    # Match training/trainer.py, including scaling/unscaling under BF16.
    return optimizer, GradScaler()


def training_step(model, batch, optimizer, scaler, max_norm):
    import torch

    # The public and optimized fused optimizers retain combined gradient storage.
    optimizer.zero_grad(set_to_none=False)
    with torch.autocast("npu", dtype=torch.bfloat16):
        output = model(batch, training=True)
        loss, metrics = model.loss_fn(output, batch, training=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    from pointworld_ascend.optimizer import clip_grad_norm

    norm = clip_grad_norm(optimizer, model, max_norm)
    scaler.step(optimizer)
    scaler.update()
    return output, loss, norm, metrics


def run_iterations(args, model, batches, optimizer, scaler, clip_max_norm):
    import torch

    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    times = []
    losses = []
    output = None
    for index in range(args.warmup + args.iterations):
        batch = batches[index % len(batches)]
        torch.npu.synchronize()
        start = time.perf_counter()
        if optimizer is None:
            with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
                output = model(batch, training=False)
        else:
            output, loss, norm, metrics = training_step(
                model, batch, optimizer, scaler, clip_max_norm
            )
        torch.npu.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        if optimizer is not None:
            value = float(loss.detach().cpu())
            if not torch.isfinite(loss.detach()) or not torch.isfinite(norm):
                raise FloatingPointError("Non-finite loss or gradient norm")
            if index >= args.warmup:
                losses.append(value)
        if index >= args.warmup:
            times.append(elapsed)
        # Drop autograd graphs before starting the next batch.
        if optimizer is not None:
            del loss, metrics
    return output, times, losses


def validate_result(args, model, output, optimizer):
    import torch

    if not torch.isfinite(output["scene_flows"]).all():
        raise FloatingPointError("Non-finite scene prediction")
    if optimizer is None:
        return None, None

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    weights_finite = bool(torch.stack([torch.isfinite(p).all() for p in trainable]).all().cpu())
    gradients_finite = bool(
        torch.stack([torch.isfinite(p.grad).all() for p in trainable if p.grad is not None])
        .all()
        .cpu()
    )
    if not weights_finite or not gradients_finite:
        raise FloatingPointError("Non-finite trainable weights or gradients after update")
    if args.require_optimizer_fastpaths:
        require_optimizer_fastpaths(
            optimizer.pointworld_fastpath_status,
            args.warmup + args.iterations,
            len(optimizer.param_groups),
        )
    return weights_finite, gradients_finite


def training_record(optimizer, settings, sources):
    training = optimizer is not None
    groups = None
    boundary = "full forward"
    if training:
        keys = ("lr", "weight_decay", "betas", "eps", "amsgrad")
        groups = [{key: group[key] for key in keys} for group in optimizer.param_groups]
        boundary = (
            "zero_grad + full forward + released loss/all metrics + scaled backward + "
            "unscale + clip + AdamW update + scaler update"
        )
    return {
        "learning_rate": settings["learning_rate"] if training else None,
        "weight_decay": settings["weight_decay"] if training else None,
        "clip_max_norm": settings["clip_max_norm"] if training else None,
        "training_setting_sources": sources if training else None,
        "optimizer_class": type(optimizer).__qualname__ if training else None,
        "optimizer_groups": groups,
        "grad_scaler": "torch_npu.npu.amp.GradScaler" if training else None,
        "optimizer_fastpaths": getattr(optimizer, "pointworld_fastpath_status", None),
        "boundary": boundary,
    }


def effective_config(config):
    names = (
        "ptv3_size",
        "ptv3_patch_size",
        "predictor_dim",
        "grid_size",
        "max_scene_points",
        "max_robot_points",
        "depth_threshold",
        "norm_stats_path",
        "domains",
        "huber_delta",
        "confidence_thres",
        "disable_compile",
    )
    return {name: getattr(config, name) for name in names}


def write_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    summary = {key: record.get(key) for key in ("model", "mode", "profile", "median_ms", "mean_ms")}
    logging.info("%s", json.dumps(summary))


def main(args):
    import torch
    import torch_npu  # Registers the NPU device before configure_npu.

    configure_npu(args)
    workload = load_workload(args)
    model, batches, config = workload.model, workload.batches, workload.config
    settings, sources = resolve_training_settings(args, config)
    optimizer, scaler = create_training_components(args, model, settings)
    output, times, losses = run_iterations(
        args, model, batches, optimizer, scaler, settings["clip_max_norm"]
    )
    weights_finite, gradients_finite = validate_result(args, model, output, optimizer)
    if args.save_prediction:
        torch.save(
            {key: value.detach().cpu() for key, value in output.items() if torch.is_tensor(value)},
            args.save_prediction,
        )
    record = {
        "model": "PointWorld",
        "mode": args.mode,
        "profile": args.profile,
        "options": asdict(workload.options),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "threads": args.threads,
        "seed": args.seed,
        "checkpoint_model_contract": workload.model_contract,
        "checkpoint_data_contract": workload.data_contract,
        "effective_config": effective_config(config),
        "batch_sizes": [int(batch["scene_flows"].shape[0]) for batch in batches],
        "times_ms": times,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "losses": losses,
        "peak_allocated_bytes": torch.npu.max_memory_allocated(),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_weights_finite": weights_finite,
        "gradients_finite": gradients_finite,
        "optimizer_fastpaths_required": args.require_optimizer_fastpaths,
        "excludes": "loading, initial H2D, model construction; no graph capture is used",
    }
    record.update(training_record(optimizer, settings, sources))
    write_record(args.output, record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main(parse_args())
