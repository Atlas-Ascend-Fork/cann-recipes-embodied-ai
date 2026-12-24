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

"""Run one native 81-frame example and measure request boundaries without profiler.

Run from the adapted upstream checkout. Model loading, RGB-ready inference,
and MP4 encoding are separate. No warmup, layer hooks or online FLOPs collection.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch_npu

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def ar_arguments(model_root, input_path, output):
    native_args = [
        "--config_path",
        "configs/dreamx-ar/causal_camera_forcing_5b.yaml",
        "--transformer_path",
        "configs/dreamx-ar",
        "--base_checkpoint_path",
        str(model_root / "DreamX-World-5B/model.safetensors"),
        "--data_path",
        str(input_path),
        "--output_folder",
        str(output),
        "--num_output_frames",
        "21",
        "--chunk_relative",
        "--color_correction_strength",
        "1.0",
    ]
    return native_args


def configure_native(variant, model_root, input_path, output):
    if variant == "ar":
        import inference_ar_forcing as native

        native_args = ar_arguments(model_root, input_path, output)
        save_name = "write_video"
    else:
        import inference_dreamx5b as native

        native_args = [
            "--config_path",
            "configs/wan2.2/wan_ti2v_5b.yaml",
            "--transformer_path",
            str(model_root / "DreamX-World-5B-Cam"),
            "--input_dir",
            str(input_path),
            "--output_dir",
            str(output),
            "--sample_size",
            "704",
            "1280",
            "--video_length",
            "81",
            "--num_inference_steps",
            "50",
            "--guidance_scale",
            "3.0",
            "--weight_dtype",
            "bfloat16",
            "--cam_method",
            "prope",
            "--add_control_adapter",
        ]
        save_name = "save_videos_grid"
    common = ["--model_name", str(model_root / "DreamX-World-Components"), "--seed", "42", "--fps", "16"]
    sys.argv = [native.__file__, *common, *native_args]
    return native, save_name


def run_timed(native, save_name, input_path, result):
    original_load = json.load
    original_save = getattr(native, save_name)
    request_start = None
    setup_start = time.perf_counter()

    def load_input(stream, *positional, **keywords):
        nonlocal request_start
        if Path(getattr(stream, "name", "")).resolve() == input_path.resolve():
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            request_start = time.perf_counter()
            result["setup_seconds"] = request_start - setup_start
        return original_load(stream, *positional, **keywords)

    def save_video(*positional, **keywords):
        if not (request_start is not None):
            raise AssertionError("Check failed: request_start is not None")
        torch.npu.synchronize()
        ready = time.perf_counter()
        result["inference_seconds"] = ready - request_start
        result["peak_allocated_bytes"] = torch.npu.max_memory_allocated()
        value = original_save(*positional, **keywords)
        result["encoding_seconds"] = time.perf_counter() - ready
        result["request_through_mp4_seconds"] = time.perf_counter() - request_start
        return value

    json.load = load_input
    setattr(native, save_name, save_video)
    try:
        native.main()
    finally:
        json.load = original_load
        setattr(native, save_name, original_save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["ar", "cam"], required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*.mp4")):
        parser.error("Use an output directory without existing videos")
    model_root = args.model_root.resolve()
    input_path = Path(__file__).with_name("input.json")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.npu.set_device(0)
    native, save_name = configure_native(args.variant, model_root, input_path, output)
    result = dict(
        variant=args.variant,
        frames=81,
        width=1280,
        height=704,
        playback_fps=16,
        seed=42,
        torch_threads=4,
        warmup_requests=0,
        profiler=False,
        timing_scope="Input JSON read through output passed to the native video writer; "
        "excludes model setup and video encoding",
        settings={
            "latent_frames": 21,
            "rollouts": 7,
            "denoise_steps_per_rollout": 4,
            "chunk_relative": True,
            "color_correction_strength": 1.0,
        }
        if args.variant == "ar"
        else {"denoise_steps": 50, "guidance_scale": 3.0, "sampler": "Flow", "shift": 3.0},
    )
    run_timed(native, save_name, input_path, result)
    result["generation_fps"] = result["frames"] / result["inference_seconds"]
    result["mean_seconds_per_frame"] = result["inference_seconds"] / result["frames"]
    result["videos"] = [path.name for path in output.glob("*.mp4")]
    if not (len(result["videos"]) == 1):
        raise AssertionError("Check failed: len(result['videos']) == 1")
    (output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    REPORT.info("%s", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
