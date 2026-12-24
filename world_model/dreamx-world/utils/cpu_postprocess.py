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

"""CPU Lab correction with independent frames parallelized within each chunk.

Keep the upstream float64/float32 conversions and reduction order. Chunk
references are computed from the previous chunk's corrected, float32 last frame.
No process-wide PyTorch or OpenCV thread settings are changed here.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
import torch


def can_parallelize(video, reference_frame, strength):
    """Only accelerate the native CPU FP32 inference contract."""
    return (
        video.device.type == "cpu"
        and video.dtype == torch.float32
        and not video.requires_grad
        and video.layout == torch.strided
        and video.ndim == 5
        and video.shape[-1] == 3
        and all(size > 0 for size in video.shape)
        and video.shape[1] > 1
        and 0.0 < strength <= 1.0
        and (
            reference_frame is None
            or (
                reference_frame.device.type == "cpu"
                and reference_frame.dtype == torch.float32
                and not reference_frame.requires_grad
                and reference_frame.layout == torch.strided
                and reference_frame.shape == video.shape[2:]
            )
        )
    )


def _lab_stats(frame):
    normalized = frame.astype(np.float64) / 255.0
    lab = cv2.cvtColor(normalized.astype(np.float32), cv2.COLOR_RGB2LAB)
    return lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))


def _correct_frame(frame, ref_mean, ref_std, strength):
    # Each worker owns its intermediates and writes one disjoint output frame.
    frame_np = frame.astype(np.float64) / 255.0
    frame_lab = cv2.cvtColor(frame_np.astype(np.float32), cv2.COLOR_RGB2LAB)
    f_mean = frame_lab.mean(axis=(0, 1))
    f_std = frame_lab.std(axis=(0, 1))
    corrected = frame_lab.copy()
    for ch in range(3):
        if f_std[ch] > 1e-6:
            corrected[:, :, ch] = (corrected[:, :, ch] - f_mean[ch]) * (ref_std[ch] / f_std[ch]) + ref_mean[ch]
        else:
            corrected[:, :, ch] = ref_mean[ch]
    corrected_rgb = np.clip(cv2.cvtColor(corrected, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    blended = (1.0 - strength) * frame_np + strength * corrected_rgb.astype(np.float64)
    frame[...] = (blended * 255.0).clip(0, 255)


def _process_batch(batch, global_mean, global_std, pool, strength):
    frames = batch.shape[0]
    mean, std = global_mean.copy(), global_std.copy()
    for start in [0] + list(range(9, frames, 12)):
        if start:
            mean, std = _lab_stats(batch[start - 1])
        end = min(frames, 9 if start == 0 else start + 12)
        correct = partial(_correct_frame, ref_mean=mean, ref_std=std, strength=strength)
        # Consume every future (including exceptions) before reading the
        # corrected boundary frame or starting the following chunk.
        for _ in pool.map(correct, batch[start:end]):
            pass


def postprocess_cpu(video, reference_frame, strength):
    # Native HWC tensors are often views of planar CHW storage. Allocate the
    # output once in interleaved order, without modifying the caller's tensor.
    processed = video.numpy().copy(order="C")
    reference = processed[0, 0] if reference_frame is None else reference_frame.numpy()
    global_mean, global_std = _lab_stats(reference)
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="dreamx-rgb") as pool:
        for batch in processed:
            _process_batch(batch, global_mean, global_std, pool, strength)
    np.clip(processed, 0, 255, out=processed)
    return torch.from_numpy(processed)
