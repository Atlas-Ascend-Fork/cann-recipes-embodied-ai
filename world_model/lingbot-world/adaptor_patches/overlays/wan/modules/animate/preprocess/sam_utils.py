# Copyright (c) 2025. Your modifications here.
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

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified LingBot-World SAM2 frame loading for FP32 normalization and explicit devices.

import os

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor as _build_predictor
from sam2.utils.misc import AsyncVideoFrameLoader, _load_img_as_tensor
from tqdm import tqdm
from wan.runtime import DEVICE_TYPE


class _FP32AsyncVideoFrameLoader(AsyncVideoFrameLoader):
    """Match the eager FP32 path before transferring frames to an NPU."""

    def __getitem__(self, index):
        if self.exception is not None:
            raise RuntimeError("Failure in frame loading thread") from self.exception
        if self.images[index] is None:
            img, self.video_height, self.video_width = _load_img_as_tensor(self.img_paths[index], self.image_size)
            img = img.float()
            img = (img - self.img_mean) / self.img_std
            if not self.offload_video_to_cpu:
                img = img.to(self.compute_device, non_blocking=True)
            self.images[index] = img
        return self.images[index]


def _load_img_v2_as_tensor(img, image_size):
    img_pil = Image.fromarray(img.astype(np.uint8))
    img_np = np.array(img_pil.convert("RGB").resize((image_size, image_size)))
    if img_np.dtype == np.uint8:  # np.uint8 is expected for JPEG images
        img_np = img_np / 255.0
    else:
        raise RuntimeError(f"Unknown image dtype: {img_np.dtype}")
    img = torch.from_numpy(img_np).permute(2, 0, 1)
    video_width, video_height = img_pil.size  # the original video size
    return img, video_height, video_width


def normalize_frames(images, img_mean, img_std, offload_video_to_cpu, compute_device):
    if not offload_video_to_cpu:
        images = images.to(compute_device)
        img_mean = img_mean.to(compute_device)
        img_std = img_std.to(compute_device)
    # normalize by mean and std
    images -= img_mean
    images /= img_std
    return images


def frame_device(compute_device):
    compute_device = torch.device(compute_device or DEVICE_TYPE)
    if compute_device.type == "npu" and compute_device.index is None:
        compute_device = torch.device("npu", torch.npu.current_device())
    return compute_device


def load_video_frames(
    video_path,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    async_loading_frames=False,
    frame_names=None,
    compute_device=None,
):
    """
    Load the video frames from a directory of JPEG files ("<frame_index>.jpg" format).

    The frames are resized to image_size x image_size and are loaded to GPU if
    `offload_video_to_cpu` is `False` and to CPU if `offload_video_to_cpu` is `True`.

    You can load a frame asynchronously by setting `async_loading_frames` to `True`.
    """
    compute_device = frame_device(compute_device)
    if isinstance(video_path, str) and os.path.isdir(video_path):
        jpg_folder = video_path
    else:
        raise NotImplementedError("Only JPEG frames are supported at this moment")
    if frame_names is None:
        frame_names = [
            p for p in os.listdir(jpg_folder) if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG", ".png"]
        ]
        frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

    num_frames = len(frame_names)
    if num_frames == 0:
        raise RuntimeError(f"no images found in {jpg_folder}")
    img_paths = [os.path.join(jpg_folder, frame_name) for frame_name in frame_names]
    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]

    if async_loading_frames:
        loader = _FP32AsyncVideoFrameLoader if compute_device.type == "npu" else AsyncVideoFrameLoader
        lazy_images = loader(
            img_paths,
            image_size,
            offload_video_to_cpu,
            img_mean,
            img_std,
            compute_device=compute_device,
        )
        return lazy_images, lazy_images.video_height, lazy_images.video_width

    images = torch.zeros(num_frames, 3, image_size, image_size, dtype=torch.float32)
    for n, img_path in enumerate(tqdm(img_paths, desc="frame loading (JPEG)")):
        images[n], video_height, video_width = _load_img_as_tensor(img_path, image_size)
    images = normalize_frames(images, img_mean, img_std, offload_video_to_cpu, compute_device)
    return images, video_height, video_width


def load_video_frames_v2(
    frames,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    async_loading_frames=False,
    frame_names=None,
    compute_device=None,
):
    """
    Load the video frames from a directory of JPEG files ("<frame_index>.jpg" format).

    The frames are resized to image_size x image_size and are loaded to GPU if
    `offload_video_to_cpu` is `False` and to CPU if `offload_video_to_cpu` is `True`.

    You can load a frame asynchronously by setting `async_loading_frames` to `True`.
    """
    compute_device = frame_device(compute_device)
    num_frames = len(frames)
    if not num_frames:
        raise ValueError("Video has no frames")
    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]

    images = torch.zeros(num_frames, 3, image_size, image_size, dtype=torch.float32)
    for n, frame in enumerate(tqdm(frames, desc="video frame")):
        images[n], video_height, video_width = _load_img_v2_as_tensor(frame, image_size)
    images = normalize_frames(images, img_mean, img_std, offload_video_to_cpu, compute_device)
    return images, video_height, video_width


def build_sam2_video_predictor(
    config_file,
    ckpt_path=None,
    device=DEVICE_TYPE,
    mode="eval",
    hydra_overrides_extra=None,
    apply_postprocessing=True,
):
    overrides = ["++model._target_=wan.modules.animate.preprocess.video_predictor.SAM2VideoPredictor"]
    if torch.device(device).type == "npu":
        for kind in ("self_attention", "cross_attention"):
            overrides.append(
                f"++model.memory_attention.layer.{kind}._target_=wan.npu_backend.sam2.NPURoPEAttention"
            )
    if "/" not in config_file:
        config_file = "configs/sam2/" + config_file
    overrides.extend(hydra_overrides_extra or ())
    return _build_predictor(
        config_file,
        ckpt_path,
        device=device,
        mode=mode,
        hydra_overrides_extra=overrides,
        apply_postprocessing=apply_postprocessing,
    )
