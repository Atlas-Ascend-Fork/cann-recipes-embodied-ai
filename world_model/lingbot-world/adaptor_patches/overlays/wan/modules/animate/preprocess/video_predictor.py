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
# SAM2 is licensed under Apache License 2.0.
# Modified for explicit accelerator devices and portable hole filling.
from collections import OrderedDict

import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor as _SAM2VideoPredictor
from wan.npu_backend.preprocessing import fill_holes_in_mask_scores

from .sam_utils import load_video_frames, load_video_frames_v2


class SAM2VideoPredictor(_SAM2VideoPredictor):
    def __init__(self, fill_hole_area=0, *args, **kwargs):
        # Disable SAM2's CUDA-only fill. track_step fills once before mask offload.
        super().__init__(0, *args, **kwargs)
        self.portable_fill_hole_area = fill_hole_area

    def track_step(self, *args, **kwargs):
        output = super().track_step(*args, **kwargs)
        if self.portable_fill_hole_area > 0:
            output["pred_masks"] = fill_holes_in_mask_scores(output["pred_masks"], self.portable_fill_hole_area)
        return output

    @torch.inference_mode()
    def init_state(
        self,
        video_path,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        async_loading_frames=False,
        frame_names=None,
    ):
        """Initialize a inference state."""
        return self._load_state(
            load_video_frames, video_path, offload_video_to_cpu, offload_state_to_cpu, async_loading_frames, frame_names
        )

    @torch.inference_mode()
    def init_state_v2(
        self,
        frames,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        async_loading_frames=False,
        frame_names=None,
    ):
        """Initialize a inference state."""
        return self._load_state(
            load_video_frames_v2, frames, offload_video_to_cpu, offload_state_to_cpu, async_loading_frames, frame_names
        )

    def _load_state(self, loader, source, offload_video_to_cpu, offload_state_to_cpu, asynchronous, frame_names):
        images, height, width = loader(
            source,
            image_size=self.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            async_loading_frames=asynchronous,
            frame_names=frame_names,
            compute_device=self.device,
        )
        return self._init_loaded_state(images, height, width, offload_video_to_cpu, offload_state_to_cpu)

    def _init_loaded_state(
        self,
        images,
        video_height,
        video_width,
        offload_video_to_cpu,
        offload_state_to_cpu,
    ):
        # Keep the loader object (including its background thread) owned by state.
        inference_state = {
            "images": images,
            "num_frames": len(images),
            "offload_video_to_cpu": offload_video_to_cpu,
            "offload_state_to_cpu": offload_state_to_cpu,
            "video_height": video_height,
            "video_width": video_width,
            "device": self.device,
            "storage_device": torch.device("cpu") if offload_state_to_cpu else self.device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
        }
        self._get_image_feature(inference_state, frame_idx=0, batch_size=1)
        return inference_state
