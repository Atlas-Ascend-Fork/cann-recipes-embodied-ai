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

# SPDX-License-Identifier: Apache-2.0
"""Explicit external-backend selection and portable SAM2 postprocessing."""

import warnings

import torch

# Encoder settings that reproduce the replaced upstream commands. They are
# container/codec parameters only and do not alter model preprocessing output.
#
# libx264's own default CRF. The replaced moviepy `write_videofile` path passed
# neither -crf nor -b:v, so the encoder default applied; keeping it here keeps
# the preprocessing videos at the quality the upstream path produced.
H264_DEFAULT_CRF = 23
# Upstream passes a float fps; av.add_stream needs an exact rate, so the float
# is converted to a Fraction with a bounded denominator.
FPS_DENOMINATOR_LIMIT = 100000
# Upstream merge_video_audio ran ffmpeg with `-c:a aac -b:a 192k`.
AAC_BIT_RATE = 192000
# ffmpeg derived the output layout from the input; PyAV needs an explicit name
# for the common channel counts and falls back to the input layout otherwise.
CHANNEL_LAYOUT_NAMES = {1: "mono", 2: "stereo"}
# SAM2's own hole-filling score: sam2.utils.misc.fill_holes_in_mask_scores
# replaces detected holes with this fixed positive logit.
SAM2_HOLE_FILL_SCORE = 0.1


def write_video(path, frames, fps, *, crf=H264_DEFAULT_CRF):
    """Encode RGB preprocessing outputs as H.264/yuv420p using the runtime PyAV."""
    from fractions import Fraction

    import av
    import numpy as np

    with av.open(str(path), "w") as container:
        rate = Fraction(str(fps)).limit_denominator(FPS_DENOMINATOR_LIMIT)
        stream = container.add_stream("libx264", rate=rate)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf)}
        for pixels in frames:
            frame = av.VideoFrame.from_ndarray(np.asarray(pixels, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def stream_duration(container, stream):
    import av

    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return container.duration / av.time_base
    raise ValueError("Input stream duration is unavailable")


def remux_packets(video, vs, out_video, output, stop):
    for packet in video.demux(vs):
        if packet.dts is None or packet.pts is None:
            continue
        if float(packet.pts * packet.time_base) < stop:
            packet.stream = out_video
            output.mux(packet)


def encode_audio(audio, aus, out_audio, output, stop):
    import av

    resampler = av.AudioResampler(format="fltp", layout=out_audio.layout, rate=out_audio.rate)
    for frame in audio.decode(aus):
        if frame.time is not None and frame.time >= stop:
            break
        for converted in resampler.resample(frame):
            for packet in out_audio.encode(converted):
                output.mux(packet)
    for packet in out_audio.encode():
        output.mux(packet)


def merge_video_audio(video_path, audio_path):
    """Remux video with AAC audio up to the shorter stream, without a CLI binary."""
    import os
    import tempfile
    from pathlib import Path

    import av

    target = Path(video_path)
    fd, temporary = tempfile.mkstemp(suffix=target.suffix, dir=target.parent)
    os.close(fd)
    try:
        with (
            av.open(video_path) as video,
            av.open(audio_path) as audio,
            av.open(temporary, "w") as output,
        ):
            vs, aus = video.streams.video[0], audio.streams.audio[0]

            stop = min(stream_duration(video, vs), stream_duration(audio, aus))
            out_video = output.add_stream_from_template(vs)
            out_audio = output.add_stream("aac", rate=aus.codec_context.sample_rate)
            channels = len(aus.codec_context.layout.channels)
            out_audio.layout = CHANNEL_LAYOUT_NAMES.get(channels, aus.codec_context.layout.name)
            out_audio.bit_rate = AAC_BIT_RATE
            remux_packets(video, vs, out_video, output, stop)
            encode_audio(audio, aus, out_audio, output, stop)
        os.replace(temporary, video_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class VideoReader:
    """CPU PyAV reader for preprocessing, including duplicate sampled indices.

    PyAV has ARM64 wheels in the runtime; Decord's published wheels do not.
    Frames are decoded only for the requested batch, in one sequential pass.
    """

    def __init__(self, path):
        import av

        self.path = path
        self.timestamps = []
        with av.open(path) as container:
            stream = container.streams.video[0]
            self.fps = float(stream.average_rate)
            for frame in container.decode(stream):
                self.timestamps.append(float(frame.time))
        if not self.timestamps:
            raise ValueError("Video has no decoded frames")

    def __len__(self):
        return len(self.timestamps)

    def get_avg_fps(self):
        return self.fps

    def get_frame_timestamp(self, index):
        index %= len(self)
        start = self.timestamps[index]
        end = self.timestamps[index + 1] if index + 1 < len(self) else start + 1 / self.fps
        return start, end

    def get_batch(self, indices):
        import av
        import numpy as np

        indices = [int(i) for i in indices]
        if not indices or min(indices) < 0 or max(indices) >= len(self):
            raise IndexError("Invalid video frame indices")
        requested = set(indices)
        frames = {}
        with av.open(self.path) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in requested:
                    frames[i] = frame.to_ndarray(format="rgb24")
                if i >= max(requested):
                    break
        return np.stack([frames[i] for i in indices])


def onnx_providers(device, available):
    device = torch.device(device)
    name = {"cuda": "CUDAExecutionProvider", "npu": "CANNExecutionProvider"}.get(device.type)
    if name in available:
        if device.index is None and device.type == "npu":
            index = torch.npu.current_device()
        elif device.index is None and device.type == "cuda":
            index = torch.cuda.current_device()
        else:
            index = device.index or 0
        return [(name, {"device_id": index}), "CPUExecutionProvider"]
    if name:
        warnings.warn(
            f"{name} is unavailable; pose/detection ONNX inference uses CPUExecutionProvider.",
            stacklevel=2,
        )
    return ["CPUExecutionProvider"]


def fill_holes_in_mask_scores(mask, max_area):
    """Keep SAM2's 8-connected small-background-component filling semantics.

    The upstream CUDA extension is used on CUDA. NPU uses CPU connected
    components and returns scores on the original device, without disabling
    hole filling or changing its threshold.
    """
    if mask.device.type == "cuda":
        from sam2.utils.misc import fill_holes_in_mask_scores as upstream

        return upstream(mask, max_area)
    import cv2
    import numpy as np

    background = (mask <= 0).cpu().numpy().astype(np.uint8)
    holes = np.zeros_like(background, dtype=bool)
    for i in range(background.shape[0]):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(background[i, 0], connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        holes[i, 0] = (labels > 0) & (areas[labels] <= max_area)
    return torch.where(torch.from_numpy(holes).to(mask.device), SAM2_HOLE_FILL_SCORE, mask)
