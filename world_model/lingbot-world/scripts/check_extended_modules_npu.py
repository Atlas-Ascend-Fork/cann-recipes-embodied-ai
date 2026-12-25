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
"""NPU component checks using random small models and synthetic inputs.

No published weights are downloaded; these checks do not assess video quality.
"""

import argparse
import json
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from model_fixtures import make_animate, make_s2v, run_animate, run_s2v
from reporting import require, result_logger
from wan.modules.model import rope_params
from wan.npu_backend.segment_rotary import apply_segment_rope, precompute_segment_freqs

REPORT = result_logger(__name__)

# Synthetic media geometry shared by the preprocessing checks. The sizes are
# small probe values, not model resolutions.
VIDEO_HEIGHT, VIDEO_WIDTH = 32, 48
VIDEO_FRAMES = 3
VIDEO_FPS = 16
# Grey levels spaced far enough apart that a decoded frame can still be matched
# back to its source index after lossy H.264 encoding.
FRAME_BASE_LEVEL, FRAME_LEVEL_STEP = 40, 30
FRAME_LEVEL_TOLERANCE = 3
# The merge check writes a longer video than audio, so the merged file must keep
# the audio duration: 8000 samples at 16 kHz is half a second, which is
# MERGED_FRAMES frames at VIDEO_FPS.
MERGE_VIDEO_FRAMES = 16
AUDIO_SAMPLE_RATE = 16000
MERGE_AUDIO_SAMPLES = 8000
MERGED_FRAMES = MERGE_AUDIO_SAMPLES * VIDEO_FPS // AUDIO_SAMPLE_RATE
# SAM2 runs at a reduced image size so the tiny config fits; two frames are
# enough to exercise propagation and reset.
SAM_IMAGE_SIZE = 64
SAM_FRAMES = 2
# Square side the SAM2 frame loader resizes to. Deliberately independent of the
# source geometry above, so the loader is exercised with a real resize rather
# than a pass-through.
SAM_LOADER_IMAGE_SIZE = 32
# Square source frames, and the matching resolution_area, for the preprocessing
# pipeline probe. Unrelated to SAM_IMAGE_SIZE: this sizes the synthetic input,
# not a model.
FLOW_FRAME_SIZE = 64
# Background component area threshold, and SAM2's own hole-filling score.
SAM_HOLE_AREA = 4
SAM_DEFAULT_HOLE_AREA = 8  # Postprocessing default in sam2.build_sam.
SAM_HOLE_FILL_SCORE = 0.1


def finite(name, tensor, **context):
    """Require every element to be finite, then return the tensor's shape."""
    mask = tensor.isfinite()
    require(
        mask.all(),
        f"{name} produced non-finite values",
        shape=tuple(tensor.shape),
        non_finite_elements=int((~mask).sum()),
        **context,
    )
    return list(tensor.shape)


def segment():
    freqs = torch.cat([rope_params(128, 12), rope_params(128, 10), rope_params(128, 10)], -1)
    x = torch.randn(2, 10, 4, 32).bfloat16()
    gs = [
        [
            torch.tensor([[0, 0, 0]] * 2),
            torch.tensor([[1, 2, 2]] * 2),
            torch.tensor([[1, 2, 2]] * 2),
        ],
        [
            torch.tensor([[-2, 0, 0]] * 2),
            torch.tensor([[-1, 2, 2]] * 2),
            torch.tensor([[1, 2, 2]] * 2),
        ],
    ]
    from wan.modules.s2v.motioner import rope_apply as motion_freqs
    from wan.modules.s2v.s2v_utils import rope_precompute

    expected = rope_precompute(x, gs, freqs)
    actual = precompute_segment_freqs(x.npu(), gs, freqs)
    torch.testing.assert_close(actual.cpu(), torch.view_as_real(expected).float(), atol=1e-07, rtol=1e-06)
    reference = (
        torch.view_as_real(torch.view_as_complex(x.double().reshape(2, 10, 4, 16, 2)) * expected).flatten(-2).float()
    )
    rotated = apply_segment_rope(x.npu(), actual).cpu()
    torch.testing.assert_close(rotated, reference, atol=2e-06, rtol=1e-05)
    torch.testing.assert_close(
        motion_freqs(x.npu(), gs, freqs).cpu(),
        motion_freqs(x, gs, freqs),
        atol=0.016,
        rtol=0.01,
    )
    return float((rotated - reference).abs().max())


def face():
    from wan.modules.animate.face_blocks import attention

    q = torch.randn(2, 8, 4, 32).bfloat16()
    k = torch.randn(2, 7, 4, 32).bfloat16()
    v = torch.randn_like(k)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v.float().transpose(1, 2),
        )
        .transpose(1, 2)
        .flatten(2)
    )
    actual = attention(q.npu(), k.npu(), v.npu(), max_seqlen_q=8, batch_size=2).cpu().float()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    return list(actual.shape)


def vae():
    from wan.modules.vae2_2 import WanVAE_

    m = WanVAE_(dim=16, dec_dim=16, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1).eval().npu()
    x = torch.randn(1, 3, 5, 32, 32).npu()
    with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
        z = m.encode(x, [0, 1])
        y = m.decode(z, [0, 1])
    require(
        y.shape == x.shape,
        "The VAE round trip changed the video shape",
        decoded_shape=tuple(y.shape),
        input_shape=tuple(x.shape),
    )
    finite("VAE decode", y)
    return {"latent": list(z.shape), "output": list(y.shape)}


def animate(dtype=torch.float32):
    m = make_animate().eval().to(dtype=dtype).npu()
    y = run_animate(m)
    return finite("Animate backbone", y[0], dtype_argument=str(dtype))


def s2v(dtype=torch.float32):
    m = make_s2v(zero_timestep=True).eval().to(dtype=dtype).npu()
    y = run_s2v(m)
    return finite("S2V backbone", y[0], dtype_argument=str(dtype))


def motion():
    from wan.modules.s2v.motioner import FramePackMotioner, MotionerTransformers

    out = []
    for learned in (False, True):
        for tsm in (False, True):
            m = (
                MotionerTransformers(
                    dim=128,
                    ffn_dim=256,
                    num_heads=4,
                    num_layers=1,
                    motion_token_num=4,
                    trainable_token_pos_emb=learned,
                    enable_tsm=tsm,
                )
                .eval()
                .npu()
            )
            y = m([torch.randn(16, 4, 8, 8, device="npu")])
            out.append(finite("MotionerTransformers", y, learned_position=learned, tsm=tsm))
    m = FramePackMotioner(inner_dim=128, num_heads=4).eval().npu()
    for count in (0, 1, 2):
        (y, f) = m([torch.randn(16, 5, 16, 16, device="npu")], add_last_motion=count)
        finite("FramePackMotioner frequencies", f[0], add_last_motion=count)
        out.append(finite("FramePackMotioner", y[0], add_last_motion=count))
    return out


def clip():
    from wan.modules.animate.clip import VisionTransformer

    m = VisionTransformer(image_size=32, patch_size=8, dim=128, out_dim=64, num_heads=4, num_layers=2).eval().npu()
    y = m(torch.randn(1, 3, 32, 32, device="npu"))
    return finite("CLIP vision tower", y)


def temporal():
    from wan.modules.s2v.motioner import MotionerTransformers

    outputs = []
    for kind in ("SwinSelfAttention", "CasualSelfAttention"):
        m = (
            MotionerTransformers(
                dim=128,
                ffn_dim=256,
                num_heads=4,
                num_layers=1,
                motion_token_num=16,
                self_attn_block=kind,
            )
            .eval()
            .npu()
        )
        y = m([torch.randn(16, 4, 8, 8, device="npu")])
        outputs.append(finite("MotionerTransformers", y, self_attn_block=kind))
    return outputs


def audio_global():
    outputs = []
    for mode in ("attn_norm", "residual"):
        m = make_s2v(enable_adain=True, adain_mode=mode).eval().npu()
        y = run_s2v(m)
        outputs.append(finite("S2V with AdaIN", y[0], adain_mode=mode))
    return outputs


def xlm():
    from wan.modules.animate.xlm_roberta import XLMRoberta

    m = XLMRoberta(vocab_size=32, max_seq_len=32, dim=64, num_heads=4, num_layers=2).eval().npu()
    y = m(torch.tensor([[2, 3, 4, 1]], device="npu"))
    return finite("XLM-RoBERTa", y)


def check_video_round_trip(root, frames):
    """Write the synthetic frames, then read them back by index."""
    from wan.npu_backend.preprocessing import VideoReader, write_video

    write_video(root / "input.mp4", frames, VIDEO_FPS)
    reader = VideoReader(str(root / "input.mp4"))
    require(
        len(reader) == VIDEO_FRAMES and reader.get_avg_fps() == VIDEO_FPS,
        "The reader reports a different length or frame rate than was written",
        frames=len(reader),
        expected_frames=VIDEO_FRAMES,
        fps=reader.get_avg_fps(),
        expected_fps=VIDEO_FPS,
    )
    # A repeated index must be returned twice, in the order requested.
    requested = [VIDEO_FRAMES - 1, 0, VIDEO_FRAMES - 1]
    actual = reader.get_batch(requested)
    require(
        actual.shape == (len(requested), VIDEO_HEIGHT, VIDEO_WIDTH, 3),
        "The decoded batch does not have the requested geometry",
        actual_shape=actual.shape,
        expected_shape=(len(requested), VIDEO_HEIGHT, VIDEO_WIDTH, 3),
        requested_indices=requested,
    )
    np.testing.assert_array_equal(actual[0], actual[2])
    require(
        abs(actual[1].mean() - FRAME_BASE_LEVEL) < FRAME_LEVEL_TOLERANCE,
        "The decoded frame does not carry the grey level written at that index",
        requested_index=requested[1],
        decoded_mean=float(actual[1].mean()),
        expected_level=FRAME_BASE_LEVEL,
    )
    return reader


def check_hole_filling():
    """One background hole inside the area threshold and one above it."""
    from wan.npu_backend.preprocessing import fill_holes_in_mask_scores

    scores = torch.ones(2, 1, 8, 8)
    small, large = (slice(2, 4), slice(2, 4)), (slice(1, 6), slice(1, 6))
    scores[0, 0, small[0], small[1]] = -1
    scores[1, 0, large[0], large[1]] = -1
    filled = fill_holes_in_mask_scores(scores.npu(), SAM_HOLE_AREA).cpu()
    small_filled = filled[0, 0, small[0], small[1]]
    large_kept = filled[1, 0, large[0], large[1]]
    require(
        (small_filled == SAM_HOLE_FILL_SCORE).all(),
        "A hole within the area threshold was not filled with SAM2's score",
        hole_area=4,
        unique_values=sorted(set(small_filled.flatten().tolist())),
    )
    require(
        (large_kept == -1).all(),
        "A hole above the area threshold was filled instead of left alone",
        hole_area=25,
        unique_values=sorted(set(large_kept.flatten().tolist())),
    )


def preprocessing():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        m = check_pose_provider(root)
        frames = [
            np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), FRAME_BASE_LEVEL + i * FRAME_LEVEL_STEP, dtype=np.uint8)
            for i in range(VIDEO_FRAMES)
        ]
        reader = check_video_round_trip(root, frames)
        check_sam_loaders(root, frames)
        check_hole_filling()
        check_av_merge(root)
        return {
            "onnx_provider": m.session.get_providers(),
            "video_frames": len(reader),
            "sam_loaders": "CPU/NPU eager and asynchronous",
            "holes": "8-connected area threshold",
        }


def sam_track(m, state):
    """Prompt one centre point, propagate across the clip, then reset the state."""
    m.add_new_points_or_box(
        state,
        frame_idx=0,
        obj_id=1,
        points=np.array([[SAM_IMAGE_SIZE // 2, SAM_IMAGE_SIZE // 2]], dtype=np.float32),
        labels=np.array([1]),
    )
    out = list(m.propagate_in_video(state))
    require(
        len(out) == SAM_FRAMES,
        "Propagation did not yield one result per frame",
        results=len(out),
        expected_results=SAM_FRAMES,
    )
    for index, item in enumerate(out):
        finite("SAM2 mask logits", item[2], frame_index=index)
    masks = [x[2].cpu().clone() for x in out]
    m.reset_state(state)
    require(
        not state["obj_ids"] and not state["frames_tracked_per_obj"],
        "reset_state left tracking state behind",
        obj_ids=state["obj_ids"],
        tracked_objects=sorted(state["frames_tracked_per_obj"]),
    )
    return masks


def sam():
    from PIL import Image
    from wan.modules.animate.preprocess.sam_utils import build_sam2_video_predictor

    m = build_sam2_video_predictor(
        "sam2_hiera_t.yaml",
        device="npu",
        hydra_overrides_extra=[f"++model.image_size={SAM_IMAGE_SIZE}"],
    )
    require(
        m.portable_fill_hole_area == SAM_DEFAULT_HOLE_AREA and m.fill_hole_area == 0,
        "Expected portable hole filling only",
        portable_area=m.portable_fill_hole_area,
        cuda_area=m.fill_hole_area,
    )
    frames = [
        np.full((SAM_IMAGE_SIZE, SAM_IMAGE_SIZE, 3), 100 + i * 20, dtype=np.uint8) for i in range(SAM_FRAMES)
    ]
    with (
        tempfile.TemporaryDirectory() as temp,
        torch.autocast("npu", dtype=torch.bfloat16),
    ):
        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(Path(temp) / f"{i}.png")
        reference = sam_track(m, m.init_state_v2(frames, offload_video_to_cpu=True, offload_state_to_cpu=True))
        for offload in (False, True):
            arrays = m.init_state_v2(frames, offload_video_to_cpu=offload, offload_state_to_cpu=offload)
            compare_masks(reference, sam_track(m, arrays))
            for asynchronous in (False, True):
                check_sam_state(m, temp, offload, asynchronous, reference)
    return {
        "frames": SAM_FRAMES,
        "mask_shape": list(reference[-1].shape),
        "hole_filling": m.portable_fill_hole_area,
        "state_paths": "array/eager/async, CPU/NPU storage, track/reset: exact masks",
    }


def audio():
    import soundfile as sf
    from wan.modules.s2v.audio_encoder import AudioEncoder

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        make_audio_checkpoint(root)
        # One second of a synthetic tone at the encoder's sampling rate.
        samples = np.sin(np.arange(AUDIO_SAMPLE_RATE) * 0.03).astype("float32")
        sf.write(root / "input.wav", samples, AUDIO_SAMPLE_RATE)
        encoder = AudioEncoder(device="npu", model_id=str(root))
        encoder.model.eval()
        feat = encoder.extract_audio_feat(str(root / "input.wav"), return_all_layers=True)
        finite("Audio encoder features", feat)
        (bucket, n) = encoder.get_audio_embed_bucket(feat)
        finite("Audio embedding buckets", bucket, buckets=n)
        return {"features": list(feat.shape), "buckets": n}


def flux():
    from diffusers import FluxTransformer2DModel

    m = (
        FluxTransformer2DModel(
            in_channels=16,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=32,
            num_attention_heads=4,
            joint_attention_dim=64,
            pooled_projection_dim=32,
            axes_dims_rope=(8, 12, 12),
        )
        .eval()
        .npu()
    )
    with torch.autocast("npu", dtype=torch.bfloat16):
        y = m(
            hidden_states=torch.randn(1, 4, 16, device="npu"),
            encoder_hidden_states=torch.randn(1, 3, 64, device="npu"),
            pooled_projections=torch.randn(1, 32, device="npu"),
            timestep=torch.tensor([0.5], device="npu"),
            img_ids=torch.zeros(4, 3, device="npu"),
            txt_ids=torch.zeros(3, 3, device="npu"),
        ).sample
    return finite("FLUX transformer", y)


def bf16_backbones():
    return {"animate": animate(torch.bfloat16), "s2v": s2v(torch.bfloat16)}


def preprocessing_flow():
    """Real orchestration/video/pose geometry; pose, Flux and mask networks are fixtures."""

    from PIL import Image
    from wan.modules.animate.preprocess.process_pipepline import ProcessPipeline
    from wan.npu_backend.preprocessing import write_video

    results = []

    p = ProcessPipeline.__new__(ProcessPipeline)
    p.pose2d = PoseFixture()
    p.flux_kontext = FluxFixture()
    p.get_mask = mask_fixture
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        frames = [
            np.full((FLOW_FRAME_SIZE, FLOW_FRAME_SIZE, 3), 120 + i * 10, np.uint8) for i in range(VIDEO_FRAMES)
        ]
        write_video(root / "video.mp4", frames, VIDEO_FPS)
        Image.fromarray(frames[0]).save(root / "reference.png")
        for retarget, use_flux, replace in [
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (False, False, True),
        ]:
            out = root / f"{retarget}-{use_flux}-{replace}"
            out.mkdir()
            require(
                p(
                    str(root / "video.mp4"),
                    str(root / "reference.png"),
                    str(out),
                    resolution_area=[FLOW_FRAME_SIZE, FLOW_FRAME_SIZE],
                    fps=VIDEO_FPS,
                    retarget_flag=retarget,
                    use_flux=use_flux,
                    replace_flag=replace,
                ),
                "The preprocessing pipeline reported failure",
                case=out.name,
                outputs=sorted(path.name for path in out.iterdir()),
            )
            check_preprocessing_outputs(out, replace)
            results.append(
                {
                    "retarget": retarget,
                    "flux_fixture": use_flux,
                    "replace": replace,
                    "frames": VIDEO_FRAMES,
                }
            )
    return results


def checkpoints():
    """Local safetensors/config roundtrips, with random reduced-width models."""
    from wan.modules.animate.model_animate import WanAnimateModel
    from wan.modules.model import WanModel
    from wan.modules.model_fast import WanModelFast
    from wan.modules.s2v.model_s2v import WanModel_S2V

    options = dict(dim=128, ffn_dim=256, freq_dim=32, text_dim=4096, text_len=8, num_heads=4)
    reports = []
    for cls, kwargs in [
        (WanModel, dict(model_type="i2v", num_layers=2)),
        (WanModelFast, dict(model_type="i2v", num_layers=2)),
        (WanAnimateModel, dict(num_layers=5)),
        (
            WanModel_S2V,
            dict(
                num_layers=2,
                cond_dim=4,
                audio_dim=128,
                audio_inject_layers=[0],
                enable_motioner=False,
            ),
        ),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            model = cls(**options, **kwargs).eval()
            model.save_pretrained(tmp)
            restored = cls.from_pretrained(tmp, local_files_only=True)
            actual = restored.state_dict()
            for name, value in model.state_dict().items():
                torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
            reports.append(cls.__name__)
    return reports


CHECKS = {
    "operators": [segment, face, vae],
    "models": [animate, s2v, motion, clip, temporal, audio_global, xlm, bf16_backbones],
    "preprocessing": [preprocessing, sam, audio, flux, preprocessing_flow],
    "checkpoints": [checkpoints],
}


def check_pose_provider(root):
    import onnx
    from onnx import TensorProto, helper
    from wan.modules.animate.preprocess.pose2d import SimpleOnnxInference

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.save(model, root / "identity.onnx")
    m = SimpleOnnxInference(str(root / "identity.onnx"), device="npu")
    x = np.random.randn(1, 3, 8, 8).astype("float32")
    np.testing.assert_array_equal(m.session.run(None, {"x": x})[0], x)
    return m


def check_sam_loaders(root, frames):
    from PIL import Image
    from wan.modules.animate.preprocess.sam_utils import (
        load_video_frames,
        load_video_frames_v2,
    )

    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(root / f"{i}.jpg")
    for cpu in (False, True):
        (eager, h, w) = load_video_frames(
            str(root), SAM_LOADER_IMAGE_SIZE, cpu, compute_device=torch.device("npu:0")
        )
        (lazy, _, _) = load_video_frames(
            str(root),
            SAM_LOADER_IMAGE_SIZE,
            cpu,
            async_loading_frames=True,
            compute_device=torch.device("npu:0"),
        )
        torch.testing.assert_close(eager[2], lazy[2])
        require(
            (h, w) == (VIDEO_HEIGHT, VIDEO_WIDTH),
            "The loader reports a different source size than was written",
            offload_to_cpu=cpu,
            reported=(h, w),
            expected=(VIDEO_HEIGHT, VIDEO_WIDTH),
        )
        (arrays, _, _) = load_video_frames_v2(
            frames, SAM_LOADER_IMAGE_SIZE, cpu, compute_device=torch.device("npu:0")
        )
        expected_device = "cpu" if cpu else "npu"
        require(
            arrays.device.type == expected_device,
            "Frames were loaded onto the wrong device for this offload setting",
            offload_to_cpu=cpu,
            actual_device=str(arrays.device),
            expected_device=expected_device,
        )


def check_av_merge(root):
    import wave

    import av
    from wan.utils.utils import merge_video_audio, save_video

    save_video(
        torch.zeros(1, 3, MERGE_VIDEO_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH),
        str(root / "generated.mp4"),
        fps=VIDEO_FPS,
    )
    with wave.open(str(root / "audio.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(AUDIO_SAMPLE_RATE)
        tone = (np.sin(np.arange(MERGE_AUDIO_SAMPLES) * 0.1) * 10000).astype(np.int16)
        wav.writeframes(tone.tobytes())
    merge_video_audio(str(root / "generated.mp4"), str(root / "audio.wav"))
    with av.open(root / "generated.mp4") as container:
        audio_streams = len(container.streams.audio)
        require(
            audio_streams == 1,
            "The merged file does not carry exactly one audio stream",
            audio_streams=audio_streams,
        )
        decoded = len(list(container.decode(video=0)))
        require(
            decoded == MERGED_FRAMES,
            "The merged file was not truncated to the shorter audio stream",
            decoded_frames=decoded,
            expected_frames=MERGED_FRAMES,
        )


def make_audio_checkpoint(root):
    from transformers import (
        Wav2Vec2Config,
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForCTC,
        Wav2Vec2Processor,
    )

    (root / "vocab.json").write_text(json.dumps({"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "A": 5}))
    tokenizer = Wav2Vec2CTCTokenizer(str(root / "vocab.json"))
    processor = Wav2Vec2Processor(
        Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0,
            do_normalize=True,
            return_attention_mask=False,
        ),
        tokenizer,
    )
    processor.save_pretrained(root)
    m = Wav2Vec2ForCTC(
        Wav2Vec2Config(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            conv_dim=(16, 16, 16),
            conv_stride=(5, 4, 4),
            conv_kernel=(10, 8, 8),
            num_conv_pos_embedding_groups=4,
            vocab_size=6,
            mask_time_prob=0.0,
        )
    )
    m.save_pretrained(root)


class PoseFixture:
    @staticmethod
    def __call__(frames):
        result = []
        rng = np.random.default_rng(42)
        for frame in frames:
            meta = {"height": frame.shape[0], "width": frame.shape[1]}
            for name, n in [
                ("body", 20),
                ("left_hand", 21),
                ("right_hand", 21),
                ("face", 68),
            ]:
                points = np.column_stack([rng.uniform(0.3, 0.7, (n, 2)), np.ones(n)])
                meta["keypoints_" + name] = points
            result.append(meta)
        return result


class FluxFixture:
    @staticmethod
    def __call__(image, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(images=[image])


def mask_fixture(frames, *args):
    return [np.ones(frame.shape[:2], np.uint8) for frame in frames]


def compare_masks(reference, actual_masks):
    for expected, actual in zip(reference, actual_masks):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def run_check(check, results):
    try:
        with (
            torch.inference_mode(),
            torch.autocast("npu", dtype=torch.bfloat16),
        ):
            value = check()
        results.append(dict(check=check.__name__, status="passed", result=value))
        REPORT.info("%s", " ".join(str(value) for value in (check.__name__, "passed")))
    except Exception as exc:
        traceback.print_exc()
        results.append(dict(check=check.__name__, status="failed", error=str(exc)))
    torch.npu.empty_cache()


def check_sam_state(m, temp, offload, asynchronous, reference):
    state = m.init_state(
        temp,
        offload_video_to_cpu=offload,
        offload_state_to_cpu=offload,
        async_loading_frames=asynchronous,
        frame_names=[f"{index}.png" for index in range(SAM_FRAMES)],
    )
    expected_device = "cpu" if offload else "npu"
    require(
        state["storage_device"].type == expected_device,
        "Tracking state was stored on the wrong device for this offload setting",
        offload=offload,
        asynchronous=asynchronous,
        actual_device=str(state["storage_device"]),
        expected_device=expected_device,
    )
    compare_masks(reference, sam_track(m, state))


def check_preprocessing_outputs(out, replace):
    from wan.npu_backend.preprocessing import VideoReader

    names = ["src_face.mp4", "src_pose.mp4"] + (["src_bg.mp4", "src_mask.mp4"] if replace else [])
    for name in names:
        written = len(VideoReader(str(out / name)))
        require(
            written == VIDEO_FRAMES,
            "A preprocessing output does not have one frame per input frame",
            output=name,
            frames=written,
            expected_frames=VIDEO_FRAMES,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", choices=CHECKS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(42)
    results = []
    for group in args.group or CHECKS:
        for check in CHECKS[group]:
            run_check(check, results)
    payload = dict(
        status="passed" if all((r["status"] == "passed" for r in results)) else "failed",
        full_weights=False,
        checks=results,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    REPORT.info("%s", json.dumps(payload, indent=2))
    if payload["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
