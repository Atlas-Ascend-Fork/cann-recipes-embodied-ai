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

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from model_fixtures import camera_model_fixture
from models.wan_transformer3d import Wan2_2Transformer3DModel
from wan.npu_backend import parallel as p
from wan.npu_backend.attention import attention

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)

parser = argparse.ArgumentParser()
parser.add_argument("--ulysses", type=int, required=True)
parser.add_argument("--ring", type=int, required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--fsdp", action="store_true")
args = parser.parse_args()
torch.set_num_threads(2)
device = p.set_devices(args.ulysses, args.ring)
torch.manual_seed(42)
rank, size = dist.get_rank(), dist.get_world_size()
checks = []
with torch.no_grad():
    for batch in (1, 2):
        q, k, v = [torch.randn(batch, 32 * size, 8, 32, dtype=torch.bfloat16).to(device) for _ in range(3)]
        expected = attention(q, k, v)
        actual = p.XFuserLongContextAttention()(
            None, query=q.chunk(size, 1)[rank], key=k.chunk(size, 1)[rank], value=v.chunk(size, 1)[rank]
        )
        expected = expected.chunk(size, 1)[rank]
        torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.03)
        checks.append({"kind": "attention", "batch": batch, "max_abs": float((actual - expected).abs().max())})
    model = camera_model_fixture(Wan2_2Transformer3DModel)
    model = model.to(device)
    from wan.npu_backend.rotary import rope_apply

    freqs = torch.view_as_real(model.freqs).float().to(device)
    grids = torch.tensor([[3, 2, 5], [2, 2, 5]], device=device)
    rotary_input = torch.randn(2, 32, 4, 32, dtype=torch.bfloat16, device=device)
    # Broadcast rank-zero random input; NPU RNG streams have rank-specific seeds.
    dist.broadcast(rotary_input, src=0)
    expected = rope_apply(rotary_input, grids, freqs).chunk(size, 1)[rank]
    actual = p.rope_apply_sharded(rotary_input.chunk(size, 1)[rank], grids, freqs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    checks.append({"kind": "ragged_rope_padding", "max_abs": 0.0})
    parallel_model = copy.deepcopy(model)
    parallel_model.enable_multi_gpus_inference()
    if args.fsdp:
        from dist.fsdp import shard_model

        parallel_model = shard_model(parallel_model, device_id=device)
    for batch in (1, 2):
        x = torch.randn(batch, 4, 4, 4, 4, dtype=torch.bfloat16).to(device)
        context = torch.randn(batch, 8, 32, dtype=torch.bfloat16).to(device)
        t = torch.full((batch, 16), 500.0, dtype=torch.bfloat16, device=device)
        view = torch.eye(4).repeat(batch, 16, 1, 1).bfloat16().to(device)
        view[:, :, 0, 3] = torch.linspace(0, 0.1, 16, device=device)
        camera = {"viewmats": view, "K": torch.eye(3, device=device).repeat(batch, 16, 1, 1).bfloat16()}
        with torch.autocast("npu", dtype=torch.bfloat16):
            expected = model(x, t, context, seq_len=16, y_camera=camera)
            actual = parallel_model(x, t, context, seq_len=16, y_camera=camera)
        torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.03)
        checks.append({"kind": "cam_backbone", "batch": batch, "max_abs": float((actual - expected).abs().max())})
    if args.fsdp:
        from models.wan_text_encoder import WanT5EncoderModel

        text = (
            WanT5EncoderModel(
                vocab=64, dim=32, dim_attn=32, dim_ffn=64, num_heads=4, num_layers=2, num_buckets=8, dropout=0
            )
            .eval()
            .bfloat16()
            .to(device)
        )
        tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], device=device)
        expected = text(tokens, attention_mask=tokens.ne(0))[0]
        wrapped = shard_model(copy.deepcopy(text), device_id=device)
        actual = wrapped(tokens, attention_mask=tokens.ne(0))[0]
        torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.03)
        checks.append({"kind": "text_encoder_fsdp", "max_abs": float((actual - expected).abs().max())})
torch.npu.synchronize()
Path(args.output + f".rank{rank}.json").write_text(
    json.dumps(
        {"status": "passed", "ulysses": args.ulysses, "ring": args.ring, "fsdp": args.fsdp, "checks": checks}, indent=2
    )
)
REPORT.info("%s", " ".join((str(value) for value in ("PASS", rank, checks))))
dist.destroy_process_group()
