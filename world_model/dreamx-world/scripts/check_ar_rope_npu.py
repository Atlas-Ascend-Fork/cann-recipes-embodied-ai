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

"""Compare actual fused NPU RoPE with upstream CPU complex128 semantics."""

import json
import logging
import sys
from unittest.mock import patch

import torch
import torch_npu
from wan.modules.causal_camera_model_2_2_prope_infinity import block_relativistic_rope
from wan.modules.model_2_2 import rope_params

REPORT = logging.getLogger(__name__ + ".result")
REPORT.setLevel(logging.INFO)
REPORT.propagate = False
REPORT_HANDLER = logging.StreamHandler(sys.stdout)
REPORT_HANDLER.setFormatter(logging.Formatter("%(message)s"))
REPORT.addHandler(REPORT_HANDLER)


def check_case(grids, indices, start, padding, dtype, freqs, table):
    grid = torch.tensor(grids)
    lengths = grid.prod(-1)
    length = int(lengths.max()) + padding
    x = torch.randn(len(grids), length, 24, 128, dtype=dtype)
    expected = block_relativistic_rope(x, grid, freqs, start, indices)
    actual = block_relativistic_rope(x.npu(), grid, table, start, None if indices is None else indices.npu()).cpu()
    if not (actual.dtype == dtype):
        raise AssertionError("Check failed: actual.dtype == dtype")
    # BF16 may round on opposite sides of a midpoint: allow one ULP.
    tolerance = 0.008 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    for b, valid in enumerate(lengths.tolist()):
        if not (torch.equal(actual[b, valid:], x[b, valid:])):
            raise AssertionError("Check failed: torch.equal(actual[b, valid:], x[b, valid:])")
    return dict(
        grids=grids,
        dtype=str(dtype),
        start=start,
        relative_indices=None if indices is None else indices.tolist(),
        max_abs_error=float((actual.float() - expected.float()).abs().max()),
    )


def main():
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(1729)
    freqs = torch.cat([rope_params(1024, 44), rope_params(1024, 42), rope_params(1024, 42)], dim=1)
    table = torch.view_as_real(freqs).float().npu()
    checks = []
    # Production query/cache lengths, high relative positions, and ragged padding.
    cases = [([[f, 22, 40]], torch.arange(f), 0, 0) for f in (3, 6, 9, 12)]
    cases += [([[3, 2, 5], [3, 1, 5]], torch.tensor([1000, 0, 1023]), 0, 7), ([[3, 2, 5]], None, 1000, 0)]
    with torch.inference_mode(), patch.object(torch_npu, "npu_rotary_mul", wraps=torch_npu.npu_rotary_mul) as fused:
        for grids, indices, start, padding in cases:
            for dtype in (torch.bfloat16, torch.float32):
                checks.append(check_case(grids, indices, start, padding, dtype, freqs, table))
        if not (fused.call_count == 14):
            raise AssertionError("Check failed: fused.call_count == 14")
        for call in fused.call_args_list:
            if not (call.kwargs["rotary_mode"] == "interleave"):
                raise AssertionError("Check failed: call.kwargs['rotary_mode'] == 'interleave'")
            if not (all(value.dtype == torch.float32 for value in call.args)):
                raise AssertionError("Check failed: all((value.dtype == torch.float32 for value in call.args))")
    REPORT.info("%s", json.dumps(dict(status="passed", fused_calls=fused.call_count, checks=checks), indent=2))


if __name__ == "__main__":
    main()
