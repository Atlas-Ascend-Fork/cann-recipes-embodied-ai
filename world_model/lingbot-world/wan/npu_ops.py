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
"""NPU operator interface used by the upstream model patches."""

__all__ = [
    "attention",
    "time_embedding_forward",
    "cat_complex_frequencies",
    "to_fp64",
    "prepare_causal_rope_freqs",
    "prepare_rope_freqs",
    "causal_rope_apply_native",
    "rope_apply_native",
    "rms_norm",
]


from .npu_backend.attention import attention
from .npu_backend.normalization import rms_norm
from .npu_backend.precision import (
    cat_complex_frequencies,
    time_embedding_forward,
    to_fp64,
)
from .npu_backend.rotary import (
    causal_rope_apply_native,
    prepare_causal_rope_freqs,
    rope_apply_native,
)
from .npu_backend.rotary import prepare_causal_rope_freqs as prepare_rope_freqs
