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

"""NPU adaptation functions used by the upstream entrypoints."""

__all__ = [
    "attention",
    "rms_norm",
    "rope_apply",
    "cat_complex_frequencies",
    "index_complex_frequencies",
    "time_embedding_forward",
    "to_fp64",
]


from .npu_backend.attention import attention
from .npu_backend.normalization import rms_norm
from .npu_backend.precision import (
    cat_complex_frequencies,
    index_complex_frequencies,
    time_embedding_forward,
    to_fp64,
)
from .npu_backend.rotary import rope_apply
