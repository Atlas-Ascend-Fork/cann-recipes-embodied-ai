# Copyright (c) 2026 LeeSeunghun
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

"""Replace sparse features while preserving the current geometry."""

from .config import current_options


def replace_feature(tensor, features):
    if features.device.type != "npu":
        return tensor.replace_feature(features)
    from mx_driving.modules.sparse_structure import SparseConvTensor

    result = SparseConvTensor(
        features,
        tensor.indices,
        tensor.spatial_shape,
        tensor.batch_size,
        tensor.grid,
    )
    if current_options().preserve_sparse_maps:
        # The indices and their order are unchanged. Copy the dictionary so
        # later cache additions do not mutate the previous tensor.
        result.indice_dict = tensor.indice_dict.copy()
    return result
