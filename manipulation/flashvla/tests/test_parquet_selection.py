# Copyright (c) 2026 Ji_Xingyu.
# SPDX-License-Identifier: Apache-2.0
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
"""CPU regression checks for shard selection; no network or model required."""

from pathlib import Path
import sys
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from download_assets import parquet_intersects  # noqa: E402


def parquet_file(columns, statistics=True):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table(columns), sink, row_group_size=1, write_statistics=statistics)
    return pq.ParquetFile(pa.BufferReader(sink.getvalue()))


class ParquetSelectionTest(unittest.TestCase):
    def test_nested_images_and_multiple_row_groups(self):
        parquet = parquet_file(
            {
                'observation.images.image': [{'bytes': b'a', 'path': 'a'}, {'bytes': b'b', 'path': 'b'}],
                'observation.images.image2': [{'bytes': b'a', 'path': 'a'}, {'bytes': b'b', 'path': 'b'}],
                'frame_index': [0, 1],
                'index': [100, 200],
            }
        )
        self.assertTrue(parquet_intersects(parquet, {200}))
        self.assertFalse(parquet_intersects(parquet, {0, 1, 300}))

    def test_nested_field_with_same_leaf_name(self):
        parquet = parquet_file({'nested': [{'index': 1}], 'index': [100]})
        self.assertTrue(parquet_intersects(parquet, {100}))
        self.assertFalse(parquet_intersects(parquet, {1}))

    def test_flat_schema(self):
        parquet = parquet_file({'index': [100, 200]})
        self.assertTrue(parquet_intersects(parquet, {100}))
        self.assertFalse(parquet_intersects(parquet, {50}))

    def test_missing_statistics_downloads_conservatively(self):
        parquet = parquet_file({'index': [100]}, statistics=False)
        self.assertTrue(parquet_intersects(parquet, {900}))

    def test_missing_top_level_index_is_rejected(self):
        parquet = parquet_file({'nested': [{'index': 1}]})
        with self.assertRaisesRegex(ValueError, 'top-level'):
            parquet_intersects(parquet, {1})


if __name__ == '__main__':
    unittest.main()
