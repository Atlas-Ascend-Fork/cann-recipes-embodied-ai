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
"""CPU checks for replay input identity and explicit comparison-only status."""

from pathlib import Path
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare_replay import selected_positions
from run_replay import check_rope_results, complete_report, parse_args


class ReplayValidationTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(index=100, episode_index=7, frame_index=0, task_index=2)
        self.wanted = {100: (7, 0, 2)}

    def test_default_uses_rope_without_baseline(self):
        argv = ['run_replay.py', '--checkpoint', 'm', '--fixtures', 'i', '--physical-device', '0', '--output', 'o']
        with patch.object(sys, 'argv', argv):
            args = parse_args()
        self.assertEqual(args.variant, 'rope')
        self.assertIsNone(args.reference)

    def test_check_reference_actions(self):
        path = Path(__file__).resolve().parents[1] / 'src' / 'rope_reference.json'
        hashes = json.loads(path.read_text())
        report = {'episodes': [{'episode': int(k), 'files': [{'action_sha256': v}]} for k, v in hashes.items()]}
        check_rope_results(report, {'continuous': 648})
        self.assertEqual(report.get('reference_check', {}).get('matched'), 40)
        self.assertEqual(report.get('action_chunks'), 528)
        first = report['episodes'][0]
        first['files'][0]['action_sha256'] = '0' * 64
        with self.assertLogs(level='WARNING'):
            check_rope_results(report, {'continuous': 648})
        self.assertEqual(report.get('reference_check', {}).get('matched'), 39)
        different = report.get('reference_check', {}).get('different_episodes')
        self.assertEqual(different, [first['episode']])
        report['episodes'][1] = first
        with self.assertRaisesRegex(ValueError, 'distinct'):
            check_rope_results(report, {'continuous': 648})

    def test_selected_row_identity(self):
        seen = set()
        self.assertEqual(selected_positions([self.row], self.wanted, seen), [0])
        self.assertEqual(seen, {100})

    def test_duplicate_in_same_shard(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            selected_positions([self.row, self.row], self.wanted, set())

    def test_duplicate_across_shards(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            selected_positions([self.row], self.wanted, {100})

    def test_wrong_episode_identity(self):
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            selected_positions([dict(self.row, episode_index=8)], self.wanted, set())

    def test_gate_failure_is_not_success(self):
        args = SimpleNamespace(reference=True, comparison_only=False)
        report = {}
        with self.assertRaisesRegex(ValueError, 'gate failed'):
            complete_report(args, report, {'continuous': 648, 'snapshot_local': 239}, {'action': 0.02})
        self.assertIs(report.get('numerical_gate_passed'), False)

    def test_comparison_only_retains_failed_gate(self):
        args = SimpleNamespace(reference=True, comparison_only=True)
        report = {}
        complete_report(args, report, {'continuous': 648, 'snapshot_local': 239}, {'action': 0.02})
        self.assertEqual(report.get('status'), 'complete_comparison_only')
        self.assertIs(report.get('numerical_gate_passed'), False)

    def test_incomplete_replay_rejected(self):
        args = SimpleNamespace(reference=True, comparison_only=True)
        with self.assertRaisesRegex(ValueError, 'call counts'):
            complete_report(args, {}, {'continuous': 1, 'snapshot_local': 1}, {})


if __name__ == '__main__':
    unittest.main()
