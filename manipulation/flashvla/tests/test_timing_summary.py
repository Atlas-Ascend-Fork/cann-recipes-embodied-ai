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
"""CPU checks for paired timing aggregation and its inconclusive verdict."""

from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from summarize_timing import load_runs, pair_rounds, pooled_latency, summarize


def run(variant, label, mean_ms, position, buffers=('a', 'b')):
    return dict(
        status='complete',
        variant=variant,
        round_label=label,
        position=position,
        steady_wall_ms=dict(mean=mean_ms),
        calls=dict(summarized=400),
        episodes=[dict(buffer_sha256=value) for value in buffers],
    )


def options():
    return SimpleNamespace(samples=2000, seed=7)


class TimingSummaryTest(unittest.TestCase):
    def test_percentiles_use_pooled_calls(self):
        runs = [
            dict(variant='rope', steady_ns=[i * 1000000 for i in range(1, 11)]),
            dict(variant='rope', steady_ns=[i * 1000000 for i in range(11, 21)]),
            dict(variant='baseline', steady_ns=[90000000] * 20),
        ]
        result = pooled_latency(runs)
        self.assertEqual(result['rope'], dict(calls=20, p50_ms=10.5, p95_ms=19.0))
        self.assertEqual(result['baseline']['p50_ms'], 90.0)

    def test_changed_episode_rejected_even_when_mean_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for episode in (1, 2):
                directory = Path(temporary) / str(episode)
                directory.mkdir()
                paths.append(directory)
                calls = json.dumps([dict(episode=episode, index=3, cold=False, wall_ns=1000000)]).encode()
                (directory / 'calls.json').write_bytes(calls)
                report = dict(status='complete', calls_sha256=hashlib.sha256(calls).hexdigest(), warmup_calls=0,
                              calls=dict(summarized=1), steady_wall_ms=dict(mean=1.0))
                (directory / 'manifest.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'Episode sequence'):
                load_runs(paths)

    def test_tampered_raw_calls_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'calls.json').write_text('[]')
            (directory / 'manifest.json').write_text(json.dumps(dict(status='complete', calls_sha256='wrong')))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                load_runs([directory])

    def test_manifest_mean_must_match_raw_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            calls = b'[{"cold": false, "wall_ns": 1000000}]'
            (directory / 'calls.json').write_bytes(calls)
            report = dict(status='complete', calls_sha256=hashlib.sha256(calls).hexdigest(), warmup_calls=0,
                          calls=dict(summarized=1), steady_wall_ms=dict(mean=2.0))
            (directory / 'manifest.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'Mean disagrees'):
                load_runs([directory])

    def test_duplicate_attempt_is_rejected(self):
        runs = [run('baseline', 'r1', 100, 1), run('rope', 'r1', 98, 2), run('rope', 'r1', 97, 2)]
        with self.assertRaisesRegex(ValueError, 'duplicate variants'):
            pair_rounds(runs)

    def test_unequal_order_counts_are_not_balanced(self):
        runs = []
        for i, positions in enumerate(((1, 2), (1, 2), (2, 1))):
            runs.extend([run('baseline', str(i), 100, positions[0]), run('rope', str(i), 95, positions[1])])
        candidate, rounds = pair_rounds(runs)
        self.assertFalse(summarize(candidate, rounds, options())['position_balanced'])

    def test_pairs_one_candidate_per_round(self):
        runs = [run('baseline', 'r1', 100.0, 1), run('rope', 'r1', 98.0, 2)]
        candidate, rounds = pair_rounds(runs)
        self.assertEqual(candidate, 'rope')
        self.assertEqual(len(rounds), 1)
        self.assertTrue(rounds[0]['outputs_identical'])

    def test_unpaired_round_is_rejected(self):
        runs = [run('baseline', 'r1', 100.0, 1), run('rope', 'r1', 98.0, 2), run('baseline', 'r2', 100.0, 1)]
        with self.assertRaisesRegex(ValueError, 'missing a variant'):
            pair_rounds(runs)

    def test_two_candidates_are_rejected(self):
        runs = [run('baseline', 'r1', 100.0, 1), run('rope', 'r1', 98.0, 2), run('rms_rope', 'r1', 97.0, 3)]
        with self.assertRaisesRegex(ValueError, 'exactly one candidate'):
            pair_rounds(runs)

    def test_differing_outputs_are_reported(self):
        runs = [run('baseline', 'r1', 100.0, 1), run('rope', 'r1', 98.0, 2, buffers=('a', 'c'))]
        _, rounds = pair_rounds(runs)
        self.assertFalse(rounds[0]['outputs_identical'])

    def test_overlapping_rounds_do_not_separate_variants(self):
        means = [(100.0, 103.0), (104.0, 97.0), (99.0, 101.0), (102.0, 98.0)]
        runs = []
        for i, (base, cand) in enumerate(means):
            runs.append(run('baseline', 'r%d' % i, base, 1 + i % 2))
            runs.append(run('rope', 'r%d' % i, cand, 2 - i % 2))
        candidate, rounds = pair_rounds(runs)
        report = summarize(candidate, rounds, options())
        low, high = report['throughput_ratio_ci95']
        self.assertLess(low, 1.0)
        self.assertGreater(high, 1.0)
        self.assertFalse(report['separates_variants'])
        self.assertTrue(report['position_balanced'])

    def test_consistent_gain_separates_variants(self):
        runs = []
        for i in range(6):
            runs.append(run('baseline', 'r%d' % i, 100.0 + i * 0.1, 1 + i % 2))
            runs.append(run('rope', 'r%d' % i, 80.0 + i * 0.1, 2 - i % 2))
        candidate, rounds = pair_rounds(runs)
        report = summarize(candidate, rounds, options())
        self.assertTrue(report['separates_variants'])
        self.assertGreater(report['throughput_ratio_ci95'][0], 1.0)
        self.assertAlmostEqual(report['latency_reduction_percent'], 20.0, places=1)

    def test_bootstrap_is_reproducible(self):
        runs = [run('baseline', 'r%d' % i, 100.0 + i, 1) for i in range(4)]
        runs += [run('rope', 'r%d' % i, 98.0 + i, 2) for i in range(4)]
        candidate, rounds = pair_rounds(runs)
        first = summarize(candidate, rounds, options())
        second = summarize(candidate, rounds, options())
        self.assertEqual(first['throughput_ratio_ci95'], second['throughput_ratio_ci95'])
        self.assertFalse(first['position_balanced'])

    def test_single_round_is_marked_exploratory(self):
        candidate, rounds = pair_rounds([run('baseline', 'r1', 100.0, 1), run('rope', 'r1', 98.0, 2)])
        report = summarize(candidate, rounds, options())
        self.assertTrue(any('exploratory' in text for text in report['limitations']))


if __name__ == '__main__':
    unittest.main()
