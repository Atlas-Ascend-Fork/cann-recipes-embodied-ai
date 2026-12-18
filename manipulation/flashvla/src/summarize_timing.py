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
"""Compare paired baseline and optimized runs on the same NPU."""

import argparse
from collections import Counter
import json
import math
import random
import statistics
from pathlib import Path

from common import digest, write_json

BOOTSTRAP_SAMPLES = 20000
SEED = 20261204


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='Completed run_timing outputs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument('--seed', type=int, default=SEED)
    return parser.parse_args()


def load_runs(paths):
    runs = []
    expected_order = None
    for path in paths:
        report = json.loads((path / 'manifest.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Every round must be a completed run: ' + str(path))
        calls_path = path / 'calls.json'
        if digest(calls_path) != report['calls_sha256']:
            raise ValueError('Call log hash mismatch: ' + str(path))
        calls = json.loads(calls_path.read_text())
        steady = [c['wall_ns'] for c in calls if not c['cold']][report['warmup_calls']:]
        if not steady or len(steady) != report['calls']['summarized']:
            raise ValueError('Call count mismatch: ' + str(path))
        if any(not math.isfinite(x) or x <= 0 for x in steady):
            raise ValueError('Invalid latency: ' + str(path))
        if not math.isclose(sum(steady) / len(steady) / 1e6, report['steady_wall_ms']['mean'], rel_tol=1e-12):
            raise ValueError('Mean disagrees with raw call log: ' + str(path))
        order = [(c['episode'], c['index'], c['cold']) for c in calls]
        if expected_order is None:
            expected_order = order
        if order != expected_order:
            raise ValueError('Episode sequence or cold calls differ: ' + str(path))
        report['steady_ns'] = steady
        runs.append(report)
    shared = {
        key: {json.dumps(r.get(key), sort_keys=True) for r in runs}
        for key in ('fixture_sha256', 'physical_device', 'warmup_calls', 'runner_sources')
    }
    for key, values in shared.items():
        if len(values) != 1:
            raise ValueError('Rounds disagree on ' + key)
    identities = {r['policy']['checkpoint_sha256'] for r in runs}
    contracts = {json.dumps(r['policy']['contract'], sort_keys=True) for r in runs}
    if len(identities) != 1 or len(contracts) != 1:
        raise ValueError('Rounds must share one checkpoint identity and streaming contract')
    return runs


def pair_rounds(runs):
    variants = sorted({r['variant'] for r in runs})
    if 'baseline' not in variants or len(variants) != 2:
        raise ValueError('Expected baseline plus exactly one candidate variant')
    candidate = [v for v in variants if v != 'baseline'][0]
    rounds = []
    for label in sorted({r['round_label'] for r in runs}):
        selected = [r for r in runs if r['round_label'] == label]
        members = {r['variant']: r for r in selected}
        if len(members) != len(selected):
            raise ValueError('Round ' + label + ' contains duplicate variants; select one valid attempt')
        if set(members) != set(variants):
            raise ValueError('Round ' + label + ' is missing a variant; drop it or complete it')
        base, cand = members['baseline'], members[candidate]
        rounds.append(
            dict(
                round_label=label,
                baseline_ms=base['steady_wall_ms']['mean'],
                candidate_ms=cand['steady_wall_ms']['mean'],
                baseline_position=base['position'],
                candidate_position=cand['position'],
                summarized_calls=dict(baseline=base['calls']['summarized'], candidate=cand['calls']['summarized']),
                outputs_identical=[e['buffer_sha256'] for e in base['episodes']]
                == [e['buffer_sha256'] for e in cand['episodes']],
            )
        )
    return candidate, rounds


def bootstrap(rounds, samples, seed):
    if samples <= 0:
        raise ValueError('Bootstrap samples must be positive')
    rng = random.Random(seed)
    ratios = []
    for _ in range(samples):
        picked = [rounds[rng.randrange(len(rounds))] for _ in rounds]
        base = sum(r['baseline_ms'] for r in picked) / len(picked)
        cand = sum(r['candidate_ms'] for r in picked) / len(picked)
        ratios.append(base / cand)
    ratios.sort()
    low = ratios[int(0.025 * samples)]
    high = ratios[min(int(0.975 * samples), samples - 1)]
    return low, high


def summarize(candidate, rounds, args):
    base = sum(r['baseline_ms'] for r in rounds) / len(rounds)
    cand = sum(r['candidate_ms'] for r in rounds) / len(rounds)
    low, high = bootstrap(rounds, args.samples, args.seed)
    positions = sorted({(r['baseline_position'], r['candidate_position']) for r in rounds})
    position_counts = Counter((r['baseline_position'], r['candidate_position']) for r in rounds)
    report = dict(
        candidate=candidate,
        rounds=len(rounds),
        resampling_unit='whole paired round',
        bootstrap=dict(samples=args.samples, seed=args.seed, method='percentile'),
        baseline_mean_ms=base,
        candidate_mean_ms=cand,
        latency_reduction_percent=(base - cand) / base * 100,
        throughput_ratio=base / cand,
        throughput_ratio_ci95=[low, high],
        separates_variants=low > 1.0 or high < 1.0,
        position_balanced=bool(positions) and all(
            a != b and count == position_counts[(b, a)] for (a, b), count in position_counts.items()
        ),
        positions_observed=[list(p) for p in positions],
        outputs_identical_every_round=all(r['outputs_identical'] for r in rounds),
        per_round=rounds,
        limitations=[
            'Results cover 40 recorded tasks on one NPU.',
            'An interval containing 1.0 leaves the speed difference uncertain.',
            'This test measures latency only.',
        ],
    )
    if len(rounds) < 3:
        report['limitations'].append('Fewer than three rounds; the interval is exploratory.')
    return report


def pooled_latency(runs):
    """Pool individual steady calls per variant, preserving the collector's P95 rank."""
    pooled = {}
    for run in runs:
        pooled.setdefault(run['variant'], []).extend(run['steady_ns'])
    summary = {}
    for variant, values in pooled.items():
        ordered = sorted(values)
        n = len(ordered)
        summary[variant] = dict(
            calls=n,
            p50_ms=statistics.median(ordered) / 1e6,
            p95_ms=ordered[max(0, int(n * 0.95) - 1)] / 1e6,
        )
    return summary


def main():
    args = parse_args()
    runs = load_runs(args.runs)
    candidate, rounds = pair_rounds(runs)
    report = summarize(candidate, rounds, args)
    report['pooled_latency'] = pooled_latency(runs)
    write_json(args.output, report)


if __name__ == '__main__':
    main()
