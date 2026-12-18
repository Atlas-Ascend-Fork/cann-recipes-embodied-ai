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
"""Measure predict_action_chunk latency for one configuration on a single NPU."""

import argparse
import hashlib
import json
import logging
import platform
import time
from pathlib import Path

from common import digest, load_episode, load_policy, run_with_manifest, write_json
from run_replay import streaming_step, supplied_noise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--variant', choices=['baseline', 'rope', 'rms_rope'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--physical-device', type=int, required=True, help='Record the externally selected physical card'
    )
    parser.add_argument('--round-label', required=True, help='Round identity shared by the paired variants')
    parser.add_argument(
        '--position', type=int, required=True, help='1-based position of this variant inside its round'
    )
    parser.add_argument(
        '--warmup-calls',
        type=int,
        default=120,
        help='Leading steady calls excluded from the summary; raise it if the first episodes drift',
    )
    return parser.parse_args()


def initial_report(args):
    report = dict(
        status='running',
        variant=args.variant,
        physical_device=args.physical_device,
        logical_device='npu:0',
        round_label=args.round_label,
        position=args.position,
        warmup_calls=args.warmup_calls,
        measurement=dict(
            quantity='host wall time of one predict_action_chunk call, device synchronized on both sides',
            clock='time.perf_counter_ns',
            inputs='frozen fixtures, fixed noise, fixed reset buffers, continuous domain only',
            scope='single variant, single process, single round',
        ),
        limitations=[
            'Compare multiple paired rounds with summarize_timing.py.',
            'Monitor device temperature and background load separately.',
            'This test measures latency only.',
            'Other processes on the same NPU can affect latency.',
        ],
        python=platform.python_version(),
        episodes=[],
    )
    report['fixture_sha256'] = digest(args.fixtures / 'manifest.json')
    report['runner_sources'] = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    write_json(args.output / 'manifest.json', report)
    return report


def tensor_digest(tensor):
    """Hash a device tensor bitwise. BF16 widens to FP32 exactly, so this stays injective."""
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def time_episode(policy, episode, data, noise, initial, calls):
    """Walk one episode's continuous call sequence, timing each call in isolation."""
    import torch

    policy.reset()
    policy.action_buffer.copy_(initial)
    cold_calls = policy.config.num_buffer_slots - 1
    native_noise = policy.model.sample_noise
    try:
        for i in range(episode['invocations']):
            value = noise['new_noise'][i].to('npu:0', copy=True)
            policy.model.sample_noise = supplied_noise(value)
            inputs = {k: v[slice(i, i + 1)] for k, v in data.items()}
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            action = policy.predict_action_chunk(inputs)
            torch.npu.synchronize()
            elapsed = time.perf_counter_ns() - start
            cold = i < cold_calls
            if (action is None) != cold or streaming_step(policy) != i + 1:
                raise ValueError('Streaming state contract mismatch')
            if action is not None and not torch.isfinite(action).all():
                raise ValueError('Nonfinite output')
            calls.append(
                dict(episode=episode['episode'], index=i, cold=cold, wall_ns=elapsed)
            )
    finally:
        policy.model.sample_noise = native_noise
    return tensor_digest(policy.action_buffer)


def summarize(report, calls):
    steady = [c['wall_ns'] for c in calls if not c['cold']][report['warmup_calls']:]
    if len(steady) < 100:
        raise ValueError('Too few steady calls to summarize')
    ordered = sorted(steady)
    report['calls'] = dict(
        total=len(calls),
        cold=sum(1 for c in calls if c['cold']),
        steady=len([c for c in calls if not c['cold']]),
        summarized=len(steady),
    )
    report['steady_wall_ms'] = dict(
        mean=sum(steady) / len(steady) / 1e6,
        median=ordered[len(ordered) // 2] / 1e6,
        p95=ordered[int(len(ordered) * 0.95) - 1] / 1e6,
        minimum=ordered[0] / 1e6,
        maximum=ordered[-1] / 1e6,
    )


def run(args, report):
    import torch

    fixture = json.loads((args.fixtures / 'manifest.json').read_text())
    if len(fixture['episodes']) != 40:
        raise ValueError('Expected all 40 task trajectories')
    policy, report['policy'] = load_policy(args.checkpoint, args.variant)
    if fixture['checkpoint_config_sha256'] != digest(args.checkpoint / 'config.json'):
        raise ValueError('Fixture checkpoint config mismatch')
    calls = []
    with torch.inference_mode():
        for episode in fixture['episodes']:
            data, noise, initial = load_episode(args, policy, episode)
            buffer_sha256 = time_episode(policy, episode, data, noise, initial, calls)
            report['episodes'].append(
                dict(episode=episode['episode'], invocations=episode['invocations'], buffer_sha256=buffer_sha256)
            )
            logging.info('Timed %s %s', episode['suite'], episode['task_id'])
    summarize(report, calls)
    write_json(args.output / 'calls.json', calls)
    report['calls_sha256'] = digest(args.output / 'calls.json')
    report['status'] = 'complete'


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    run_with_manifest(parse_args(), initial_report, run)
