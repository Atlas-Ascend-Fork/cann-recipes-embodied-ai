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
"""Run FlashVLA on LIBERO inputs and check actions against the bundled RoPE results."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from common import digest, load_episode, load_policy, run_with_manifest, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--variant', choices=['baseline', 'rope', 'rms_rope'], default='rope')
    parser.add_argument('--reference', type=Path, help='Completed same-card baseline output')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--physical-device', type=int, required=True, help='Record the externally selected physical card'
    )
    parser.add_argument(
        '--comparison-only',
        action='store_true',
        help='Save RMSNorm differences even when they exceed the replay threshold',
    )
    args = parser.parse_args()
    if args.comparison_only and args.variant != 'rms_rope':
        parser.error('--comparison-only is only for rms_rope')
    if args.variant == 'baseline' and args.reference is not None:
        parser.error('baseline does not accept --reference')
    if args.variant == 'rms_rope' and args.reference is None:
        parser.error('rms_rope requires a same-card baseline --reference')
    return args


def initial_report(args):
    report = dict(
        status='running',
        variant=args.variant,
        physical_device=args.physical_device,
        logical_device='npu:0',
        formal_benchmark=False,
        episodes=[],
        fixture_sha256=digest(args.fixtures / 'manifest.json'),
        gate='max_abs <= 1e-5 for actions and buffers' if args.reference else None,
    )
    report['runner_sources'] = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    write_json(args.output / 'manifest.json', report)
    return report


def load_reference(args, fixture_hash):
    if args.reference is None:
        return None
    reference = json.loads((args.reference / 'manifest.json').read_text())
    if reference['status'] != 'complete' or reference['variant'] != 'baseline':
        raise ValueError('Reference must be a complete baseline')
    if reference['physical_device'] != args.physical_device:
        raise ValueError('Reference must use the same physical card')
    if reference['fixture_sha256'] != fixture_hash:
        raise ValueError('Reference must use identical fixtures')
    return reference


def verify_policy(args, fixture, policy_metadata, reference):
    if fixture['checkpoint_config_sha256'] != digest(args.checkpoint / 'config.json'):
        raise ValueError('Fixture checkpoint config mismatch')
    if reference is None:
        return {}
    if reference['policy']['checkpoint_sha256'] != policy_metadata['checkpoint_sha256']:
        raise ValueError('Reference checkpoint mismatch')
    if reference['policy'].get('parameter_count_by_dtype') != policy_metadata['parameter_count_by_dtype']:
        raise ValueError('Reference must use the same native mixed precision')
    expected_hashes = {}
    for episode in reference['episodes']:
        for entry in episode['files']:
            expected_hashes[entry['path']] = entry['sha256']
    return expected_hashes


def load_reference_output(directory, filename, expected_hashes):
    from safetensors.torch import load_file

    path = directory / filename
    if digest(path) != expected_hashes[filename]:
        raise ValueError('Baseline output hash mismatch')
    return load_file(path)


def streaming_step(policy, value=None):
    """Bridge the pinned upstream replay state; this is not a deployment API.

    Upstream exposes no public snapshot/counter interface. Guard its named
    state here so a source/API change fails before restoring a snapshot.
    Normal deployment uses reset/select_action and never sets this counter.
    """
    name = '_step_counter'
    current = getattr(policy, name)
    if not isinstance(current, int):
        raise TypeError('Unsupported upstream streaming counter')
    if value is not None:
        setattr(policy, name, value)
    return current


def supplied_noise(value):
    def supplied(shape, device):
        if tuple(shape) != tuple(value.shape):
            raise ValueError('Noise shape mismatch')
        return value.clone()

    return supplied


def replay_domain(policy, episode, data, noise, initial, domain, snapshots):
    import torch

    policy.reset()
    policy.action_buffer.copy_(initial)
    positions = (
        list(range(episode['invocations']))
        if domain == 'continuous'
        else sorted({0, 1, 2, 3, (episode['invocations'] - 1) // 2, episode['invocations'] - 1})
    )
    actions, buffers = [], []
    for i in positions:
        if domain == 'snapshot_local':
            policy.action_buffer.copy_(
                initial if i == 0 else snapshots['buffer_after'][slice(i - 1, i)].to('npu:0')
            )
            streaming_step(policy, i)
        value = noise['new_noise'][i].to('npu:0', copy=True)
        policy.model.sample_noise = supplied_noise(value)
        action = policy.predict_action_chunk({k: v[slice(i, i + 1)] for k, v in data.items()})
        cold = i < policy.config.num_buffer_slots - 1
        if (action is None) != cold or streaming_step(policy) != i + 1:
            raise ValueError('Streaming state contract mismatch')
        if cold:
            action = torch.zeros((1, policy.config.chunk_size, policy.config.action_feature.shape[0]))
        else:
            action = action.cpu()
        actions.append(action)
        buffers.append(policy.action_buffer.cpu().clone())
    values = {
        'normalized_action': torch.cat(actions).contiguous(),
        'buffer_after': torch.cat(buffers).contiguous(),
    }
    if any(not torch.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite output')
    return values, len(positions)


def compare_outputs(values, expected, domain, maximum):
    for key, value in values.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
            raise ValueError('Output shape/dtype mismatch')
        metric = domain + '.' + key
        maximum[metric] = max(maximum.get(metric, 0), float((value - expected[key]).abs().max()))


def action_digest(actions, count):
    import torch

    # The first three calls fill the streaming buffer and return no action.
    chunks = actions[3:]
    if chunks.shape != (count - 3, 10, 7) or chunks.dtype != torch.float32:
        raise ValueError('Expected float32 action chunks with shape [10, 7]')
    payload = chunks.numpy().astype('<f4', copy=False).tobytes()
    return hashlib.sha256(payload).hexdigest()


def replay_episode(args, policy, episode, expected_hashes, counts, maximum):
    from safetensors.torch import load_file, save_file

    data, noise, initial = load_episode(args, policy, episode, verify_raw=True)
    continuous_file = 'continuous-episode-%04d.safetensors' % episode['episode']
    prior_continuous = None
    if args.reference:
        prior_continuous = load_reference_output(args.reference, continuous_file, expected_hashes)
    files = []
    native_noise = policy.model.sample_noise
    try:
        for domain in counts:
            snapshots = prior_continuous
            if domain == 'snapshot_local' and snapshots is None:
                snapshots = load_file(args.output / continuous_file)
            values, count = replay_domain(policy, episode, data, noise, initial, domain, snapshots)
            filename = '%s-episode-%04d.safetensors' % (domain, episode['episode'])
            if args.reference:
                expected = load_reference_output(args.reference, filename, expected_hashes)
                compare_outputs(values, expected, domain, maximum)
            save_file(values, args.output / filename)
            files.append({'path': filename, 'sha256': digest(args.output / filename)})
            if args.variant == 'rope' and args.reference is None:
                files[-1]['action_sha256'] = action_digest(values['normalized_action'], count)
            counts[domain] += count
    finally:
        policy.model.sample_noise = native_noise
    return files


def check_rope_results(report, counts):
    expected = json.loads(Path(__file__).with_name('rope_reference.json').read_text())
    episodes = report['episodes']
    actual = {str(e['episode']): e['files'][0]['action_sha256'] for e in episodes}
    if len(episodes) != 40 or len(actual) != 40 or counts != {'continuous': 648}:
        raise ValueError('Expected 40 distinct LIBERO episodes and 648 calls')
    if actual.keys() != expected.keys():
        raise ValueError('Episode IDs differ from the bundled LIBERO selection')
    different = [int(k) for k in expected if expected[k] != actual[k]]
    matched = len(actual) - len(different)
    report.update(
        status='complete',
        calls=counts,
        action_chunks=counts['continuous'] - 3 * len(episodes),
        reference_check=dict(matched=matched, total=len(actual), different_episodes=different),
    )
    logging.info('RoPE action match: %d/%d episodes', matched, len(actual))
    if different:
        logging.warning('Action hashes differ for episodes %s. Check input and runtime versions.', different)


def complete_report(args, report, counts, maximum):
    report.update(calls=counts, max_abs_delta=maximum)
    if counts != {'continuous': 648, 'snapshot_local': 239}:
        raise ValueError('Unexpected complete 40-task call counts')
    report['numerical_gate_passed'] = (
        all(value <= 1e-5 for value in maximum.values()) if args.reference else None
    )
    report['comparison_only'] = args.comparison_only
    if report['numerical_gate_passed'] is False and not args.comparison_only:
        raise ValueError('Same-card numerical gate failed; outputs retained')
    report['status'] = 'complete_comparison_only' if args.comparison_only else 'complete'


def run(args, report):
    import torch

    fixture = json.loads((args.fixtures / 'manifest.json').read_text())
    if len(fixture['episodes']) != 40:
        raise ValueError('Expected all 40 task trajectories')
    reference = load_reference(args, report['fixture_sha256'])
    policy, report['policy'] = load_policy(args.checkpoint, args.variant)
    expected_hashes = verify_policy(args, fixture, report['policy'], reference)
    standalone = args.variant == 'rope' and args.reference is None
    counts = {'continuous': 0} if standalone else {'continuous': 0, 'snapshot_local': 0}
    maximum = {}
    with torch.inference_mode():
        for episode in fixture['episodes']:
            files = replay_episode(args, policy, episode, expected_hashes, counts, maximum)
            report['episodes'].append({'episode': episode['episode'], 'files': files})
            write_json(args.output / 'manifest.json', report)
            logging.info('Completed %s %s', episode['suite'], episode['task_id'])
    if standalone:
        check_rope_results(report, counts)
    else:
        complete_report(args, report, counts, maximum)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    run_with_manifest(parse_args(), initial_report, run)
