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
"""Use the CPU to prepare fixed inputs and noise from LIBERO demonstrations."""

import argparse
import io
import logging
from pathlib import Path

from common import digest, write_json, load_processors


def selected_positions(scalars, wanted, seen):
    positions = []
    for position, row in enumerate(scalars):
        key = row['index']
        if key not in wanted:
            continue
        if key in seen:
            raise ValueError(f'Duplicate absolute index {key}')
        identity = (row['episode_index'], row['frame_index'], row['task_index'])
        if identity != wanted[key]:
            raise ValueError(f'Episode/frame/task mismatch at index {key}')
        seen.add(key)
        positions.append(position)
    return positions


def read_selected_rows(ds, wanted):
    import pyarrow.parquet as pq

    rows = {}
    seen = set()
    # Metadata shard locations are not trusted; actual absolute indices and episode/frame keys are.
    for path in sorted((ds / 'data').rglob('*.parquet')):
        scalars = pq.read_table(
            path, columns=['index', 'episode_index', 'frame_index', 'task_index']
        ).to_pylist()
        positions = selected_positions(scalars, wanted, seen)
        if positions:
            table = pq.read_table(path).take(positions)
            for row in table.to_pylist():
                rows[row['index']] = row
    if set(rows) != set(wanted):
        raise ValueError('Missing selected absolute indices')
    return rows


def prepare_frame(row, task, pre, raw_images, states, actions, tensors):
    import numpy as np
    import torch
    from PIL import Image

    raw = {'task': task}
    for view, key in enumerate(['observation.images.image', 'observation.images.image2']):
        embedded = row[key]['bytes']
        if not embedded:
            raise ValueError('Only embedded real image fixtures are supported')
        array = np.array(Image.open(io.BytesIO(embedded)).convert('RGB'), copy=True).transpose(2, 0, 1)
        if array.shape != (3, 256, 256):
            raise ValueError('Expected RGB images of shape (3, 256, 256)')
        raw_images[view].append(array)
        raw[key] = torch.from_numpy(array.copy()).float() / 255.0
    state = np.array(row['observation.state'], dtype=np.float32)
    states.append(state)
    actions.append(np.array(row['action'], dtype=np.float32))
    raw['observation.state'] = torch.from_numpy(state.copy())
    prepared = pre(raw)
    for key, tensor in prepared.items():
        if isinstance(tensor, torch.Tensor):
            if not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite prepared tensor: ' + key)
            tensors.setdefault(key, []).append(tensor.detach().cpu())


def prepare_episode(episode, rows, cfg, pre, output):
    import numpy as np
    import torch
    from safetensors.torch import save_file

    raw_images = [[], []]
    states, actions, tensors = [], [], {}
    for frame in episode['frames']:
        index = episode['source_start'] + frame
        row = rows.get(index)
        if row is None:
            raise ValueError(f'Missing selected absolute index {index}')
        prepare_frame(row, episode['task'], pre, raw_images, states, actions, tensors)
    episode_id = f"episode-{episode['episode']:04d}"
    raw_path = output / f'{episode_id}.npz'
    np.savez_compressed(
        raw_path,
        image=np.stack(raw_images[0]),
        image2=np.stack(raw_images[1]),
        state=np.stack(states),
        demo_action=np.stack(actions),
        frames=episode['frames'],
    )
    prepared_path = output / f'{episode_id}.safetensors'
    prepared = {key: torch.cat(value).contiguous() for key, value in tensors.items()}
    if prepared['observation.language.tokens'].shape[-1] != cfg.tokenizer_max_length:
        raise ValueError('Prepared tokenizer length mismatch')
    save_file(prepared, prepared_path)
    noise_path = output / f'{episode_id}-noise.safetensors'
    save_noise(cfg, episode, noise_path)
    return dict(
        episode,
        raw_file=raw_path.name,
        raw_sha256=digest(raw_path),
        prepared_file=prepared_path.name,
        prepared_sha256=digest(prepared_path),
        noise_file=noise_path.name,
        noise_sha256=digest(noise_path),
        invocations=len(episode['frames']),
        steady_invocations=len(episode['frames']) - cfg.num_buffer_slots + 1,
        tensor_shapes={k: list(v.shape) for k, v in prepared.items()},
    )


def write_manifest(args, cfg, records):
    write_json(
        args.output / 'manifest.json',
        dict(
            schema_version=1,
            status='cpu_fixture_ready',
            selection_rule='lowest episode_index per each of 40 official suite tasks; complete chunks only',
            cadence_frames=cfg.n_action_steps,
            dataset_fps=10,
            checkpoint_config_sha256=digest(args.assets / 'checkpoint/config.json'),
            task_map_sha256=digest(args.task_map),
            episodes=records,
            tokenizer_files={p.name: digest(p) for p in sorted(args.tokenizer.iterdir()) if p.is_file()},
            total_invocations=sum(e['invocations'] for e in records),
            total_steady_invocations=sum(e['steady_invocations'] for e in records),
            caveat=(
                'Open-loop expert observation replay; cold-start demo observations do not follow '
                'policy fallback actions. Not a closed-loop success test.'
            ),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--task-map', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from replay_selection import select_episodes

    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'manifest.json').exists():
        raise FileExistsError('Refusing to replace an existing frozen fixture')
    ds = args.assets / 'libero'
    cfg, pre, _ = load_processors(args.assets / 'checkpoint', args.tokenizer)
    selected = select_episodes(ds, args.task_map, cfg.n_action_steps, cfg.num_buffer_slots)
    write_json(args.output / 'selection.json', selected)
    wanted = {
        e['source_start'] + f: (e['episode'], f, e['dataset_task_id']) for e in selected for f in e['frames']
    }
    rows = read_selected_rows(ds, wanted)
    records = []
    for episode in selected:
        records.append(prepare_episode(episode, rows, cfg, pre, args.output))
        logging.info(
            'Prepared %s/%s: %s invocations', episode['suite'], episode['task_id'], len(episode['frames'])
        )
    write_manifest(args, cfg, records)


def save_noise(cfg, episode, noise_path):
    import numpy as np
    import torch
    from safetensors.torch import save_file

    rng = np.random.default_rng(20261019 + episode['episode'])
    save_file(
        {
            'reset_slot': torch.from_numpy(
                rng.standard_normal((1, cfg.chunk_size, cfg.max_action_dim), dtype=np.float32)
            ),
            'new_noise': torch.from_numpy(
                rng.standard_normal(
                    (len(episode['frames']), 1, cfg.total_buffer_length, cfg.max_action_dim), dtype=np.float32
                )
            ),
        },
        noise_path,
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
