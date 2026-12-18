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
"""Select real demonstrations from official task names and absolute indices."""

import ast
import re


def read_task_map(path):
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == 'libero_task_map':
                return ast.literal_eval(node.value)
    raise ValueError('Missing libero_task_map assignment')


def select_episodes(dataset, task_map, cadence, buffer_slots):
    import pyarrow.parquet as pq

    tasks = pq.read_table(dataset / 'meta/tasks.parquet').to_pylist()
    text_to_id = {row['__index_level_0__']: row['task_index'] for row in tasks}
    mapping = read_task_map(task_map)
    episodes = []
    columns = ['episode_index', 'tasks', 'length', 'dataset_from_index', 'dataset_to_index']
    for path in sorted((dataset / 'meta/episodes').rglob('*.parquet')):
        episodes.extend(pq.read_table(path, columns=columns).to_pylist())
    selected = []
    for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
        if len(mapping[suite]) != 10:
            raise ValueError('Expected 10 tasks per suite')
        for task_id, name in enumerate(mapping[suite]):
            language = re.sub(r'^.*?_SCENE\d+_', '', name).replace('_', ' ')
            episode = min((e for e in episodes if e['tasks'] == [language]), key=lambda e: e['episode_index'])
            if episode['dataset_to_index'] - episode['dataset_from_index'] != episode['length']:
                raise ValueError('Episode absolute index range mismatch')
            frames = list(range(0, episode['length'] - cadence + 1, cadence))
            if len(frames) < buffer_slots:
                raise ValueError('Episode too short')
            selected.append(
                dict(
                    suite=suite,
                    task_id=task_id,
                    dataset_task_id=text_to_id[language],
                    task=language,
                    episode=episode['episode_index'],
                    frames=frames,
                    source_start=episode['dataset_from_index'],
                    source_length=episode['length'],
                )
            )
    return selected
