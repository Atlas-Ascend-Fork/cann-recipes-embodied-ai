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
"""Download public pinned assets into caller-selected directories, never Git."""

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import logging
from pathlib import Path

from common import MODEL_REVISION, WEIGHT_SHA256, digest, write_json


def parquet_intersects(parquet, wanted):
    """Select shards by the physical column path, including nested schemas."""
    indices = [i for i in range(parquet.metadata.num_columns) if parquet.schema.column(i).path == 'index']
    if len(indices) != 1:
        raise ValueError('Expected exactly one top-level Parquet index column')
    for group in range(parquet.num_row_groups):
        column = parquet.metadata.row_group(group).column(indices[0])
        if column.path_in_schema != 'index':
            raise ValueError('Parquet index column metadata mismatch')
        stats = column.statistics
        # Without usable statistics, download conservatively and validate rows later.
        if not stats or not stats.has_min_max or any(stats.min <= value <= stats.max for value in wanted):
            return True
    return False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--assets', type=Path, required=True, help='Checkpoint, dataset and tokenizer destination'
    )
    parser.add_argument(
        '--cache', type=Path, required=True, help='Explicit download cache outside the checkout'
    )
    parser.add_argument(
        '--tokenizer-revision', required=True, help='Pinned google/paligemma-3b-pt-224 revision'
    )
    parser.add_argument(
        '--task-map', type=Path, required=True, help='Pinned official LIBERO task-name mapping'
    )
    parser.add_argument(
        '--checkpoint-source',
        type=Path,
        help='Reuse a local checkpoint after verifying all remote file identities',
    )
    parser.add_argument(
        '--tokenizer-source',
        type=Path,
        help='Reuse a local tokenizer after verifying all remote file identities',
    )
    args = parser.parse_args()
    return args


def verify_local_asset(source, repo, revision, patterns):
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError('Remote revision mismatch')
    for entry in info.siblings:
        if patterns and not any(fnmatch.fnmatch(entry.rfilename, pattern) for pattern in patterns):
            continue
        path = source / entry.rfilename
        if not path.is_file():
            raise FileNotFoundError(path)
        if entry.lfs:
            expected, actual = entry.lfs.sha256, digest(path)
        else:
            content = path.read_bytes()
            actual = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
            expected = entry.blob_id
        if actual != expected:
            raise ValueError('Local asset differs from pinned remote: ' + entry.rfilename)


def link_local_asset(source, target):
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise FileExistsError('Refusing to replace asset directory: ' + str(target))
    else:
        target.symlink_to(source.resolve(), target_is_directory=True)


def prepare_model_assets(args):
    from huggingface_hub import snapshot_download

    records = [
        ('z-lab/flashvla-pi05-libero', MODEL_REVISION, 'model', 'checkpoint', None),
        (
            'google/paligemma-3b-pt-224',
            args.tokenizer_revision,
            'model',
            'tokenizer',
            ['tokenizer*', 'special_tokens_map.json', 'added_tokens.json', '*.model'],
        ),
    ]
    sources = {'checkpoint': args.checkpoint_source, 'tokenizer': args.tokenizer_source}
    for repo, revision, kind, directory, patterns in records:
        source = sources.get(directory)
        if source:
            verify_local_asset(source, repo, revision, patterns)
            link_local_asset(source, args.assets / directory)
            continue
        snapshot_download(
            repo_id=repo,
            revision=revision,
            repo_type=kind,
            local_dir=args.assets / directory,
            cache_dir=args.cache,
            allow_patterns=patterns,
        )

    return records


def select_shards(dataset_repo, dataset_revision, wanted):
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    info = HfApi().dataset_info(dataset_repo, revision=dataset_revision)
    paths = [
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith('data/') and s.rfilename.endswith('.parquet')
    ]
    fs = HfFileSystem()

    def intersects(path):
        # Episode shard hints in this dataset revision are stale. Use actual
        # Parquet index statistics; prepare_replay later validates every row.
        uri = 'datasets/' + dataset_repo + '@' + dataset_revision + '/' + path
        with fs.open(uri, 'rb', block_size=65536) as stream:
            parquet = pq.ParquetFile(stream)
            if parquet_intersects(parquet, wanted):
                return path
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        required = sorted(path for path in pool.map(intersects, paths) if path)
    if not required:
        raise ValueError('No dataset shards cover the selected trajectories')
    return required, paths


def prepare_dataset(args):
    from huggingface_hub import snapshot_download

    dataset_repo, dataset_revision = 'HuggingFaceVLA/libero', '86958911c0f959db2bbbdb107eb3e17c5f9c798e'
    dataset = args.assets / 'libero'
    snapshot_download(
        repo_id=dataset_repo,
        revision=dataset_revision,
        repo_type='dataset',
        local_dir=dataset,
        cache_dir=args.cache,
        allow_patterns=['meta/**', 'README.md'],
    )
    from replay_selection import select_episodes

    cfg = json.loads((args.assets / 'checkpoint/config.json').read_text())
    selected = select_episodes(dataset, args.task_map, cfg['n_action_steps'], cfg['num_buffer_slots'])
    wanted = {e['source_start'] + f for e in selected for f in e['frames']}
    required, paths = select_shards(dataset_repo, dataset_revision, wanted)
    logging.info('Downloading %s actual-index shards out of %s', len(required), len(paths))
    snapshot_download(
        repo_id=dataset_repo,
        revision=dataset_revision,
        repo_type='dataset',
        local_dir=dataset,
        cache_dir=args.cache,
        allow_patterns=required,
    )
    write_json(
        args.assets / 'dataset-selection.json',
        dict(
            revision=dataset_revision,
            task_map_sha256=digest(args.task_map),
            required_shards=required,
            episodes=selected,
        ),
    )
    return dataset_repo, dataset_revision, 'dataset', 'libero', required


def main():
    args = parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    records = prepare_model_assets(args)
    if digest(args.assets / 'checkpoint/model.safetensors') != WEIGHT_SHA256:
        raise ValueError('Published checkpoint hash mismatch')
    records.append(prepare_dataset(args))
    write_json(
        args.assets / 'asset-versions.json',
        [dict(repo=r, revision=v, kind=k, directory=d) for r, v, k, d, _ in records],
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
