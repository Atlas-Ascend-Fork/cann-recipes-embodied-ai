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
"""Public asset identities and portable FlashVLA loading helpers."""

import hashlib
import json
from pathlib import Path
import subprocess
import shutil

SOURCE_REVISION = '4848af839a7e7bca3c816aef6054127720bd03ab'
MODEL_REVISION = '97e5b5d8079cd1fab40da5cb5cea2144f4bbad50'
WEIGHT_SHA256 = '695633ffe42309100111013d62b4053a1e5b1b4df5a809e883a0104340a06308'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_source():
    import flashvla

    source = Path(flashvla.__file__).resolve().parents[1]
    git = shutil.which('git')
    if git is None:
        raise FileNotFoundError('Git is required to verify the FlashVLA source checkout')
    revision = subprocess.check_output([git, '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError('FlashVLA checkout must match the documented source revision')
    # Untracked fixtures/logs do not change the imported source; tracked edits do.
    subprocess.run([git, '-C', str(source), 'diff', '--exit-code', 'HEAD', '--'], check=True)
    return revision


def load_processors(checkpoint, tokenizer, device='cpu'):
    verify_source()
    import flashvla.configs  # noqa: F401; register policy config
    from lerobot.configs.policies import PreTrainedConfig
    from flashvla.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg.device = device
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            'device_processor': {'device': device},
            'tokenizer_processor': {'tokenizer_name': str(tokenizer)},
        },
    )
    return cfg, pre, post


def load_policy(checkpoint, variant='rope'):
    from npu_runtime import initialize

    initialize()
    import torch
    import flashvla.configs  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from flashvla.policies.pi05.modeling_pi05_flashvla import PI05FlashVLAPolicy

    if variant not in ('baseline', 'rope', 'rms_rope'):
        raise ValueError(variant)
    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise ValueError('Expose exactly one selected physical NPU as logical npu:0')
    torch.npu.set_device(0)
    torch.set_num_threads(8)
    verify_source()
    if digest(Path(checkpoint) / 'model.safetensors') != WEIGHT_SHA256:
        raise ValueError('Checkpoint weight identity mismatch')
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if cfg.dtype != 'bfloat16':
        raise ValueError('Expected the native BF16 checkpoint configuration')
    cfg.device = 'npu:0'
    cfg.compile_model = cfg.fuse_qkv = cfg.fuse_gate_up = False
    if (cfg.num_buffer_slots, cfg.chunk_size, cfg.n_action_steps, cfg.tokenizer_max_length) != (
        4,
        10,
        10,
        200,
    ):
        raise ValueError('Unsupported checkpoint streaming contract')
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        policy = PI05FlashVLAPolicy.from_pretrained(checkpoint, config=cfg)
    policy.eval()
    metadata = policy_metadata(policy, checkpoint, variant)
    if variant != 'baseline':
        from rms_rope import enable_rms_rope

        metadata['optimization'] = enable_rms_rope(policy, variant)
    return policy, metadata


def policy_metadata(policy, checkpoint, variant):
    import torch

    cfg = policy.config
    parameters = list(policy.parameters())
    inventory = {
        str(dtype): sum(p.numel() for p in parameters if p.dtype == dtype)
        for dtype in {p.dtype for p in parameters}
    }
    if inventory != {'torch.bfloat16': 4023684208, 'torch.float32': 119720608} or any(
        str(p.device) != 'npu:0' for p in parameters
    ):
        raise ValueError('Expected native BF16/FP32 parameter inventory on npu:0')
    contract_fields = (
        'dtype',
        'num_buffer_slots',
        'chunk_size',
        'n_action_steps',
        'cold_start_mode',
        'tokenizer_max_length',
        'image_resolution',
        'attention_backend',
    )
    metadata = {
        'variant': variant,
        'source_revision': SOURCE_REVISION,
        'checkpoint_sha256': WEIGHT_SHA256,
        'hf32_matmul': torch.npu.matmul.allow_hf32,
        'hf32_conv': torch.npu.conv.allow_hf32,
        'parameter_count': sum(p.numel() for p in parameters),
        'parameter_dtype': 'native mixed BF16/FP32',
        'parameter_count_by_dtype': inventory,
        'checkpoint_config_sha256': digest(Path(checkpoint) / 'config.json'),
        'contract': {key: getattr(cfg, key) for key in contract_fields},
    }
    return metadata


def load_episode(args, policy, episode, verify_raw=False):
    import torch
    from safetensors.torch import load_file

    keys = ('prepared', 'noise', 'raw') if verify_raw else ('prepared', 'noise')
    for key in keys:
        if digest(args.fixtures / episode[key + '_file']) != episode[key + '_sha256']:
            raise ValueError('Fixture hash mismatch')
    data = {k: v.to('npu:0') for k, v in load_file(args.fixtures / episode['prepared_file']).items()}
    noise = load_file(args.fixtures / episode['noise_file'])
    initial = torch.zeros_like(policy.action_buffer)
    initial[:, : policy.config.chunk_size].copy_(noise['reset_slot'].to('npu:0'))
    return data, noise, initial


def run_with_manifest(args, initial_report, run):
    args.output.mkdir(parents=True, exist_ok=False)
    report = initial_report(args)
    try:
        run(args, report)
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(args.output / 'manifest.json', report)
