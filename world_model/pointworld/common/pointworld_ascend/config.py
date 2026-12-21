# Copyright (c) 2026 LeeSeunghun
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

"""Per-model configuration and request-scoped optimization policy."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from functools import wraps


@dataclass(frozen=True)
class Options:
    """The public profile disables every additional performance change.

    Compatibility with PointWorld's M2/Sonata backbone is required in both
    profiles. It must not be confused with an optimization of Ascend's M1 model.
    """

    attention_preparation: bool = False
    token_major_attention: bool = False
    preserve_sparse_maps: bool = False
    reuse_rope: bool = False
    fused_rope: bool = False
    project_before_sampling: bool = False
    batch_input_checks: bool = False
    native_huber: bool = False
    batched_metrics: bool = False
    reuse_domain_metrics: bool = False
    host_domain_checks: bool = False

    def __post_init__(self):
        for field in fields(self):
            if not isinstance(getattr(self, field.name), bool):
                raise TypeError(f"{field.name} must be bool")

    @classmethod
    def optimized(cls):
        return cls(
            attention_preparation=True,
            token_major_attention=True,
            preserve_sparse_maps=True,
            reuse_rope=True,
            fused_rope=True,
            project_before_sampling=True,
            batch_input_checks=True,
            native_huber=True,
            batched_metrics=True,
            reuse_domain_metrics=True,
            host_domain_checks=True,
        )


_OPTIONS = ContextVar("pointworld_ascend_options", default=Options())


def current_options():
    return _OPTIONS.get()


@contextmanager
def options_scope(options):
    if not isinstance(options, Options):
        raise TypeError("Expected pointworld_ascend.Options")
    token = _OPTIONS.set(options)
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def model_scope(forward):
    """Isolate the policy across nested calls, threads, and exception paths."""

    @wraps(forward)
    def wrapped(model, *args, **kwargs):
        with options_scope(getattr(model, "ascend_options", Options())):
            return forward(model, *args, **kwargs)

    return wrapped


def loss_scope(function):
    # Loss/metrics run after BaseModel.forward, outside its request scope.
    return model_scope(function)


def configure(model, options=None):
    """Select a policy without changing parameters, checkpoints, or global APIs."""
    selected = Options.optimized() if options is None else options
    if not isinstance(selected, Options):
        raise TypeError("Expected pointworld_ascend.Options")
    model.ascend_options = selected
    return model
