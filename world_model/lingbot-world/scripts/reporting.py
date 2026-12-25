# Copyright 2026 LingBot-World NPU recipe contributors.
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

"""Plain stdout reporting and failure diagnostics shared by validation tools."""

import logging
import sys


def require(condition, message, **observed):
    """Raise AssertionError describing what failed, with the observed values.

    `message` states the expectation in words; `observed` carries the values a
    reader needs to locate the cause, such as shapes, dtypes, devices, call
    counts or error magnitudes. Pass small, already-reduced values (for example
    `tuple(tensor.shape)` or `float(diff.max())`) rather than whole tensors.
    """
    if condition:
        return
    detail = "; ".join(f"{name}={value!r}" for name, value in observed.items())
    raise AssertionError(f"{message} ({detail})" if detail else message)


def result_logger(name):
    logger = logging.getLogger(name + ".result")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger
