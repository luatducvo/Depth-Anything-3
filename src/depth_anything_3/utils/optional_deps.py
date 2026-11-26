# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Helpers for optional third-party dependencies (installed via package extras)."""

import importlib
from types import ModuleType


def require_optional(module: str, extra: str, feature: str) -> ModuleType:
    """Import an optional module lazily, or raise an actionable error.

    Args:
        module: Importable module name, e.g. ``"pycolmap"``.
        extra: Name of the ``depth-anything-3`` extra that provides it, e.g. ``"colmap"``.
        feature: Human-readable feature name used in the error message, e.g. ``"colmap"``.
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"Export '{feature}' requires `depth-anything-3[{extra}]` "
            f"(missing optional package '{module}'). "
            f"Install it with: pip install 'depth-anything-3[{extra}]'"
        ) from e
