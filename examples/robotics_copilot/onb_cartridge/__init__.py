"""ONB robotics copilot: 3D arm DSL, deterministic controller, and sim stack.

Submodules are loaded lazily to avoid an import cycle with ``dataset_gen``
(which imports the action schema while ``sensors`` depends on the dataset).
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = (
    "actions", "controller", "executor", "hf_bundle", "parser",
    "sensors", "validator",
)
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
