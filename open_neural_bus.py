"""Compatibility import alias for the ``onb`` package.

``pip install open-neural-bus`` historically exposes the canonical ``onb``
import name.  This tiny shim lets ``import open_neural_bus`` resolve lazily to
the same package without importing heavy optional dependencies.
"""

from __future__ import annotations

import onb as _onb

__version__ = _onb.__version__
__all__ = _onb.__all__


def __getattr__(name: str):
    return getattr(_onb, name)


def __dir__() -> list[str]:
    return dir(_onb)
