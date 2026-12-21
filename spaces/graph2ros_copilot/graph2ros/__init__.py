"""graph2ros: declarative Graphviz DOT to ROS 2 compiler and reconciler."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("graph2ros")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled tree
    __version__ = "0.1.0"

__all__ = ["__version__"]
