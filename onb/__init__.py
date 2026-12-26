"""Open Neural Bus (ONB) public package.

The public symbols are resolved lazily (PEP 562) so ``import open_neural_bus``
works on a lightweight base install without importing optional heavy runtime
dependencies such as ``torch``, ``transformers``, or ``vllm``.  Accessing a
neural symbol imports its implementation module on first use.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "align_cartridge_unembedding": ("onb.align", "align_cartridge_unembedding"),
    "get_unembedding_weight": ("onb.align", "get_unembedding_weight"),
    "CanonBundle": ("onb.canon", "CanonBundle"),
    "build_canonical_frame": ("onb.canon", "build_canonical_frame"),
    "load_canon": ("onb.canon", "load_canon"),
    "save_canon": ("onb.canon", "save_canon"),
    "Cartridge": ("onb.cartridge", "Cartridge"),
    "load_nmod": ("onb.cartridge", "load_nmod"),
    "save_nmod": ("onb.cartridge", "save_nmod"),
    "evaluate_conformance": ("onb.eval", "evaluate_conformance"),
    "ONBRuntime": ("onb.host", "ONBRuntime"),
    "PortableFFN": ("onb.portable_bundle", "PortableFFN"),
    "PortableMoEBundle": ("onb.portable_bundle", "PortableMoEBundle"),
    "PortableMoEConfig": ("onb.portable_bundle", "PortableMoEConfig"),
    "calibrate_router": ("onb.portable_bundle", "calibrate_router"),
    "host_fingerprint": ("onb.portable_bundle", "host_fingerprint"),
    "load_portable_moe": ("onb.portable_bundle", "load_portable_moe"),
    "mount_ffn": ("onb.portable_bundle", "mount_ffn"),
    "save_portable_moe": ("onb.portable_bundle", "save_portable_moe"),
    "ExpertBank": ("onb.portable_interface", "ExpertBank"),
    "HostConfig": ("onb.portable_interface", "HostConfig"),
    "HostInterface": ("onb.portable_interface", "HostInterface"),
    "NullExpert": ("onb.portable_interface", "NullExpert"),
    "PortableMoEBlock": ("onb.portable_interface", "PortableMoEBlock"),
    "PortableMoELM": ("onb.portable_interface", "PortableMoELM"),
    "Router": ("onb.portable_interface", "Router"),
    "HostProfile": ("onb.subspaces", "HostProfile"),
    "calibrate_host": ("onb.subspaces", "calibrate_host"),
    "load_host_profile": ("onb.subspaces", "load_host_profile"),
    "save_host_profile": ("onb.subspaces", "save_host_profile"),
    "adapt_cartridge": ("onb.trainer", "adapt_cartridge"),
    "adapt_cartridge_anchor_only": ("onb.trainer", "adapt_cartridge_anchor_only"),
    "adapt_cartridge_prompt_only": ("onb.trainer", "adapt_cartridge_prompt_only"),
    "apply_relative_thresholds": ("onb.trainer", "apply_relative_thresholds"),
    "auto_calibrate_threshold": ("onb.trainer", "auto_calibrate_threshold"),
    "collect_anchor_teacher_deltas": ("onb.trainer", "collect_anchor_teacher_deltas"),
    "collect_prompt_teacher_completions": ("onb.trainer", "collect_prompt_teacher_completions"),
    "collect_prompt_teacher_targets": ("onb.trainer", "collect_prompt_teacher_targets"),
    "freeze_for_adaptation": ("onb.trainer", "freeze_for_adaptation"),
    "measure_sim_stats": ("onb.trainer", "measure_sim_stats"),
    "train_cartridge": ("onb.trainer", "train_cartridge"),
}

__version__ = "1.2.1"

__all__ = [
    "CanonBundle",
    "Cartridge",
    "ExpertBank",
    "HostConfig",
    "HostInterface",
    "HostProfile",
    "NullExpert",
    "ONBRuntime",
    "PortableFFN",
    "PortableMoEBlock",
    "PortableMoEBundle",
    "PortableMoEConfig",
    "PortableMoELM",
    "Router",
    "adapt_cartridge",
    "align_cartridge_unembedding",
    "adapt_cartridge_anchor_only",
    "adapt_cartridge_prompt_only",
    "apply_relative_thresholds",
    "auto_calibrate_threshold",
    "collect_anchor_teacher_deltas",
    "collect_prompt_teacher_completions",
    "collect_prompt_teacher_targets",
    "build_canonical_frame",
    "calibrate_host",
    "calibrate_router",
    "evaluate_conformance",
    "freeze_for_adaptation",
    "get_unembedding_weight",
    "host_fingerprint",
    "load_canon",
    "load_host_profile",
    "load_nmod",
    "load_portable_moe",
    "measure_sim_stats",
    "mount_ffn",
    "save_canon",
    "save_host_profile",
    "save_nmod",
    "save_portable_moe",
    "train_cartridge",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
