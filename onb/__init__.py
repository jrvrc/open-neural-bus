from .align import align_cartridge_unembedding, get_unembedding_weight
from .canon import CanonBundle, build_canonical_frame, load_canon, save_canon
from .cartridge import Cartridge, load_nmod, save_nmod
from .eval import evaluate_conformance
from .host import ONBRuntime
from .portable_bundle import (
    PortableFFN,
    PortableMoEBundle,
    PortableMoEConfig,
    calibrate_router,
    host_fingerprint,
    load_portable_moe,
    mount_ffn,
    save_portable_moe,
)
from .portable_interface import (
    ExpertBank,
    HostConfig,
    HostInterface,
    NullExpert,
    PortableMoEBlock,
    PortableMoELM,
    Router,
)
from .subspaces import HostProfile, calibrate_host, load_host_profile, save_host_profile
from .virtual_kv import GatedVirtualKV, VirtualKVCache, VirtualKVWriter
from .trainer import (
    adapt_cartridge,
    adapt_cartridge_anchor_only,
    adapt_cartridge_prompt_only,
    apply_relative_thresholds,
    auto_calibrate_threshold,
    collect_anchor_teacher_deltas,
    collect_prompt_teacher_completions,
    collect_prompt_teacher_targets,
    freeze_for_adaptation,
    measure_sim_stats,
    train_cartridge,
)

__version__ = "0.5.0"

__all__ = [
    "CanonBundle",
    "Cartridge",
    "ExpertBank",
    "GatedVirtualKV",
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
    "VirtualKVCache",
    "VirtualKVWriter",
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
