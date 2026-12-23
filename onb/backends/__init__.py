"""Pluggable ONB execution backends (native, constrained JSON, unmerged LoRA)."""

from .base import (
    BACKEND_NAMES,
    CONSTRAINED_JSON,
    LORA,
    NATIVE,
    TURN_MODES,
    BackendError,
    BackendPolicyViolation,
    BackendUnavailableError,
    ExecutionBackend,
    TurnBackendDecision,
    normalize_backend_name,
    resolve_turn_backend,
)
from .constrained_json import (
    ConstrainedJSONBackend,
    JSONSchemaPrefixGrammar,
    detect_provider,
    provider_available,
    validate_instance,
    validate_json_text,
    with_routed_suffix,
)
from .lora import (
    KV_CACHE_POLICIES,
    KVCachePolicyDecision,
    LoRABackend,
    MultiLoRALinear,
    attach_multi_lora,
)
from .native_writer import NativeWriterBackend

__all__ = [
    "NATIVE",
    "CONSTRAINED_JSON",
    "LORA",
    "BACKEND_NAMES",
    "TURN_MODES",
    "BackendError",
    "BackendPolicyViolation",
    "BackendUnavailableError",
    "ExecutionBackend",
    "TurnBackendDecision",
    "normalize_backend_name",
    "resolve_turn_backend",
    "NativeWriterBackend",
    "ConstrainedJSONBackend",
    "JSONSchemaPrefixGrammar",
    "with_routed_suffix",
    "validate_instance",
    "validate_json_text",
    "detect_provider",
    "provider_available",
    "MultiLoRALinear",
    "attach_multi_lora",
    "LoRABackend",
    "KVCachePolicyDecision",
    "KV_CACHE_POLICIES",
]
