"""Pluggable ONB execution backends (native, constrained JSON, unmerged LoRA)."""

from .base import (
    BACKEND_NAMES,
    CONSTRAINED_JSON,
    LORA,
    MLX,
    NATIVE,
    TORCHAO_INT8,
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
from .composition import ComposedBackend, LayerLScope, layer_l_scope
from .native_writer import NativeWriterBackend
from .mlx_runtime import MLX_EXTRA_HINT, MLXRuntimeBackend, mlx_available
from .torchao_quant import (
    TORCHAO_EXTRA_HINT,
    TorchAOInt8Backend,
    linear_weight_footprint,
    torchao_available,
)

__all__ = [
    "NATIVE",
    "CONSTRAINED_JSON",
    "LORA",
    "MLX",
    "TORCHAO_INT8",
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
    "ComposedBackend",
    "LayerLScope",
    "layer_l_scope",
    "KVCachePolicyDecision",
    "KV_CACHE_POLICIES",
    "MLXRuntimeBackend",
    "MLX_EXTRA_HINT",
    "mlx_available",
    "TorchAOInt8Backend",
    "TORCHAO_EXTRA_HINT",
    "torchao_available",
    "linear_weight_footprint",
]
