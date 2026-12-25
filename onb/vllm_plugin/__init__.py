"""Out-of-tree vLLM V1 plugin for ONB (``open-neural-bus[vllm]``).

This package is intentionally import-light so the core CPU install never
imports ``vllm`` and the GPU worker hooks never import Planes 2/4/5 (grounding,
tools, SQLite blackboard).  Public classes are resolved lazily via
``__getattr__``:

* :mod:`onb.vllm_plugin.model_plugin` — ``vllm.general_plugins`` model/hook
  wrapper (``ONBModelPlugin`` / ``register_onb_models``) with frozen
  ``0 -> L_fork`` trunk, static multi-layer sensor-tap buffers and step-boundary
  arbitration.
* :mod:`onb.vllm_plugin.logits_processor` — ``vllm.logits_processors`` stateful
  mixed-batch processor (``ONBLogitsProcessor``): IDLE zero-drift,
  ``SECURITY_OVERRIDE`` immediate EOS, and ``onb.schema.v2`` dynamic XGrammar.
* :mod:`onb.vllm_plugin.lora_resolver` — ``ONBLoRAResolver`` fail-closed signed
  Ed25519 cartridge resolver for unmerged ``LoRA[> L_fork]`` adapters.
* :mod:`onb.vllm_plugin.gateway` — Planes 2/4/5 async gateway around vLLM
  ``LLM`` / ``AsyncLLM`` clients (grounding, tools, SQLite governor, trace v2).

Importing this package without ``vllm`` installed is always safe.
"""

from __future__ import annotations

from typing import Any

__version__ = "1.2.0"

_EXPORTS = {
    "ONBModelPlugin": ("onb.vllm_plugin.model_plugin", "ONBModelPlugin"),
    "register_onb_models": ("onb.vllm_plugin.model_plugin", "register_onb_models"),
    "onb_model_plugin": ("onb.vllm_plugin.model_plugin", "onb_model_plugin"),
    "ONBModelWrapper": ("onb.vllm_plugin.model_plugin", "ONBModelWrapper"),
    "ONBForkWrappedModel": ("onb.vllm_plugin.model_plugin", "ONBForkWrappedModel"),
    "ONBForkHook": ("onb.vllm_plugin.model_plugin", "ONBForkHook"),
    "ONBStepBuffers": ("onb.vllm_plugin.model_plugin", "ONBStepBuffers"),
    "ONBDecodeRow": ("onb.vllm_plugin.model_plugin", "ONBDecodeRow"),
    "ONBForCausalLM": ("onb.vllm_plugin.model_plugin", "ONBForCausalLM"),
    "ONBLogitsProcessor": ("onb.vllm_plugin.logits_processor", "ONBLogitsProcessor"),
    "resolve_schema_template": (
        "onb.vllm_plugin.logits_processor",
        "resolve_schema_template",
    ),
    "parse_onb_extra_args": (
        "onb.vllm_plugin.logits_processor",
        "parse_onb_extra_args",
    ),
    "ONBLoRAResolver": ("onb.vllm_plugin.lora_resolver", "ONBLoRAResolver"),
    "ResolvedLoRA": ("onb.vllm_plugin.lora_resolver", "ResolvedLoRA"),
    "LoRAResolutionError": ("onb.vllm_plugin.lora_resolver", "LoRAResolutionError"),
    "ONBGateway": ("onb.vllm_plugin.gateway", "ONBGateway"),
    "GatewayResult": ("onb.vllm_plugin.gateway", "GatewayResult"),
    "GatewayError": ("onb.vllm_plugin.gateway", "GatewayError"),
    "GATEWAY_SCHEMA": ("onb.vllm_plugin.gateway", "GATEWAY_SCHEMA"),
    "BatchUpdate": ("onb.vllm_plugin.protocols", "BatchUpdate"),
    "BatchUpdateBuilder": ("onb.vllm_plugin.protocols", "BatchUpdateBuilder"),
    "MoveDirectionality": ("onb.vllm_plugin.protocols", "MoveDirectionality"),
    "FakeSamplingParams": ("onb.vllm_plugin.protocols", "FakeSamplingParams"),
    "FakeTokenizer": ("onb.vllm_plugin.protocols", "FakeTokenizer"),
    "FakeVllmConfig": ("onb.vllm_plugin.protocols", "FakeVllmConfig"),
    "FakeModelConfig": ("onb.vllm_plugin.protocols", "FakeModelConfig"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
