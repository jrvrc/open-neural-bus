"""Architecture-agnostic resolution of a Transformer's decoder layers and dimensions."""

from __future__ import annotations

from typing import Any, Sequence

# Ordered by prevalence; the first path that resolves to a non-empty layer stack wins.
_LAYER_PATHS: Sequence[str] = (
    "model.layers",             # Llama / Qwen2-2.5-3 / Mistral / SmolLM2 / OLMo-2 / Phi-3 / Gemma
    "transformer.h",            # GPT-2 / GPT-J / Falcon / Bloom / Phi-2
    "gpt_neox.layers",          # GPT-NeoX / Pythia
    "model.decoder.layers",     # OPT
    "transformer.blocks",       # MPT
    "model.language_model.layers",
    "model.transformer.h",
    "layers",                   # bare wrappers / tests
)

_NUM_LAYER_ATTRS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
_HIDDEN_SIZE_ATTRS = ("hidden_size", "n_embd", "d_model")


def _resolve_path(obj: Any, path: str) -> Any:
    for attr in path.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


def get_hidden_layers(model: Any):
    """Returns the model's decoder layer ``ModuleList`` across common HF hierarchies."""
    for path in _LAYER_PATHS:
        layers = _resolve_path(model, path)
        if layers is not None and hasattr(layers, "__len__") and len(layers) > 0:
            if hasattr(layers, "__getitem__"):
                return layers
    tried = ", ".join(_LAYER_PATHS)
    raise AttributeError(
        f"Could not locate decoder layers on {type(model).__name__}; tried: {tried}. "
        "Register the hierarchy in onb/arch.py::_LAYER_PATHS."
    )


def get_num_layers(model: Any) -> int:
    """Reads the layer count from the config, falling back to the resolved layer stack."""
    config = getattr(model, "config", None)
    if config is not None:
        for attr in _NUM_LAYER_ATTRS:
            value = getattr(config, attr, None)
            if value:
                return int(value)
    return len(get_hidden_layers(model))


def get_hidden_size(model: Any) -> int:
    """Reads the residual width from the config across common HF config schemas."""
    config = getattr(model, "config", None)
    if config is not None:
        for attr in _HIDDEN_SIZE_ATTRS:
            value = getattr(config, attr, None)
            if value:
                return int(value)
    raise AttributeError(
        f"Could not determine hidden size on {type(model).__name__}; "
        f"tried config attributes: {', '.join(_HIDDEN_SIZE_ATTRS)}."
    )

_FINAL_NORM_PATHS = (
    "model.norm",                 # Llama / Qwen2.5 / SmolLM2 / Mistral
    "transformer.ln_f",           # GPT-2 / GPT-J / Falcon
    "gpt_neox.final_layer_norm",  # GPT-NeoX / Pythia
    "model.decoder.final_layer_norm",  # OPT
    "transformer.norm_f",         # MPT
    "model.language_model.norm",
    "norm",
    "ln_f",
)


def get_final_norm(model: Any):
    """Returns the final RMSNorm / LayerNorm applied immediately before ``lm_head``."""
    for path in _FINAL_NORM_PATHS:
        mod = _resolve_path(model, path)
        if mod is not None and hasattr(mod, "forward"):
            return mod
    return None

