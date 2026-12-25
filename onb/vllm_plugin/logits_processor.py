"""Stateful mixed-batch ONB logits processor for vLLM V1 (``onb.schema.v2``).

The processor is an out-of-tree vLLM V1 ``LogitsProcessor`` plugin exposed by
the ``vllm.logits_processors`` entry point.  It keeps one independent state
object per persistent-batch request slot and follows the V1 ``BatchUpdate``
contract (remove -> add -> move, with unidirectional moves and swaps) so that
continuous-batching reordering never leaks masks/adapters between requests.

Per-row modes are determined solely from ``SamplingParams.extra_args``:

``IDLE`` (default)
    The row is left byte-for-byte untouched.  If every row in a step is IDLE
    the exact input ``logits`` tensor object is returned (``max_logits_abs_diff
    == 0.0`` against stock vLLM decoding).

``SECURITY_OVERRIDE`` (``onb_override_action="SECURITY_OVERRIDE"``)
    Fail-closed: all non-EOS tokens are masked to ``-inf`` so decode step 0
    samples EOS immediately and emits ``0`` content tokens.  Upper-layer
    modulation is marked inactive for the row.

``ACTIVE`` (``onb.schema.v2``)
    ``onb_schema_template`` (inline schema/template JSON, or a template using
    ``$onb_slot`` markers) is bound with ``onb_entity_slots`` and enforced with
    a per-request XGrammar matcher (or the dependency-free builtin fallback).
    Schema compilation and cache keys always use ``sort_keys=False`` so
    property order such as ``op, a, b, k`` is preserved.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from ..backends.base import BackendUnavailableError
from ..backends.constrained_json import (
    ConstrainedJSONBackend,
    JSONSchemaPrefixGrammar,
    SCHEMA_CONTRACT,
    SCHEMA_SLOT_MARKER,
    assert_property_order_preserved,
    order_preserving_schema_hash,
    order_preserving_schema_text,
    property_order_paths,
    provider_available,
)
from .protocols import BatchUpdate, MoveDirectionality

MODE_IDLE = "IDLE"
MODE_ACTIVE = "ACTIVE"
MODE_OVERRIDE = "SECURITY_OVERRIDE"
MODES = (MODE_IDLE, MODE_ACTIVE, MODE_OVERRIDE)

EXTRA_CARTRIDGE = "onb_cartridge"
EXTRA_SCHEMA_TEMPLATE = "onb_schema_template"
EXTRA_ENTITY_SLOTS = "onb_entity_slots"
EXTRA_OVERRIDE_ACTION = "onb_override_action"
ONB_EXTRA_KEYS = (
    EXTRA_CARTRIDGE,
    EXTRA_SCHEMA_TEMPLATE,
    EXTRA_ENTITY_SLOTS,
    EXTRA_OVERRIDE_ACTION,
)

_OVERRIDE_TRUE_VALUES = frozenset({
    "SECURITY_OVERRIDE",
    "SECURITYOVERRIDE",
    "BLOCK",
    "REFUSE",
    "OVERRIDE",
})
_OVERRIDE_FALSE_VALUES = frozenset({
    "",
    "NONE",
    "NULL",
    "ALLOW",
    "PASSTHROUGH",
    "IDLE",
    "IDLE_PASSTHROUGH",
})


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError(f"expected a mapping, got {type(value).__name__}")


def parse_override_action(value: Any) -> bool:
    """Return ``True`` when ``onb_override_action`` requests override.

    ``None``/empty/``ALLOW``/``IDLE_PASSTHROUGH`` mean no override; explicit
    security/block values mean override.  Unknown strings are rejected so a
    typo cannot silently disable fail-closed handling.
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        inner = value.get("action", value.get("mode", value.get("override")))
        return parse_override_action(inner)
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    if text in _OVERRIDE_FALSE_VALUES:
        return False
    if text in _OVERRIDE_TRUE_VALUES:
        return True
    raise ValueError(
        f"unknown onb_override_action {value!r}; expected 'SECURITY_OVERRIDE', "
        "'ALLOW', or 'NONE'"
    )


def extract_extra_args(sampling_params: Any) -> dict[str, Any]:
    """Read ``SamplingParams.extra_args`` (or a plain mapping) safely."""
    if sampling_params is None:
        return {}
    if isinstance(sampling_params, Mapping):
        if "extra_args" in sampling_params and isinstance(
            sampling_params.get("extra_args"), Mapping
        ):
            return dict(sampling_params["extra_args"])
        return dict(sampling_params)
    extra = getattr(sampling_params, "extra_args", None)
    if extra is None:
        return {}
    if not isinstance(extra, Mapping):
        raise ValueError("SamplingParams.extra_args must be a mapping")
    return dict(extra)


def parse_onb_extra_args(sampling_params: Any) -> dict[str, Any]:
    """Validate and normalize the ONB fields in ``extra_args``."""
    extra = extract_extra_args(sampling_params)
    override_raw = extra.get(EXTRA_OVERRIDE_ACTION)
    override = parse_override_action(override_raw)
    cartridge = extra.get(EXTRA_CARTRIDGE)
    if cartridge is not None and not isinstance(cartridge, (str, Mapping)):
        raise ValueError("onb_cartridge must be a string or mapping")
    template = extra.get(EXTRA_SCHEMA_TEMPLATE)
    if isinstance(template, str):
        try:
            template = json.loads(template)
        except Exception as exc:
            raise ValueError(f"onb_schema_template is not valid JSON: {exc}") from exc
    if template is not None and not isinstance(template, Mapping):
        raise ValueError("onb_schema_template must be a JSON object or JSON string")
    entity_slots = extra.get(EXTRA_ENTITY_SLOTS)
    if entity_slots is not None and not isinstance(entity_slots, Mapping):
        raise ValueError("onb_entity_slots must be a mapping")
    return {
        "raw": extra,
        "override": override,
        "override_action": override_raw,
        "cartridge": cartridge,
        "schema_template": template,
        "entity_slots": dict(entity_slots or {}),
    }


def _contains_slot_marker(node: Any) -> bool:
    if isinstance(node, Mapping):
        if set(node.keys()) == {SCHEMA_SLOT_MARKER} and isinstance(
            node.get(SCHEMA_SLOT_MARKER), str
        ):
            return True
        return any(_contains_slot_marker(v) for v in node.values())
    if isinstance(node, (list, tuple)):
        return any(_contains_slot_marker(v) for v in node)
    return False


def _bind_slot_markers(node: Any, bindings: Mapping[str, Any], parent_key: Optional[str] = None) -> Any:
    """Bind ``$onb_slot`` markers while preserving mapping insertion order."""
    if isinstance(node, Mapping):
        if set(node.keys()) == {SCHEMA_SLOT_MARKER} and isinstance(
            node.get(SCHEMA_SLOT_MARKER), str
        ):
            name = str(node[SCHEMA_SLOT_MARKER])
            if name not in bindings:
                raise ValueError(f"schema slot {name!r} has no binding")
            value = bindings[name]
            if parent_key in ("enum", "required", "anyOf", "oneOf", "allOf"):
                return copy.deepcopy(value)
            if isinstance(value, Mapping):
                return copy.deepcopy(dict(value))
            if isinstance(value, (list, tuple)):
                return {"type": "string", "enum": [str(v) for v in value]}
            return copy.deepcopy(value)
        return {
            str(k): _bind_slot_markers(v, bindings, parent_key=str(k))
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_bind_slot_markers(v, bindings, parent_key=parent_key) for v in node]
    if isinstance(node, tuple):
        return [_bind_slot_markers(v, bindings, parent_key=parent_key) for v in node]
    return copy.deepcopy(node)


def resolve_schema_template(
    template: Mapping[str, Any],
    entity_slots: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Bind an ``onb.schema.v2`` template while preserving property order.

    Returns ``(bound_schema, order_preserving_schema_hash)``.
    """
    if not isinstance(template, Mapping):
        raise ValueError("schema template must be a mapping")
    raw = copy.deepcopy(dict(template))
    if "skeleton" in raw and isinstance(raw.get("skeleton"), Mapping):
        # Convenience wrapper: {"skeleton": {...}, "slots": [...]}.
        raw = copy.deepcopy(dict(raw["skeleton"]))
    slots = dict(entity_slots or {})
    if isinstance(raw.get("entity_slots"), Mapping) and not slots:
        slots = copy.deepcopy(dict(raw["entity_slots"]))
        raw.pop("entity_slots", None)
    # Unwrap an explicit {"schema": {...}} wrapper if present.
    if set(raw.keys()) == {"schema"} and isinstance(raw.get("schema"), Mapping):
        raw = copy.deepcopy(dict(raw["schema"]))
    before_paths = property_order_paths(raw)
    if _contains_slot_marker(raw):
        bound = _bind_slot_markers(raw, slots)
    else:
        bound = raw
        nested_slots = slots.get("slots") if isinstance(slots.get("slots"), Mapping) else slots
        props = bound.get("properties")
        if isinstance(props, Mapping) and nested_slots:
            for key, value in nested_slots.items():
                key_s = str(key)
                if key_s == "slots" or key_s not in props:
                    continue
                if isinstance(value, Mapping):
                    props[key_s] = copy.deepcopy(dict(value))
                elif isinstance(value, (list, tuple)):
                    prop = props[key_s]
                    new_prop = (
                        copy.deepcopy(dict(prop)) if isinstance(prop, Mapping) else {}
                    )
                    if "type" not in new_prop and "anyOf" not in new_prop:
                        new_prop["type"] = "string"
                    if new_prop.get("type") == "string" or "enum" in new_prop:
                        new_prop["enum"] = [str(v) for v in value]
                    else:
                        new_prop["const"] = value[0] if len(value) == 1 else value
                    props[key_s] = new_prop
                else:
                    prop = props[key_s]
                    new_prop = (
                        copy.deepcopy(dict(prop)) if isinstance(prop, Mapping) else {}
                    )
                    new_prop["const"] = value
                    props[key_s] = new_prop
    if not isinstance(bound, Mapping):
        raise ValueError("bound schema must be a mapping")
    bound_dict = dict(bound)
    if bound_dict.get("type") not in (None, "object") and "properties" not in bound_dict:
        raise ValueError("onb.schema.v2 requires an object schema")
    # Our binding never reorders keys; validate every shared property path.
    new_paths = property_order_paths(bound_dict)
    for path, keys in before_paths.items():
        if path in new_paths and new_paths[path] != keys:
            raise ValueError(
                f"schema property-order invariant violated at {path}: "
                f"expected {keys}, got {new_paths[path]}"
            )
    return bound_dict, order_preserving_schema_hash(bound_dict)


# ---------------------------------------------------------------------------
# Optional vLLM base class (dynamic, lazy; absent on CPU core installs)
# ---------------------------------------------------------------------------


def _load_vllm_logits_processor_base() -> type:
    if importlib.util.find_spec("vllm") is None:
        return object
    for module_name in (
        "vllm.v1.sample.logits_processor",
        "vllm.v1.sample.logits_processor.interface",
        "vllm.v1.worker.gpu.sample.logits_processor",
    ):
        try:
            module = __import__(module_name, fromlist=["LogitsProcessor"])
            base = getattr(module, "LogitsProcessor", None)
            if isinstance(base, type):
                return base
        except Exception:
            continue
    return object


_VLLM_LogitsProcessorBase = _load_vllm_logits_processor_base()


# ---------------------------------------------------------------------------
# Tokenizer / vocab discovery (lazy, optional)
# ---------------------------------------------------------------------------


def _normalize_vocab(vocab: Any) -> List[str]:
    if isinstance(vocab, Mapping):
        items: dict[int, str] = {}
        keys = list(vocab.keys())
        values = list(vocab.values())
        keys_int = all(isinstance(k, int) and not isinstance(k, bool) for k in keys)
        values_int = all(
            (isinstance(v, int) and not isinstance(v, bool))
            or (isinstance(v, str) and v.isdigit())
            for v in values
        )
        if keys_int:
            for key, value in vocab.items():
                items[int(key)] = str(value)
        elif values_int:
            for key, value in vocab.items():
                items[int(value)] = str(key)
        else:
            # Fall back to string-int detection on keys first.
            for key, value in vocab.items():
                if isinstance(key, str) and key.isdigit():
                    items[int(key)] = str(value)
                elif isinstance(value, str) and value.isdigit():
                    items[int(value)] = str(key)
        if not items:
            return []
        max_id = max(items)
        out = [f"<unused_{i}>" for i in range(max_id + 1)]
        for idx, text in items.items():
            if 0 <= idx < len(out):
                out[idx] = text
        return out
    if isinstance(vocab, (list, tuple)):
        return [str(v) for v in vocab]
    raise ValueError("vocab must be a mapping or sequence of token strings")


def _vocab_from_tokenizer(tokenizer: Any) -> Any:
    if tokenizer is None:
        return None
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
            if isinstance(vocab, Mapping) and vocab:
                return vocab
        except Exception:
            pass
    if hasattr(tokenizer, "__len__"):
        inv: dict[int, str] = {}
        n = len(tokenizer)
        for idx in range(int(n)):
            try:
                inv[idx] = tokenizer.decode([idx], skip_special_tokens=False)
            except Exception:
                continue
        if inv:
            return inv
    return None


def _extract_config_path(vllm_config: Any) -> Optional[str]:
    if vllm_config is None:
        return None
    candidates = []
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is not None:
        for attr in ("tokenizer", "model", "model_name_or_path"):
            value = getattr(model_config, attr, None)
            if isinstance(value, str) and value:
                candidates.append(value)
        hf_cfg = getattr(model_config, "hf_config", None)
        if hf_cfg is not None:
            for attr in ("_name_or_path", "name_or_path"):
                value = getattr(hf_cfg, attr, None)
                if isinstance(value, str) and value:
                    candidates.append(value)
        for attr in ("tokenizer", "model", "model_name_or_path"):
            value = getattr(vllm_config, attr, None)
            if isinstance(value, str) and value:
                candidates.append(value)
    return candidates[0] if candidates else None


def _load_hf_tokenizer(path: str) -> Any:
    try:
        from transformers import AutoTokenizer  # lazy optional
    except Exception:
        return None
    for local_only in (True, False):
        try:
            return AutoTokenizer.from_pretrained(path, local_files_only=local_only)
        except Exception:
            continue
    return None


def _extract_eos_ids(vllm_config: Any, tokenizer: Any) -> Tuple[int, ...]:
    found: list[int] = []

    def _add(value: Any) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, int):
            if value >= 0 and value not in found:
                found.append(int(value))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                _add(item)

    if vllm_config is not None:
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is not None:
            getter = getattr(model_config, "get_eos_token_id", None)
            if callable(getter):
                try:
                    _add(getter())
                except Exception:
                    pass
            _add(getattr(model_config, "eos_token_id", None))
            hf_config = getattr(model_config, "hf_config", None)
            if hf_config is not None:
                _add(getattr(hf_config, "eos_token_id", None))
            hf_text = getattr(model_config, "hf_text_config", None)
            if hf_text is not None:
                _add(getattr(hf_text, "eos_token_id", None))
        _add(getattr(vllm_config, "eos_token_id", None))
    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if not found:
        found.append(0)
    return tuple(found)


# ---------------------------------------------------------------------------
# XGrammar / builtin per-row constraints
# ---------------------------------------------------------------------------


class _RowConstraint:
    """Independent per-request grammar constraint state.

    Each request owns its own matcher so moving rows in the persistent batch
    simply moves the whole object; no row-indexed grammar state can leak.
    """

    def __init__(
        self,
        schema: Mapping[str, Any],
        *,
        tokenizer: Any = None,
        vocab: Any = None,
        eos_ids: Sequence[int] = (),
        provider: Optional[str] = None,
        compile_cache: Optional[dict[str, Any]] = None,
        compile_stats: Optional[dict[str, int]] = None,
    ) -> None:
        self.schema = copy.deepcopy(dict(schema))
        self.schema_hash = order_preserving_schema_hash(self.schema)
        # Critical: never sort keys before XGrammar compilation. Sorting would
        # force `a,b,k,op` instead of the trained `op,a,b,k` order.
        self.schema_text = order_preserving_schema_text(self.schema)
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.eos_ids = tuple(int(v) for v in eos_ids)
        self.requested_provider = provider
        if provider in (None, "auto"):
            if provider_available("xgrammar") and (tokenizer is not None or vocab is not None):
                self.provider = "xgrammar"
            else:
                self.provider = "builtin"
        else:
            self.provider = str(provider)
        self._compile_cache = compile_cache if compile_cache is not None else {}
        self._compile_stats = compile_stats if compile_stats is not None else {}
        self._native_tried = False
        self._native_ok = False
        self._xgr: Any = None
        self._matcher: Any = None
        self._grammar_vocab_size: int = 0
        self._builtin: Optional[ConstrainedJSONBackend] = None
        self._builtin_tried = False
        self.accepted_tokens: list[int] = []

    # -- xgrammar -----------------------------------------------------------
    def _raw_vocab_entry(self) -> dict[str, Any]:
        import xgrammar as xgr  # type: ignore

        vocab_value = self.vocab
        if vocab_value is None and self.tokenizer is not None:
            vocab_value = _vocab_from_tokenizer(self.tokenizer)
            self.vocab = vocab_value
        vocab_list = _normalize_vocab(vocab_value)
        if not vocab_list:
            raise BackendUnavailableError("empty vocab for xgrammar")
        key = (
            "raw-vocab:"
            + hashlib.sha256("\x1f".join(vocab_list).encode("utf-8")).hexdigest()
            + ":"
            + ",".join(str(v) for v in self.eos_ids)
        )
        cached = self._compile_cache.get(key)
        if isinstance(cached, dict) and "tokenizer_info" in cached:
            return cached
        try:
            info = xgr.TokenizerInfo(
                vocab_list,
                xgr.VocabType.RAW,
                stop_token_ids=list(self.eos_ids) or None,
                vocab_size=len(vocab_list),
            )
        except TypeError:  # pragma: no cover - older xgrammar
            info = xgr.TokenizerInfo(vocab_list, xgr.VocabType.RAW)
        entry = {"tokenizer_info": info, "tok_key": key}
        self._compile_cache[key] = entry
        return entry

    def _tokenizer_info(self) -> Any:
        # Prefer an explicit raw vocab when supplied (CPU tests / custom
        # tokenizers); otherwise use the HuggingFace tokenizer adapter and fall
        # back to its decoded vocab mapping if that fails.
        if self.vocab is not None:
            return self._raw_vocab_entry()
        if self.tokenizer is not None:
            key = f"hf-tokenizer:{id(self.tokenizer)}:{','.join(str(v) for v in self.eos_ids)}"
            cached = self._compile_cache.get(key)
            if isinstance(cached, dict) and "tokenizer_info" in cached:
                return cached
            try:
                import xgrammar as xgr  # type: ignore

                try:
                    info = xgr.TokenizerInfo.from_huggingface(
                        self.tokenizer,
                        stop_token_ids=list(self.eos_ids) or None,
                    )
                except TypeError:  # pragma: no cover - older xgrammar
                    info = xgr.TokenizerInfo.from_huggingface(self.tokenizer)
                entry = {"tokenizer_info": info, "tok_key": key}
                self._compile_cache[key] = entry
                return entry
            except Exception:
                return self._raw_vocab_entry()
        raise BackendUnavailableError(
            "ONBLogitsProcessor requires a tokenizer/vocab to compile XGrammar"
        )

    def _ensure_native(self) -> bool:
        if self._native_tried:
            return self._native_ok
        self._native_tried = True
        if self.provider != "xgrammar":
            return False
        try:
            import xgrammar as xgr  # type: ignore

            self._xgr = xgr
            tok_entry = self._tokenizer_info()
            tok_info = tok_entry["tokenizer_info"]
            tok_key = tok_entry["tok_key"]
            self._grammar_vocab_size = int(
                getattr(tok_info, "vocab_size", 0)
                or len(_normalize_vocab(self.vocab))
                or (len(self.tokenizer) if self.tokenizer is not None else 0)
            )
            cache_key = f"{tok_key}::{self.schema_hash}:{self.schema_text}"
            compiled = self._compile_cache.get(cache_key)
            if compiled is None:
                t0 = time.perf_counter()
                compiler = xgr.GrammarCompiler(tok_info)
                try:
                    compiled = compiler.compile_json_schema(
                        self.schema_text,
                        any_whitespace=False,
                        separators=(",", ":"),
                    )
                except TypeError:  # pragma: no cover - older xgrammar
                    try:
                        compiled = compiler.compile_json_schema(
                            self.schema_text, any_whitespace=False
                        )
                    except TypeError:
                        compiled = compiler.compile_json_schema(self.schema_text)
                self._compile_stats["compile_calls"] = (
                    int(self._compile_stats.get("compile_calls", 0)) + 1
                )
                self._compile_stats["last_compile_ms"] = (
                    time.perf_counter() - t0
                ) * 1000.0
                self._compile_cache[cache_key] = compiled
            else:
                self._compile_stats["compile_cache_hits"] = (
                    int(self._compile_stats.get("compile_cache_hits", 0)) + 1
                )
            self._matcher = xgr.GrammarMatcher(compiled)
            self._native_ok = True
        except Exception:
            self._native_ok = False
            self._matcher = None
        return self._native_ok

    def _ensure_builtin(self) -> ConstrainedJSONBackend:
        if self._builtin is not None:
            return self._builtin
        if self._builtin_tried:
            assert self._builtin is not None
            return self._builtin
        self._builtin_tried = True
        if self.tokenizer is None and self.vocab is None:
            raise BackendUnavailableError(
                "ONBLogitsProcessor requires a tokenizer or vocab for constrained JSON"
            )
        builtin_vocab = None
        if self.tokenizer is None and self.vocab is not None:
            normalized = _normalize_vocab(self.vocab)
            builtin_vocab = {idx: tok for idx, tok in enumerate(normalized)}
        backend = ConstrainedJSONBackend(
            provider="builtin",
            tokenizer=self.tokenizer,
            vocab=builtin_vocab,
            eos_token_id=self.eos_ids[0] if self.eos_ids else None,
        )
        backend.activate(schema=self.schema)
        self._builtin = backend
        return backend

    # -- state updates / masking -------------------------------------------
    def accept(self, token_id: int) -> bool:
        tid = int(token_id)
        self.accepted_tokens.append(tid)
        if self._ensure_native() and self._matcher is not None:
            try:
                return bool(self._matcher.accept_token(tid))
            except Exception:
                return False
        return True

    def mask_row(
        self,
        row_logits: torch.Tensor,
        *,
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if self._ensure_native() and self._matcher is not None:
            xgr = self._xgr
            vocab = int(row_logits.shape[-1])
            grammar_vocab = int(self._grammar_vocab_size or vocab)
            grammar_vocab = max(1, min(grammar_vocab, vocab))
            alloc = getattr(xgr, "allocate_token_bitmask", None)
            if callable(alloc):
                bitmask = alloc(1, grammar_vocab)
            else:  # pragma: no cover - older xgrammar
                bitmask = torch.full(
                    (1, max(1, (grammar_vocab + 31) // 32)),
                    -1,
                    dtype=torch.int32,
                )
            self._matcher.fill_next_token_bitmask(bitmask, 0)
            bitmask = bitmask.to(row_logits.device)
            out = row_logits.clone().unsqueeze(0)
            applied = False
            apply_inplace = getattr(xgr, "apply_token_bitmask_inplace", None)
            if callable(apply_inplace):
                try:
                    if grammar_vocab < vocab:
                        sub = out[:, :grammar_vocab].clone()
                        apply_inplace(sub, bitmask, vocab_size=grammar_vocab)
                        out[:, :grammar_vocab] = sub
                        out[:, grammar_vocab:] = float("-inf")
                    else:
                        apply_inplace(out, bitmask, vocab_size=vocab)
                    applied = True
                except Exception:
                    applied = False
            if not applied:
                out = row_logits.clone().unsqueeze(0)
                words = bitmask.to(torch.int64)
                shifts = torch.arange(
                    32, device=words.device, dtype=torch.int64
                ).view(1, 1, 32)
                bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(1, -1)
                allowed = torch.zeros(
                    (1, vocab), dtype=torch.bool, device=row_logits.device
                )
                allowed[:, :grammar_vocab] = bits[:, :grammar_vocab].bool().to(
                    row_logits.device
                )
                out = out.masked_fill(~allowed, float("-inf"))
            return out.squeeze(0)
        # Builtin fallback (dependency-free, schema-valid JSON).
        backend = self._ensure_builtin()
        return backend.mask_logits(
            row_logits,
            prefix_ids=list(prefix_ids or ()),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "schema_contract": SCHEMA_CONTRACT,
            "schema_hash": self.schema_hash,
            "order_preserving_schema_hash": self.schema_hash,
            "property_order_preserved": True,
            "accepted_tokens": len(self.accepted_tokens),
            "native_ready": bool(self._native_ok),
        }


# ---------------------------------------------------------------------------
# Persistent batch row state
# ---------------------------------------------------------------------------


@dataclass
class _RowState:
    slot: int
    mode: str
    sampling_params: Any = None
    prompt_ids: Any = None
    output_ids: Any = None
    extra: dict[str, Any] = field(default_factory=dict)
    cartridge: Any = None
    override_action: Any = None
    schema: Optional[Dict[str, Any]] = None
    schema_hash: Optional[str] = None
    constraint: Optional[_RowConstraint] = None
    synced_len: int = 0
    steps_seen: int = 0
    masked_steps: int = 0
    override_forced_steps: int = 0
    modulation_allowed: bool = False

    def output_list(self) -> list[int]:
        ids = self.output_ids
        if ids is None:
            return []
        if isinstance(ids, list):
            return ids
        return list(ids)

    def fresh_output_count(self) -> int:
        if self.output_ids is None:
            return 0
        return len(self.output_ids)

    def summary(self, eos_ids: Sequence[int]) -> dict[str, Any]:
        outs = self.output_list()
        eos = set(int(v) for v in eos_ids)
        return {
            "slot": int(self.slot),
            "mode": self.mode,
            "override_action": self.override_action,
            "cartridge": self.cartridge if isinstance(self.cartridge, (str, type(None))) else dict(self.cartridge),
            "schema_hash": self.schema_hash,
            "schema_contract": SCHEMA_CONTRACT if self.schema is not None else None,
            "property_order_preserved": True if self.schema is not None else None,
            "steps_seen": int(self.steps_seen),
            "masked_steps": int(self.masked_steps),
            "override_forced_steps": int(self.override_forced_steps),
            "generated_tokens": len(outs),
            "content_tokens_emitted": sum(1 for t in outs if int(t) not in eos),
            "modulation_active": bool(
                self.mode == MODE_ACTIVE and self.modulation_allowed
            ),
            "idle_zdrift_untouched": bool(self.mode == MODE_IDLE),
            "grammar": self.constraint.describe() if self.constraint is not None else None,
        }


class ONBLogitsProcessor(_VLLM_LogitsProcessorBase):
    """Out-of-tree vLLM V1 mixed-batch logits processor for ONB."""

    plugin_name = "onb"
    schema_contract = SCHEMA_CONTRACT

    def __init__(
        self,
        vllm_config: Any = None,
        device: Any = None,
        is_pin_memory: bool = False,
        *,
        eos_token_id: Any = None,
        eos_token_ids: Optional[Sequence[int]] = None,
        tokenizer: Any = None,
        vocab: Any = None,
        provider: Optional[str] = None,
        max_batch_size: int = 4096,
        strict: bool = True,
    ) -> None:
        self.vllm_config = vllm_config
        if device is None:
            device = torch.device("cpu")
        elif not isinstance(device, torch.device):
            try:
                device = torch.device(str(device))
            except Exception:
                device = torch.device("cpu")
        self.device = device
        self.is_pin_memory = bool(is_pin_memory)
        self.max_batch_size = int(max_batch_size)
        self.strict = bool(strict)
        self.provider = provider
        self._tokenizer = tokenizer
        self._tokenizer_resolved = tokenizer is not None
        self._vocab = vocab
        self._eos_explicit = (
            tuple(int(v) for v in eos_token_ids)
            if eos_token_ids is not None
            else (
                (eos_token_id,) if isinstance(eos_token_id, int) else tuple(eos_token_id)
                if isinstance(eos_token_id, (list, tuple))
                else None
            )
        )
        self._eos_resolved = self._eos_explicit is not None
        self._eos_ids: Tuple[int, ...] = self._eos_explicit or (0,)
        self._rows: list[Optional[_RowState]] = []
        self.batch_size: int = 0
        self._compile_cache: dict[str, Any] = {}
        self._compile_stats: dict[str, int] = {
            "compile_calls": 0,
            "compile_cache_hits": 0,
            "matcher_builds": 0,
        }
        # Optional diagnostics used only by the budgeted live GPU smoke script
        # (disabled by default; no tensor syncs in normal serving).
        self._smoke_probe_path = os.environ.get("ONB_VLLM_SMOKE_PROBE")
        self._probe_step = 0

    def _probe(self, record: Mapping[str, Any]) -> None:
        if not self._smoke_probe_path:
            return
        try:
            self._probe_step += 1
            payload = {"call": self._probe_step, **dict(record)}
            with open(self._smoke_probe_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True) + "\n")
        except Exception:
            pass

    # -- config/resource discovery -----------------------------------------
    def _resolve_resources(self) -> None:
        if not self._tokenizer_resolved:
            self._tokenizer_resolved = True
            path = os.environ.get("ONB_VLLM_TOKENIZER") or _extract_config_path(
                self.vllm_config
            )
            if path:
                self._tokenizer = _load_hf_tokenizer(str(path))
        if self._vocab is None:
            env_vocab = os.environ.get("ONB_VLLM_VOCAB_JSON")
            if env_vocab and os.path.isfile(env_vocab):
                try:
                    with open(env_vocab, "r", encoding="utf-8") as fh:
                        self._vocab = json.load(fh)
                except Exception:
                    self._vocab = None
            if self._vocab is None and self._tokenizer is not None:
                self._vocab = _vocab_from_tokenizer(self._tokenizer)
        if not self._eos_resolved:
            self._eos_resolved = True
            self._eos_ids = _extract_eos_ids(self.vllm_config, self._tokenizer)

    @property
    def eos_token_ids(self) -> Tuple[int, ...]:
        self._resolve_resources()
        return tuple(self._eos_ids)

    @property
    def tokenizer(self) -> Any:
        self._resolve_resources()
        return self._tokenizer

    @property
    def vocab(self) -> Any:
        self._resolve_resources()
        return self._vocab

    # -- vLLM interface: validation ----------------------------------------
    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        """Validate custom ``onb_*`` args at request admission."""
        parse_onb_extra_args(sampling_params)

    # -- persistent batch state --------------------------------------------
    def _new_state(
        self,
        slot: int,
        sampling_params: Any,
        prompt_ids: Any = None,
        output_ids: Any = None,
    ) -> _RowState:
        parsed = parse_onb_extra_args(sampling_params)
        override = bool(parsed["override"])
        template = parsed["schema_template"]
        entity_slots = parsed["entity_slots"]
        schema: Optional[Dict[str, Any]] = None
        schema_hash: Optional[str] = None
        constraint: Optional[_RowConstraint] = None
        mode = MODE_IDLE
        modulation = False
        if override:
            mode = MODE_OVERRIDE
            modulation = False
        elif template is not None:
            mode = MODE_ACTIVE
            modulation = bool(parsed["cartridge"])
            self._resolve_resources()
            schema, schema_hash = resolve_schema_template(template, entity_slots)
            try:
                constraint = _RowConstraint(
                    schema,
                    tokenizer=self._tokenizer,
                    vocab=self._vocab if self._tokenizer is None else None,
                    eos_ids=self.eos_token_ids,
                    provider=self.provider,
                    compile_cache=self._compile_cache,
                    compile_stats=self._compile_stats,
                )
            except Exception:
                if self.strict:
                    raise
                constraint = None
        elif parsed["cartridge"] is not None:
            # A cartridge-only active row has no logits constraint; LoRA
            # modulation is handled by vLLM's LoRA runtime, so logits stay
            # untouched (0.0 drift) and mode remains IDLE for logits purposes.
            mode = MODE_IDLE
            modulation = False
        state = _RowState(
            slot=int(slot),
            mode=mode,
            sampling_params=sampling_params,
            prompt_ids=prompt_ids,
            output_ids=output_ids,
            extra=dict(parsed["raw"]),
            cartridge=parsed["cartridge"],
            override_action=parsed["override_action"],
            schema=schema,
            schema_hash=schema_hash,
            constraint=constraint,
            modulation_allowed=modulation,
        )
        if constraint is not None:
            self._compile_stats["matcher_builds"] = (
                int(self._compile_stats.get("matcher_builds", 0)) + 1
            )
        return state

    def _entry_parts(self, entry: Any) -> Tuple[int, Any, Any, Any]:
        if isinstance(entry, (tuple, list)):
            if len(entry) >= 4:
                idx, params, prompt_ids, output_ids = entry[0], entry[1], entry[2], entry[3]
            elif len(entry) == 3:
                idx, params, prompt_ids = entry
                output_ids = []
            elif len(entry) == 2:
                idx, params = entry
                prompt_ids, output_ids = [], []
            else:
                raise ValueError(f"invalid added request tuple: {entry!r}")
            return int(idx), params, prompt_ids, output_ids
        idx = getattr(entry, "index", getattr(entry, "req_idx", None))
        params = getattr(entry, "params", getattr(entry, "sampling_params", None))
        prompt_ids = getattr(entry, "prompt_token_ids", getattr(entry, "prompt_ids", []))
        output_ids = getattr(entry, "output_token_ids", getattr(entry, "output_ids", []))
        if idx is None:
            raise ValueError(f"added request has no index: {entry!r}")
        return int(idx), params, list(prompt_ids or []), list(output_ids or [])

    @staticmethod
    def _move_is_swap(direction: Any, *, implicit: bool = False) -> bool:
        if direction is None:
            return bool(implicit)
        if isinstance(direction, MoveDirectionality):
            return direction is MoveDirectionality.SWAP
        name = getattr(direction, "name", None)
        if name is not None:
            return str(name).upper() == "SWAP"
        text = str(direction).strip().upper()
        return text == "SWAP" or text.endswith(".SWAP")

    def _ensure_rows_len(self, length: int) -> None:
        if length > len(self._rows):
            self._rows.extend([None] * (length - len(self._rows)))

    def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
        """Apply vLLM V1 persistent-batch changes (removed -> added -> moved)."""
        if batch_update is None:
            return
        removed = list(getattr(batch_update, "removed", ()) or ())
        added = list(getattr(batch_update, "added", ()) or ())
        moved = list(getattr(batch_update, "moved", ()) or ())
        # 1) removed indices
        for idx in removed:
            i = int(idx)
            if 0 <= i < len(self._rows):
                self._rows[i] = None
        # 2) added/replaced requests
        for entry in added:
            index, params, prompt_ids, output_ids = self._entry_parts(entry)
            if index < 0:
                raise ValueError(f"negative batch index {index}")
            self._ensure_rows_len(index + 1)
            # Replace discards old request state, including any grammar matcher.
            self._rows[index] = self._new_state(
                index, params, prompt_ids, output_ids
            )
        # 3) moves (unidirectional or swap), applied in list order
        for move in moved:
            if isinstance(move, (tuple, list)):
                if len(move) >= 3:
                    src, dst, direction = int(move[0]), int(move[1]), move[2]
                    swap = self._move_is_swap(direction)
                elif len(move) == 2:
                    src, dst = int(move[0]), int(move[1])
                    swap = self._move_is_swap(None, implicit=True)
                else:
                    raise ValueError(f"invalid moved entry: {move!r}")
            else:
                src = int(getattr(move, "src", getattr(move, "old_index", 0)))
                dst = int(getattr(move, "dst", getattr(move, "new_index", 0)))
                direction = getattr(move, "direction", getattr(move, "directionality", None))
                swap = self._move_is_swap(direction)
            if src == dst:
                continue
            need = max(src, dst) + 1
            self._ensure_rows_len(need)
            if swap:
                self._rows[src], self._rows[dst] = self._rows[dst], self._rows[src]
            else:
                state = self._rows[src]
                self._rows[src] = None
                self._rows[dst] = state
        new_size = int(getattr(batch_update, "batch_size", len(self._rows)))
        if new_size < 0:
            raise ValueError("batch_size must be >= 0")
        self.batch_size = new_size
        if new_size < len(self._rows):
            # Requests past the condensed batch are gone; drop their state.
            for idx in range(new_size, len(self._rows)):
                if self._rows[idx] is not None:
                    self._rows[idx] = None
            self._rows = self._rows[:new_size]
        elif new_size > len(self._rows):
            self._ensure_rows_len(new_size)

    # -- newer Model Runner V2 convenience API -----------------------------
    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        idx = int(req_idx)
        self._ensure_rows_len(idx + 1)
        state = self._new_state(idx, sampling_params, [], [])
        self._rows[idx] = state
        self.batch_size = max(self.batch_size, idx + 1)
        return bool(state.mode != MODE_IDLE)

    def apply_staged_writes(self) -> None:
        # CPU metadata is updated synchronously; record lists are references.
        return None

    # -- logits masking -----------------------------------------------------
    def _slot_mapping(
        self, metadata: Any, num_rows: int
    ) -> Optional[list[int]]:
        if metadata is None:
            return None
        for attr in ("expanded_idx_mapping", "row_to_slot", "slot_indices"):
            value = getattr(metadata, attr, None)
            if value is None and isinstance(metadata, Mapping):
                value = metadata.get(attr)
            if value is None:
                continue
            try:
                if hasattr(value, "tolist"):
                    return [int(v) for v in value.tolist()]
                return [int(v) for v in value]
            except Exception:
                continue
        return None

    def _mask_override_row(self, row: torch.Tensor) -> torch.Tensor:
        vocab = int(row.shape[-1])
        eos = [tid for tid in self.eos_token_ids if 0 <= int(tid) < vocab]
        if not eos:
            raise BackendUnavailableError(
                "SECURITY_OVERRIDE cannot force EOS: no valid eos_token_id in vocab"
            )
        out = torch.full_like(row, float("-inf"))
        for tid in eos:
            val = row[tid]
            out[tid] = val if bool(torch.isfinite(val)) else 0.0
        return out

    def apply(self, logits: torch.Tensor, metadata: Any = None) -> torch.Tensor:
        """Mask active/override rows; leave IDLE rows bit-identical."""
        if not isinstance(logits, torch.Tensor):
            raise TypeError("ONBLogitsProcessor.apply expects a torch.Tensor")
        squeeze = False
        if logits.dim() == 1:
            squeeze = True
            logits_2d = logits.unsqueeze(0)
        else:
            logits_2d = logits
        if logits_2d.dim() != 2:
            raise ValueError(
                f"logits must be [B, V] or [V], got shape {tuple(logits.shape)}"
            )
        num_rows = int(logits_2d.shape[0])
        mapping = self._slot_mapping(metadata, num_rows)
        row_slots: list[int] = []
        any_work = False
        for row_idx in range(num_rows):
            if mapping is not None and row_idx < len(mapping):
                slot = int(mapping[row_idx])
            else:
                slot = row_idx
            row_slots.append(slot)
            state = self._rows[slot] if 0 <= slot < len(self._rows) else None
            if state is not None and state.mode != MODE_IDLE:
                any_work = True
        if not any_work:
            # Strict idle bypass: preserve the exact tensor object/value.
            self._probe({
                "num_rows": num_rows,
                "num_idle": num_rows,
                "num_active": 0,
                "num_override": 0,
                "idle_max_abs_diff": 0.0,
                "all_idle_exact_object": True,
            })
            return logits
        out = logits_2d.clone()
        idle_rows: list[int] = []
        for row_idx, slot in enumerate(row_slots):
            state = self._rows[slot] if 0 <= slot < len(self._rows) else None
            if state is None or state.mode == MODE_IDLE:
                idle_rows.append(row_idx)
                continue
            state.steps_seen += 1
            if state.mode == MODE_OVERRIDE:
                out[row_idx] = self._mask_override_row(logits_2d[row_idx])
                state.override_forced_steps += 1
                state.modulation_allowed = False
                continue
            if state.mode == MODE_ACTIVE and state.constraint is not None:
                # Sync grammar matcher with any new generated tokens since the
                # previous step (output_token_ids is a live reference in V1).
                outs = state.output_list()
                while state.synced_len < len(outs):
                    state.constraint.accept(int(outs[state.synced_len]))
                    state.synced_len += 1
                out[row_idx] = state.constraint.mask_row(
                    logits_2d[row_idx],
                    prefix_ids=outs,
                )
                state.masked_steps += 1
        if self._smoke_probe_path:
            idle_diff = 0.0
            if idle_rows:
                diff_tensor = (out[idle_rows] - logits_2d[idle_rows]).abs()
                idle_diff = float(diff_tensor.max().item())
            modes = [
                (self._rows[slot].mode if 0 <= slot < len(self._rows) and self._rows[slot] is not None else MODE_IDLE)
                for slot in row_slots
            ]
            self._probe({
                "num_rows": num_rows,
                "num_idle": modes.count(MODE_IDLE),
                "num_active": modes.count(MODE_ACTIVE),
                "num_override": modes.count(MODE_OVERRIDE),
                "idle_rows": idle_rows,
                "idle_max_abs_diff": idle_diff,
                "mixed_batch": len(set(modes)) > 1,
                "all_idle_exact_object": False,
            })
        return out.squeeze(0) if squeeze else out

    __call__ = apply

    # -- vLLM interface: argmax/block invariants ---------------------------
    def is_argmax_invariant(self) -> bool:
        # Override and schema masks change the sampled argmax.
        return False

    # -- observability / test helpers --------------------------------------
    def row_states(self) -> list[Optional[dict[str, Any]]]:
        eos = self.eos_token_ids
        return [
            state.summary(eos) if state is not None else None
            for state in self._rows
        ]

    def state_at(self, slot: int) -> Optional[_RowState]:
        if 0 <= int(slot) < len(self._rows):
            return self._rows[int(slot)]
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "schema_contract": SCHEMA_CONTRACT,
            "class": "ONBLogitsProcessor",
            "batch_size": int(self.batch_size),
            "rows": len(self._rows),
            "eos_token_ids": list(self.eos_token_ids),
            "provider": self.provider or "auto",
            "property_order_preserved": True,
            "idle_bypass_invariant": True,
            "compile_stats": dict(self._compile_stats),
            "modes": [
                (s.mode if s is not None else MODE_IDLE) for s in self._rows
            ],
        }


__all__ = [
    "MODE_IDLE",
    "MODE_ACTIVE",
    "MODE_OVERRIDE",
    "MODES",
    "ONB_EXTRA_KEYS",
    "ONBLogitsProcessor",
    "parse_onb_extra_args",
    "parse_override_action",
    "extract_extra_args",
    "resolve_schema_template",
]
