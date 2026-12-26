"""Reusable multi-round mixed-role loop harness for vLLM V1 + ONB.

This module is deliberately benchmark-agnostic and import-light: importing it
never imports ``vllm`` or ``torch``.  It drives mixed batches of

* ``IDLE`` — pass-through request with no ONB extra args and no LoRA adapter;
* ``ACTIVE`` — ``LoRA[> L_fork]`` or ``.nmod v2`` cartridge plus an optional
  dynamic ``onb.schema.v2`` grammar template (property order preserved,
  ``sort_keys=False`` explicitly flagged);
* ``SECURITY_OVERRIDE`` — fail-closed request (``0`` content tokens expected).

over **one resident** vLLM V1 engine for up to ``R <= 3`` rounds, and emits
JSON/JSONL metrics with explicit numerator/denominator scopes compatible with
``onb-swarm``'s ``bench_stats`` helpers.

CPU unit tests can inject a mock engine implementing
``generate(prompts, sampling_params, lora_request=None)`` and a custom
``sampling_params_factory``; no GPU or ``vllm`` package is required.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOOP_SCHEMA = "onb.vllm_loop.v1"
MAX_ROUNDS = 3

ROLE_IDLE = "IDLE"
ROLE_ACTIVE = "ACTIVE"
ROLE_SECURITY_OVERRIDE = "SECURITY_OVERRIDE"
ROLES = (ROLE_IDLE, ROLE_ACTIVE, ROLE_SECURITY_OVERRIDE)

_ROLE_ALIASES = {
    "IDLE": ROLE_IDLE,
    "IDLE_PASSTHROUGH": ROLE_IDLE,
    "IDLE-PASSTHROUGH": ROLE_IDLE,
    "PASSTHROUGH": ROLE_IDLE,
    "ACTIVE": ROLE_ACTIVE,
    "SECURITY_OVERRIDE": ROLE_SECURITY_OVERRIDE,
    "SECURITY-OVERRIDE": ROLE_SECURITY_OVERRIDE,
    "SECURITYOVERRIDE": ROLE_SECURITY_OVERRIDE,
    "OVERRIDE": ROLE_SECURITY_OVERRIDE,
}

ONT_SCHEMA_SORT_KEYS_FLAG = "onb_schema_sort_keys"
EXTRA_OVERRIDE_ACTION = "onb_override_action"
EXTRA_CARTRIDGE = "onb_cartridge"
EXTRA_SCHEMA_TEMPLATE = "onb_schema_template"
EXTRA_ENTITY_SLOTS = "onb_entity_slots"

DEFAULT_LOGITS_PROCESSOR_PATH = (
    "onb.vllm_plugin.logits_processor:ONBLogitsProcessor"
)


class LoopContractError(ValueError):
    """Raised when a loop plan or engine contract is invalid."""


def normalize_role(role: Any) -> str:
    text = str(role or "").strip().upper().replace(" ", "_")
    if text not in _ROLE_ALIASES:
        raise LoopContractError(
            f"unknown role {role!r}; expected one of {ROLES}"
        )
    return _ROLE_ALIASES[text]


def _ordered_copy(value: Any) -> Any:
    """Deep-copy mappings while preserving property insertion order."""
    if isinstance(value, Mapping):
        return {str(k): _ordered_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_ordered_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_ordered_copy(v) for v in value)
    return copy.deepcopy(value)


def _property_order_paths(node: Any, prefix: str = "") -> list[list[str]]:
    """Return all object-property key orders (pre-order) for auditing."""
    paths: list[list[str]] = []
    if isinstance(node, Mapping):
        keys = [str(k) for k in node.keys()]
        if "properties" in node and isinstance(node.get("properties"), Mapping):
            paths.append([str(k) for k in node["properties"].keys()])
        for key, value in node.items():
            paths.extend(_property_order_paths(value, f"{prefix}/{key}"))
    elif isinstance(node, (list, tuple)):
        for idx, value in enumerate(node):
            paths.extend(_property_order_paths(value, f"{prefix}/{idx}"))
    return paths


@dataclass
class LoopSamplingParams:
    """Dependency-free stand-in with the vLLM ``SamplingParams`` surface."""

    max_tokens: int = 64
    temperature: float = 0.0
    extra_args: Optional[Mapping[str, Any]] = None

    def __init__(
        self,
        max_tokens: int = 64,
        temperature: float = 0.0,
        extra_args: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.extra_args = dict(extra_args) if extra_args is not None else None
        for key, value in kwargs.items():
            setattr(self, key, value)


def default_sampling_params_factory(**kwargs: Any) -> Any:
    """Use real ``vllm.SamplingParams`` when available, else local shim."""
    try:
        from vllm import SamplingParams  # type: ignore

        return SamplingParams(**kwargs)
    except Exception:
        return LoopSamplingParams(**kwargs)


@dataclass
class RequestSpec:
    """One request inside a mixed-role round."""

    request_id: str = ""
    role: str = ROLE_IDLE
    prompt: str = ""
    item_id: str = ""
    round: int = 1
    adapter: Optional[str] = None
    cartridge: Optional[Any] = None
    schema_template: Optional[Mapping[str, Any]] = None
    entity_slots: Optional[Mapping[str, Any]] = None
    max_tokens: int = 64
    temperature: float = 0.0
    lora_request: Any = None
    sampling_params_kwargs: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.role = normalize_role(self.role)
        self.round = int(self.round)
        if self.round < 1:
            raise LoopContractError(f"round must be >= 1, got {self.round}")
        if self.round > MAX_ROUNDS:
            raise LoopContractError(
                f"round {self.round} exceeds supported R <= {MAX_ROUNDS}"
            )
        self.prompt = "" if self.prompt is None else str(self.prompt)
        self.max_tokens = int(self.max_tokens)
        if self.max_tokens <= 0:
            raise LoopContractError("max_tokens must be >= 1")
        self.temperature = float(self.temperature)
        if isinstance(self.schema_template, str):
            try:
                parsed = json.loads(self.schema_template)
            except Exception as exc:
                raise LoopContractError(
                    f"schema_template is not valid JSON: {exc}"
                ) from exc
            self.schema_template = parsed
        if self.schema_template is not None:
            if not isinstance(self.schema_template, Mapping):
                raise LoopContractError("schema_template must be a mapping")
            self.schema_template = _ordered_copy(self.schema_template)
        if self.entity_slots is not None:
            if not isinstance(self.entity_slots, Mapping):
                raise LoopContractError("entity_slots must be a mapping")
            self.entity_slots = _ordered_copy(self.entity_slots)
        self.sampling_params_kwargs = dict(self.sampling_params_kwargs or {})
        self.metadata = dict(self.metadata or {})
        if self.role == ROLE_ACTIVE and not (
            self.adapter
            or self.cartridge
            or self.schema_template is not None
            or self.sampling_params_kwargs
        ):
            raise LoopContractError(
                "ACTIVE request requires an adapter, cartridge, or schema_template"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RequestSpec":
        if not isinstance(data, Mapping):
            raise LoopContractError(f"request spec must be a mapping, got {type(data).__name__}")
        known = {
            "request_id", "id", "role", "mode", "prompt", "item_id", "round",
            "round_index", "adapter", "adapter_name", "cartridge", "onb_cartridge",
            "schema_template", "onb_schema_template", "schema",
            "entity_slots", "onb_entity_slots", "max_tokens", "temperature",
            "lora_request", "sampling_params_kwargs", "metadata",
        }
        metadata = dict(data.get("metadata") or {})
        for key, value in data.items():
            if key not in known:
                metadata.setdefault(str(key), value)
        schema = data.get("schema_template")
        if schema is None:
            schema = data.get("onb_schema_template")
        if schema is None:
            schema = data.get("schema")
        entity_slots = data.get("entity_slots")
        if entity_slots is None:
            entity_slots = data.get("onb_entity_slots")
        adapter = data.get("adapter")
        if adapter is None:
            adapter = data.get("adapter_name")
        if adapter is not None:
            adapter = str(adapter)
        cartridge = data.get("cartridge")
        if cartridge is None:
            cartridge = data.get("onb_cartridge")
        round_value = data.get("round", data.get("round_index", 1))
        request_id = data.get("request_id", data.get("id", ""))
        return cls(
            request_id="" if request_id is None else str(request_id),
            role=data.get("role", data.get("mode", ROLE_IDLE)),
            prompt=data.get("prompt", ""),
            item_id="" if data.get("item_id") is None else str(data.get("item_id")),
            round=int(round_value if round_value is not None else 1),
            adapter=adapter,
            cartridge=cartridge,
            schema_template=schema,
            entity_slots=entity_slots,
            max_tokens=int(data.get("max_tokens", 64)),
            temperature=float(data.get("temperature", 0.0)),
            lora_request=data.get("lora_request"),
            sampling_params_kwargs=dict(data.get("sampling_params_kwargs") or {}),
            metadata=metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "role": self.role,
            "prompt": self.prompt,
            "item_id": self.item_id,
            "round": int(self.round),
            "adapter": self.adapter,
            "cartridge": _ordered_copy(self.cartridge),
            "schema_template": _ordered_copy(self.schema_template),
            "entity_slots": _ordered_copy(self.entity_slots),
            "max_tokens": int(self.max_tokens),
            "temperature": float(self.temperature),
            "sampling_params_kwargs": dict(self.sampling_params_kwargs),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RoundPlan:
    round: int
    requests: List[RequestSpec]


@dataclass
class EngineConfig:
    """Configuration for one resident vLLM V1 engine.

    ``enforce_eager`` defaults to ``False`` (CUDA graphs ON) for L4/Ada+.
    T4 (sm_75) users should pass ``dtype="float16", enforce_eager=True``.
    """

    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "auto"
    enforce_eager: bool = False
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.70
    max_num_seqs: int = 8
    enable_lora: Optional[bool] = None
    max_loras: int = 1
    max_lora_rank: int = 16
    trust_remote_code: bool = False
    disable_log_stats: bool = True
    eos_token_ids: Optional[Tuple[int, ...]] = None
    logits_processors: Tuple[str, ...] = (DEFAULT_LOGITS_PROCESSOR_PATH,)
    extra_engine_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_vllm_kwargs(self, *, adapters_present: bool = False) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "dtype": self.dtype,
            "enforce_eager": bool(self.enforce_eager),
            "max_model_len": int(self.max_model_len),
            "gpu_memory_utilization": float(self.gpu_memory_utilization),
            "max_num_seqs": int(self.max_num_seqs),
            "disable_log_stats": bool(self.disable_log_stats),
        }
        if self.trust_remote_code:
            kwargs["trust_remote_code"] = True
        if self.logits_processors:
            kwargs["logits_processors"] = list(self.logits_processors)
        use_lora = adapters_present if self.enable_lora is None else bool(self.enable_lora)
        if use_lora:
            kwargs.update(
                {
                    "enable_lora": True,
                    "max_loras": int(self.max_loras),
                    "max_lora_rank": int(self.max_lora_rank),
                }
            )
        kwargs.update(dict(self.extra_engine_kwargs))
        return kwargs

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "model": self.model,
            "dtype": self.dtype,
            "enforce_eager": bool(self.enforce_eager),
            "max_model_len": int(self.max_model_len),
            "gpu_memory_utilization": float(self.gpu_memory_utilization),
            "max_num_seqs": int(self.max_num_seqs),
            "enable_lora": self.enable_lora,
            "max_loras": int(self.max_loras),
            "max_lora_rank": int(self.max_lora_rank),
            "trust_remote_code": bool(self.trust_remote_code),
            "logits_processors": list(self.logits_processors),
            "eos_token_ids": list(self.eos_token_ids) if self.eos_token_ids else None,
            "extra_engine_kwargs": dict(self.extra_engine_kwargs),
        }
        return out


def build_vllm_engine(
    config: EngineConfig,
    *,
    vllm_module: Any = None,
    adapters_present: bool = False,
) -> Any:
    """Construct one resident ``vllm.LLM`` without importing vLLM eagerly."""
    if vllm_module is None:
        import importlib

        try:
            vllm_module = importlib.import_module("vllm")
        except Exception as exc:
            raise RuntimeError(
                "vllm is not installed; install 'open-neural-bus[vllm]' or "
                "inject a mock engine"
            ) from exc
    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("ONB_VLLM_TOKENIZER", config.model)
    if adapters_present:
        os.environ.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "1")
    llm_cls = getattr(vllm_module, "LLM", None)
    if llm_cls is None:
        raise LoopContractError("vllm module does not expose LLM")
    kwargs = config.to_vllm_kwargs(adapters_present=adapters_present)
    return llm_cls(**kwargs)


def make_onb_adapter_resolver(model: Optional[str] = None) -> Callable[[str, str], Any]:
    """Create a fail-closed adapter resolver backed by ``ONBLoRAResolver``."""

    def _resolve(model_name: str, adapter: str) -> Any:
        from .vllm_plugin.lora_resolver import ONBLoRAResolver

        return ONBLoRAResolver().resolve_lora_sync(
            str(model or model_name), str(adapter)
        )

    return _resolve


# ---------------------------------------------------------------------------
# Plan loading / slicing / compiling
# ---------------------------------------------------------------------------


def load_plan(path: str | Path) -> List[Any]:
    """Load JSON list/object or JSONL records from ``path``."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if not stripped:
        return []
    if stripped[0] in "[{":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            if isinstance(data, Mapping):
                if "items" in data and isinstance(data["items"], list):
                    return list(data["items"])
                return [data]
            if isinstance(data, list):
                return list(data)
            raise LoopContractError("plan JSON must be an object or list")
    records: List[Any] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LoopContractError(
                f"invalid JSONL at line {lineno}: {exc}"
            ) from exc
    return records


def _request_default_item_id(idx: int) -> str:
    return f"item-{idx}"


def _collect_items(
    records: Sequence[Any],
) -> List[Tuple[str, Dict[int, List[RequestSpec]]]]:
    """Normalize flat requests and bundled items into ordered plan items."""
    items: Dict[str, Dict[int, List[RequestSpec]]] = {}
    order: List[str] = []
    auto_item_counter = 0
    request_counter = 0

    def ensure_item(item_id: str) -> Dict[int, List[RequestSpec]]:
        if item_id not in items:
            items[item_id] = {}
            order.append(item_id)
        return items[item_id]

    def uniq_request_id(spec: RequestSpec, item_id: str) -> str:
        nonlocal request_counter
        request_counter += 1
        if not spec.request_id:
            return f"{item_id}:r{spec.round}:{request_counter}"
        return spec.request_id

    for rec_idx, record in enumerate(records):
        if isinstance(record, RequestSpec):
            item_id = record.item_id
            if not item_id:
                item_id = _request_default_item_id(auto_item_counter)
                auto_item_counter += 1
            target = ensure_item(item_id)
            record.item_id = item_id
            record.request_id = uniq_request_id(record, item_id)
            target.setdefault(int(record.round), []).append(record)
            continue
        if not isinstance(record, Mapping):
            raise LoopContractError(
                f"plan record must be a mapping/RequestSpec, got {type(record).__name__}"
            )
        if "rounds" in record:
            item_id = str(record.get("item_id", _request_default_item_id(rec_idx)))
            target = ensure_item(item_id)
            rounds_raw = record.get("rounds") or []
            if not isinstance(rounds_raw, (list, tuple)):
                raise LoopContractError("item.rounds must be a list")
            for r_idx, round_entry in enumerate(rounds_raw, start=1):
                if isinstance(round_entry, Mapping) and "requests" in round_entry:
                    round_num = int(round_entry.get("round", r_idx))
                    reqs_raw = round_entry.get("requests") or []
                elif isinstance(round_entry, (list, tuple)):
                    round_num = int(r_idx)
                    reqs_raw = round_entry
                else:
                    round_num = int(r_idx)
                    reqs_raw = [round_entry]
                if not isinstance(reqs_raw, (list, tuple)):
                    raise LoopContractError("round requests must be a list")
                for req_raw in reqs_raw:
                    spec = (
                        req_raw
                        if isinstance(req_raw, RequestSpec)
                        else RequestSpec.from_dict(req_raw)
                    )
                    spec.item_id = item_id
                    spec.round = int(round_num)
                    if spec.round > MAX_ROUNDS:
                        raise LoopContractError(
                            f"round {spec.round} exceeds supported R <= {MAX_ROUNDS}"
                        )
                    spec.request_id = uniq_request_id(spec, item_id)
                    target.setdefault(spec.round, []).append(spec)
            continue
        spec = RequestSpec.from_dict(record)
        item_id = spec.item_id
        if not item_id:
            if "item_id" in record and record.get("item_id") is not None:
                item_id = str(record["item_id"])
            else:
                item_id = _request_default_item_id(auto_item_counter)
                auto_item_counter += 1
        spec.item_id = item_id
        spec.request_id = uniq_request_id(spec, item_id)
        target = ensure_item(item_id)
        target.setdefault(int(spec.round), []).append(spec)
    return [(item_id, items[item_id]) for item_id in order]


def apply_limit(
    records_or_plan: Sequence[Any],
    limit: Optional[int],
) -> List[Any]:
    """Slice by distinct item id before batching (``--limit N`` smoke support)."""
    if limit is None:
        return list(records_or_plan)
    if int(limit) < 0:
        raise LoopContractError("limit must be >= 0")
    items = _collect_items(list(records_or_plan))
    out: List[RequestSpec] = []
    for item_id, rounds in items[: int(limit)]:
        for round_num in sorted(rounds):
            for spec in rounds[round_num]:
                spec.item_id = item_id
                out.append(spec)
    return out


def compile_rounds(
    records: Sequence[Any],
    *,
    limit: Optional[int] = None,
    max_rounds: int = MAX_ROUNDS,
) -> List[RoundPlan]:
    """Compile request records into ordered mixed-role round batches."""
    max_rounds = int(max_rounds)
    if not (1 <= max_rounds <= MAX_ROUNDS):
        raise LoopContractError(
            f"max_rounds must be in 1..{MAX_ROUNDS}, got {max_rounds}"
        )
    item_records = apply_limit(list(records), limit)
    items = _collect_items(item_records)
    by_round: Dict[int, List[RequestSpec]] = {}
    for _item_id, rounds in items:
        for round_num, specs in rounds.items():
            if round_num > max_rounds:
                raise LoopContractError(
                    f"plan round {round_num} exceeds max_rounds={max_rounds}"
                )
            by_round.setdefault(int(round_num), []).extend(specs)
    return [
        RoundPlan(round=int(round_num), requests=by_round[round_num])
        for round_num in sorted(by_round)
        if by_round[round_num]
    ]


# ---------------------------------------------------------------------------
# Request construction / engine execution
# ---------------------------------------------------------------------------


def build_extra_args(spec: RequestSpec) -> Dict[str, Any]:
    """Build role-specific ``SamplingParams.extra_args`` (ordered schema)."""
    if spec.role == ROLE_IDLE:
        return {}
    if spec.role == ROLE_SECURITY_OVERRIDE:
        return {EXTRA_OVERRIDE_ACTION: "SECURITY_OVERRIDE"}
    extra: Dict[str, Any] = {}
    if spec.cartridge is not None:
        extra[EXTRA_CARTRIDGE] = _ordered_copy(spec.cartridge)
    elif spec.adapter is not None:
        extra[EXTRA_CARTRIDGE] = str(spec.adapter)
    if spec.schema_template is not None:
        extra[EXTRA_SCHEMA_TEMPLATE] = _ordered_copy(spec.schema_template)
        # Ordered grammar flag: the processor preserves insertion order and
        # never sorts schema keys (``sort_keys=False``).
        extra[ONT_SCHEMA_SORT_KEYS_FLAG] = False
    if spec.entity_slots:
        extra[EXTRA_ENTITY_SLOTS] = _ordered_copy(spec.entity_slots)
    return extra


def _build_sampling_params(
    spec: RequestSpec,
    factory: Callable[..., Any],
) -> Any:
    extra = build_extra_args(spec)
    kwargs: Dict[str, Any] = {
        "max_tokens": int(spec.max_tokens),
        "temperature": float(spec.temperature),
    }
    kwargs.update(dict(spec.sampling_params_kwargs))
    if spec.role == ROLE_IDLE:
        # IDLE pass-through: no ONB extra args at all unless the caller passed
        # explicit non-ONB custom args; keep IDLE byte-identical.
        if extra:
            kwargs.pop("extra_args", None)
    else:
        custom_extra = kwargs.pop("extra_args", None)
        if isinstance(custom_extra, Mapping):
            merged = dict(custom_extra)
            merged.update(extra)
            kwargs["extra_args"] = merged
        else:
            kwargs["extra_args"] = extra
    return factory(**kwargs)


def _resolve_lora(
    spec: RequestSpec,
    *,
    model: str,
    adapter_resolver: Any,
) -> Any:
    if spec.role != ROLE_ACTIVE or not spec.adapter:
        return None
    if spec.lora_request is not None:
        return spec.lora_request
    if adapter_resolver is None:
        # Offline/mock path: keep the adapter identifier so callers/tests can
        # assert routing.  Real vLLM paths should pass ONBLoRAResolver.
        return str(spec.adapter)
    if isinstance(adapter_resolver, Mapping):
        return adapter_resolver.get(str(spec.adapter), str(spec.adapter))
    try:
        return adapter_resolver(str(model), str(spec.adapter))
    except TypeError:
        return adapter_resolver(str(spec.adapter))


def _call_generate(
    engine: Any,
    prompts: List[str],
    sampling_params: List[Any],
    lora_requests: Optional[List[Any]],
) -> Any:
    if not prompts:
        return []
    generate = getattr(engine, "generate", None)
    if not callable(generate):
        raise LoopContractError("engine must expose a callable generate()")
    accepts_lora = True
    try:
        sig = inspect.signature(generate)
        params = sig.parameters
        accepts_lora = "lora_request" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_lora = True
    has_adapter = lora_requests is not None and any(
        item is not None for item in lora_requests
    )
    if has_adapter and lora_requests is not None and accepts_lora:
        try:
            return generate(
                prompts, sampling_params, lora_request=lora_requests
            )
        except TypeError:
            raise
    if has_adapter and not accepts_lora:
        return generate(prompts, sampling_params, lora_requests)
    return generate(prompts, sampling_params)


def _completion_parts(raw: Any) -> Tuple[List[int], str]:
    if raw is None:
        return [], ""
    if hasattr(raw, "outputs"):
        outputs = getattr(raw, "outputs")
        if isinstance(outputs, (list, tuple)) and outputs:
            raw = outputs[0]
    if isinstance(raw, Mapping):
        token_ids = raw.get("token_ids", raw.get("output_ids", []))
        text = raw.get("text", "")
    else:
        token_ids = getattr(raw, "token_ids", getattr(raw, "output_ids", []))
        text = getattr(raw, "text", "")
    if token_ids is None:
        token_ids = []
    if isinstance(token_ids, (int,)):  # pragma: no cover - defensive
        token_ids = [token_ids]
    ids = [int(t) for t in token_ids]
    return ids, "" if text is None else str(text)


def _discover_eos_ids(engine: Any, config: EngineConfig) -> Tuple[int, ...]:
    if config.eos_token_ids is not None:
        return tuple(int(v) for v in config.eos_token_ids)
    getter = getattr(engine, "get_tokenizer", None)
    tokenizer = None
    if callable(getter):
        try:
            tokenizer = getter()
        except Exception:
            tokenizer = None
    if tokenizer is None:
        tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is not None:
        raw = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw, int):
            return (int(raw),)
        if isinstance(raw, (list, tuple)):
            return tuple(int(v) for v in raw)
    return ()


def _is_eos(token_id: int, eos_ids: Sequence[int]) -> bool:
    return int(token_id) in {int(v) for v in eos_ids}


def _read_probe_metrics(probe_path: Optional[str | Path]) -> Tuple[float, int]:
    if probe_path is None:
        return 0.0, 0
    path = Path(probe_path)
    if not path.is_file():
        return 0.0, 0
    max_abs = 0.0
    rows = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        rows += 1
        value = row.get("idle_max_abs_diff", row.get("max_logits_abs_diff", 0.0))
        try:
            max_abs = max(max_abs, abs(float(value)))
        except (TypeError, ValueError):
            pass
    return max_abs, rows


def run_vllm_loop(
    engine: Any,
    plan: Sequence[Any] | Mapping[int, Sequence[RequestSpec]],
    *,
    limit: Optional[int] = None,
    config: Optional[EngineConfig] = None,
    adapter_resolver: Any = None,
    sampling_params_factory: Optional[Callable[..., Any]] = None,
    probe_path: Optional[str | Path] = None,
    max_rounds: int = MAX_ROUNDS,
) -> Dict[str, Any]:
    """Execute a mixed-role multi-round loop over one resident engine."""
    config = config or EngineConfig()
    factory = sampling_params_factory or default_sampling_params_factory

    if isinstance(plan, Mapping):
        rounds = [
            RoundPlan(
                round=int(r),
                requests=[
                    s if isinstance(s, RequestSpec) else RequestSpec.from_dict(s)
                    for s in reqs
                ],
            )
            for r, reqs in sorted(plan.items(), key=lambda kv: int(kv[0]))
        ]
        if limit is not None:
            raise LoopContractError(
                "limit slicing requires item-based plan records, not pre-grouped rounds"
            )
    else:
        plan_list = list(plan)
        if plan_list and all(isinstance(p, RoundPlan) for p in plan_list):
            rounds = plan_list  # type: ignore[assignment]
            if limit is not None:
                raise LoopContractError(
                    "limit slicing requires item-based plan records, not RoundPlan list"
                )
        else:
            rounds = compile_rounds(
                plan_list, limit=limit, max_rounds=max_rounds
            )

    for rp in rounds:
        if rp.round < 1 or rp.round > MAX_ROUNDS:
            raise LoopContractError(
                f"round {rp.round} exceeds supported R <= {MAX_ROUNDS}"
            )

    eos_ids = _discover_eos_ids(engine, config)
    requests_results: List[Dict[str, Any]] = []
    round_summaries: List[Dict[str, Any]] = []
    adapter_switch_events: List[Dict[str, Any]] = []
    last_adapter: Optional[str] = None
    t0 = time.perf_counter()
    selected_item_ids: set[str] = set()
    for rp in rounds:
        for spec in rp.requests:
            if spec.item_id:
                selected_item_ids.add(str(spec.item_id))
        prompts: List[str] = []
        params: List[Any] = []
        lora_requests: List[Any] = []
        for spec in rp.requests:
            prompts.append(spec.prompt)
            params.append(_build_sampling_params(spec, factory))
            lora_requests.append(
                _resolve_lora(
                    spec, model=config.model, adapter_resolver=adapter_resolver
                )
            )
        call_t0 = time.perf_counter()
        outputs = _call_generate(engine, prompts, params, lora_requests)
        call_wall = time.perf_counter() - call_t0
        if outputs is None:
            outputs = []
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        if len(outputs) != len(rp.requests):
            raise LoopContractError(
                f"engine returned {len(outputs)} outputs for "
                f"{len(rp.requests)} requests in round {rp.round}"
            )
        round_total = 0
        round_active = 0
        round_idle = 0
        round_override = 0
        for spec, raw_out in zip(rp.requests, outputs):
            token_ids, text = _completion_parts(raw_out)
            eos_tokens = sum(1 for t in token_ids if _is_eos(t, eos_ids))
            content_ids = [t for t in token_ids if not _is_eos(t, eos_ids)]
            content_count = len(content_ids)
            adapter = str(spec.adapter) if spec.role == ROLE_ACTIVE and spec.adapter else None
            if adapter is not None:
                if last_adapter is not None and adapter != last_adapter:
                    adapter_switch_events.append(
                        {
                            "round": int(rp.round),
                            "request_id": spec.request_id,
                            "from_adapter": last_adapter,
                            "to_adapter": adapter,
                        }
                    )
                last_adapter = adapter
            record = {
                "request_id": spec.request_id,
                "item_id": spec.item_id,
                "round": int(rp.round),
                "role": spec.role,
                "adapter": adapter,
                "content_tokens": int(content_count),
                "eos_tokens": int(eos_tokens),
                "generated_tokens_including_eos": len(token_ids),
                "token_ids": token_ids,
                "text": text,
            }
            if spec.schema_template is not None and spec.role == ROLE_ACTIVE:
                record["schema_sort_keys"] = False
                record["schema_property_orders"] = _property_order_paths(
                    spec.schema_template
                )
            requests_results.append(record)
            round_total += content_count
            if spec.role == ROLE_IDLE:
                round_idle += content_count
            elif spec.role == ROLE_ACTIVE:
                round_active += content_count
            else:
                round_override += content_count
        round_summaries.append(
            {
                "round": int(rp.round),
                "requests": len(rp.requests),
                "roles": {
                    ROLE_IDLE: sum(1 for s in rp.requests if s.role == ROLE_IDLE),
                    ROLE_ACTIVE: sum(1 for s in rp.requests if s.role == ROLE_ACTIVE),
                    ROLE_SECURITY_OVERRIDE: sum(
                        1 for s in rp.requests if s.role == ROLE_SECURITY_OVERRIDE
                    ),
                },
                "total_tokens": int(round_total),
                "idle_tokens": int(round_idle),
                "extra_tokens": int(round_active),
                "security_override_tokens": int(round_override),
                "wall_clock_s": float(call_wall),
            }
        )
    wall_clock_s = time.perf_counter() - t0

    total_content = sum(int(r["content_tokens"]) for r in requests_results)
    idle_tokens = sum(
        int(r["content_tokens"]) for r in requests_results if r["role"] == ROLE_IDLE
    )
    active_tokens = sum(
        int(r["content_tokens"]) for r in requests_results if r["role"] == ROLE_ACTIVE
    )
    override_tokens = sum(
        int(r["content_tokens"])
        for r in requests_results
        if r["role"] == ROLE_SECURITY_OVERRIDE
    )
    generated_including_eos = sum(
        int(r["generated_tokens_including_eos"]) for r in requests_results
    )
    items_total = len(selected_item_ids) if selected_item_ids else len(
        {r["item_id"] for r in requests_results}
    )
    requests_total = len(requests_results)
    active_requests_total = sum(
        1 for r in requests_results if r["role"] == ROLE_ACTIVE
    )
    idle_requests_total = sum(
        1 for r in requests_results if r["role"] == ROLE_IDLE
    )
    override_requests_total = sum(
        1 for r in requests_results if r["role"] == ROLE_SECURITY_OVERRIDE
    )
    extra_by_item: Dict[str, int] = {}
    total_by_item: Dict[str, int] = {}
    for rec in requests_results:
        item_key = str(rec["item_id"])
        total_by_item[item_key] = total_by_item.get(item_key, 0) + int(
            rec["content_tokens"]
        )
        if rec["role"] == ROLE_ACTIVE:
            extra_by_item[item_key] = extra_by_item.get(item_key, 0) + int(
                rec["content_tokens"]
            )
    spending_items = sum(1 for value in extra_by_item.values() if value > 0)
    max_logits_diff, probe_rows = _read_probe_metrics(probe_path)
    idle_drift = float(max_logits_diff)
    tok_per_s = (
        float(total_content) / wall_clock_s if wall_clock_s > 0.0 else 0.0
    )
    override_violations = sum(
        1
        for r in requests_results
        if r["role"] == ROLE_SECURITY_OVERRIDE and int(r["content_tokens"]) > 0
    )
    return {
        "schema": LOOP_SCHEMA,
        "engine_config": config.to_dict(),
        "limit": limit,
        "rounds_requested": len(rounds),
        "rounds_executed": len(rounds),
        "items_total": int(items_total),
        "requests_total": int(requests_total),
        "idle_requests_total": int(idle_requests_total),
        "active_requests_total": int(active_requests_total),
        "override_requests_total": int(override_requests_total),
        # All token metrics below use content tokens excluding EOS ids.
        "total_tokens": int(total_content),
        "full_run_tokens_total": int(total_content),
        "full_run_tokens_per_item": (
            float(total_content) / items_total if items_total else 0.0
        ),
        "full_run_denominator_n": int(items_total),
        "extra_tokens": int(active_tokens),
        "extra_tokens_total": int(active_tokens),
        "extra_tokens_per_item": (
            float(active_tokens) / items_total if items_total else 0.0
        ),
        "extra_denominator_n": int(items_total),
        "extra_spending_items_n": int(spending_items),
        "extra_tokens_per_spending_item": (
            float(active_tokens) / spending_items if spending_items else 0.0
        ),
        "extra_tokens_per_active_request": (
            float(active_tokens) / active_requests_total
            if active_requests_total
            else 0.0
        ),
        "idle_tokens": int(idle_tokens),
        "security_override_tokens": int(override_tokens),
        "security_override_violations": int(override_violations),
        "generated_tokens_including_eos": int(generated_including_eos),
        "wall_clock_s": float(wall_clock_s),
        "tok_per_s": float(tok_per_s),
        "idle_drift": float(idle_drift),
        "idle_drift_pct": float(idle_drift * 100.0),
        "idle_drift_measured": bool(probe_rows > 0),
        "idle_drift_probe_rows": int(probe_rows),
        "max_logits_abs_diff": float(max_logits_diff),
        "adapter_switch_count": int(len(adapter_switch_events)),
        "adapter_switch_events": adapter_switch_events,
        "token_scope": {
            "unit": "content_tokens_excluding_eos",
            "full_run_total_tokens": (
                "all roles (IDLE + ACTIVE + SECURITY_OVERRIDE) across all rounds; "
                "denominator = items_total in scope"
            ),
            "extra_tokens": (
                "ACTIVE-role content tokens only (incremental over IDLE base); "
                "denominator = extra_denominator_n (all items in scope, zeros "
                "included); per-spending-item denominator = extra_spending_items_n"
            ),
            "security_override_tokens": (
                "content tokens emitted by SECURITY_OVERRIDE rows (expected 0)"
            ),
        },
        "rounds": round_summaries,
        "requests": requests_results,
    }


run_multi_round_loop = run_vllm_loop


class MultiRoundLoopHarness:
    """Convenience wrapper holding one resident engine + config."""

    def __init__(
        self,
        engine: Any,
        *,
        config: Optional[EngineConfig] = None,
        adapter_resolver: Any = None,
        sampling_params_factory: Optional[Callable[..., Any]] = None,
        probe_path: Optional[str | Path] = None,
    ) -> None:
        self.engine = engine
        self.config = config or EngineConfig()
        self.adapter_resolver = adapter_resolver
        self.sampling_params_factory = sampling_params_factory
        self.probe_path = probe_path

    def run(
        self,
        plan: Sequence[Any] | Mapping[int, Sequence[RequestSpec]],
        *,
        limit: Optional[int] = None,
        max_rounds: int = MAX_ROUNDS,
    ) -> Dict[str, Any]:
        return run_vllm_loop(
            self.engine,
            plan,
            limit=limit,
            config=self.config,
            adapter_resolver=self.adapter_resolver,
            sampling_params_factory=self.sampling_params_factory,
            probe_path=self.probe_path,
            max_rounds=max_rounds,
        )


def write_json(path: str | Path, result: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return out


def write_jsonl(path: str | Path, result: Mapping[str, Any]) -> Path:
    """Write per-request rows plus a final ``run_summary`` line."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for rec in result.get("requests", []) or []:
        row = {"type": "request", **dict(rec)}
        lines.append(json.dumps(row, sort_keys=False))
    summary = {k: v for k, v in result.items() if k != "requests"}
    summary["type"] = "run_summary"
    lines.append(json.dumps(summary, sort_keys=False))
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reusable vLLM V1 mixed-role multi-round loop harness (R <= 3). "
            "Plan JSON/JSONL records are grouped by item_id and round."
        )
    )
    parser.add_argument(
        "--input",
        "--plan",
        dest="input",
        required=True,
        help="Plan JSON or JSONL file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N distinct items (e.g. 25-puzzle smoke).",
    )
    parser.add_argument(
        "--max-rounds",
        "--rounds",
        dest="max_rounds",
        type=int,
        default=MAX_ROUNDS,
        help=f"Maximum rounds to execute (hard cap {MAX_ROUNDS}).",
    )
    parser.add_argument(
        "--model", default=EngineConfig.model, help="Host model id/path."
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        help="vLLM dtype (use 'float16' for T4/sm_75 compatibility).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graphs (T4/sm_75 compatibility; default is CUDA graphs ON).",
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-loras", type=int, default=1)
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--probe-path",
        default=None,
        help="Path to ONB_VLLM_SMOKE_PROBE JSONL for idle logits diff metrics.",
    )
    parser.add_argument(
        "--output",
        "--json-out",
        dest="output",
        default=None,
        help="Write run summary JSON to this path.",
    )
    parser.add_argument(
        "--jsonl",
        "--jsonl-out",
        dest="jsonl",
        default=None,
        help="Write per-request rows + final run_summary JSONL to this path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compile/slice the plan only; do not construct a vLLM engine.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_rounds < 1 or args.max_rounds > MAX_ROUNDS:
        parser.error(f"--max-rounds must be in 1..{MAX_ROUNDS}")
    records = load_plan(args.input)
    rounds = compile_rounds(
        records, limit=args.limit, max_rounds=args.max_rounds
    )
    if args.dry_run:
        selected_items = sorted(
            {spec.item_id for rp in rounds for spec in rp.requests}
        )
        result: Dict[str, Any] = {
            "schema": LOOP_SCHEMA,
            "dry_run": True,
            "limit": args.limit,
            "rounds_requested": len(rounds),
            "rounds_executed": 0,
            "items_total": len(selected_items),
            "requests_planned": sum(len(rp.requests) for rp in rounds),
            "rounds": [
                {
                    "round": int(rp.round),
                    "requests": len(rp.requests),
                    "roles": {
                        ROLE_IDLE: sum(1 for s in rp.requests if s.role == ROLE_IDLE),
                        ROLE_ACTIVE: sum(1 for s in rp.requests if s.role == ROLE_ACTIVE),
                        ROLE_SECURITY_OVERRIDE: sum(
                            1 for s in rp.requests if s.role == ROLE_SECURITY_OVERRIDE
                        ),
                    },
                }
                for rp in rounds
            ],
            "total_tokens": 0,
            "extra_tokens": 0,
            "idle_tokens": 0,
            "security_override_tokens": 0,
            "wall_clock_s": 0.0,
            "tok_per_s": 0.0,
            "idle_drift": 0.0,
            "max_logits_abs_diff": 0.0,
            "adapter_switch_count": 0,
            "requests": [],
        }
        if args.output:
            write_json(args.output, result)
        if args.jsonl:
            write_jsonl(args.jsonl, result)
        print(json.dumps(result, indent=2, sort_keys=False))
        return 0

    config = EngineConfig(
        model=args.model,
        dtype=args.dtype,
        enforce_eager=bool(args.enforce_eager),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        max_num_seqs=int(args.max_num_seqs),
        max_loras=int(args.max_loras),
        max_lora_rank=int(args.max_lora_rank),
        trust_remote_code=bool(args.trust_remote_code),
    )
    adapters_present = any(
        spec.role == ROLE_ACTIVE and spec.adapter
        for rp in rounds
        for spec in rp.requests
    )
    if args.probe_path:
        os.environ["ONB_VLLM_SMOKE_PROBE"] = str(args.probe_path)
    engine = build_vllm_engine(
        config, adapters_present=adapters_present
    )
    resolver = make_onb_adapter_resolver(config.model) if adapters_present else None
    result = run_vllm_loop(
        engine,
        rounds,
        config=config,
        adapter_resolver=resolver,
        probe_path=args.probe_path,
    )
    result["dry_run"] = False
    if args.output:
        write_json(args.output, result)
    if args.jsonl:
        write_jsonl(args.jsonl, result)
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


__all__ = [
    "LOOP_SCHEMA",
    "MAX_ROUNDS",
    "ROLE_IDLE",
    "ROLE_ACTIVE",
    "ROLE_SECURITY_OVERRIDE",
    "ROLES",
    "LoopContractError",
    "LoopSamplingParams",
    "EngineConfig",
    "RequestSpec",
    "RoundPlan",
    "MultiRoundLoopHarness",
    "normalize_role",
    "default_sampling_params_factory",
    "build_vllm_engine",
    "make_onb_adapter_resolver",
    "load_plan",
    "apply_limit",
    "compile_rounds",
    "build_extra_args",
    "run_vllm_loop",
    "run_multi_round_loop",
    "write_json",
    "write_jsonl",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
