"""Constrained JSON decoding backend on the frozen base LLM.

Primary providers are optional ``xgrammar`` (preferred) and ``outlines``
(secondary).  Neither is imported at module import time.  When neither is
installed — the default CPU-core install — a dependency-free incremental JSON
schema prefix grammar is used so constrained decoding still produces 100%
schema-valid JSON with the full pretrained vocabulary available for string
values (e.g. unseen verbs).

Bypass invariant: while the backend is inactive (idle/passthrough, security
override without routing, symbolic DB, or LoRA turn), ``filter_logits`` returns
the exact logits object untouched.  Only an active routed turn builds a schema
and applies token masking.  The routed schema appends a routed-only
``_onb_route`` suffix; the idle base schema is never mutated.
"""

from __future__ import annotations

import copy
import hashlib
import time
import importlib
import importlib.util
import json
import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from .base import CONSTRAINED_JSON, BackendError, BackendUnavailableError, ExecutionBackend

_ROUTED_SUFFIX_KEY = "_onb_route"

SCHEMA_CONTRACT = "onb.schema.v2"
SCHEMA_SLOT_MARKER = "$onb_slot"
PROPERTY_ORDER_INVARIANT = True

_NUMBER_RE = re.compile(
    r"^-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)?$"
)
_NUMBER_PARTIAL_RE = re.compile(
    r"^-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?)?$"
)
_NUMBER_COMPLETE_RE = re.compile(
    r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$"
)


def provider_available(provider: str) -> bool:
    """Return True when an optional provider is importable (no import side effects)."""
    try:
        return importlib.util.find_spec(provider) is not None
    except (ImportError, ValueError):
        return False


def detect_provider(prefer: str = "xgrammar") -> str:
    """Choose the active constrained-decoding provider without importing it."""
    if str(prefer).strip().lower() in ("builtin", "none", "off"):
        return "builtin"
    prefer = str(prefer).strip().lower()
    order = [prefer, "xgrammar", "outlines"] if prefer == "xgrammar" else [
        prefer, "outlines", "xgrammar"
    ]
    seen: set[str] = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        if name in ("xgrammar", "outlines") and provider_available(name):
            return name
    return "builtin"


def with_routed_suffix(
    base_schema: Mapping[str, Any],
    *,
    route_tag: Optional[str],
    suffix_key: str = _ROUTED_SUFFIX_KEY,
) -> Dict[str, Any]:
    """Return a copy of ``base_schema`` with a routed-only suffix property.

    ``base_schema`` is never mutated.  The suffix marks outputs produced by a
    routed ONB turn and is required only when a route tag is supplied.
    """
    schema = copy.deepcopy(dict(base_schema))
    if schema.get("type") != "object" and "properties" not in schema:
        raise BackendError("constrained JSON base schema must describe an object")
    schema.setdefault("type", "object")
    if route_tag is None:
        return schema
    props = schema.setdefault("properties", {})
    if not isinstance(props, dict):
        raise BackendError("schema 'properties' must be a mapping")
    props[suffix_key] = {"type": "string", "const": str(route_tag)}
    required = list(schema.get("required", []))
    if suffix_key not in required:
        required.append(suffix_key)
    schema["required"] = required
    return schema


def order_preserving_schema_text(schema: Mapping[str, Any]) -> str:
    """Canonical order-preserving JSON text used for schema cache keys.

    Property insertion order is semantically meaningful for XGrammar
    (``op,a,b,k`` vs alphabetically sorted ``a,b,k,op``), so this text must
    never use ``sort_keys=True``.
    """
    return json.dumps(dict(schema), sort_keys=False, separators=(",", ":"))


def order_preserving_schema_hash(schema: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        order_preserving_schema_text(schema).encode("utf-8")
    ).hexdigest()


def property_order_paths(schema: Any, *, path: str = "$") -> Dict[str, List[str]]:
    """Return ordered property key lists for every object ``properties`` node."""
    out: Dict[str, List[str]] = {}
    if isinstance(schema, Mapping):
        props = schema.get("properties")
        if isinstance(props, Mapping):
            out[path] = [str(k) for k in props.keys()]
        for key, value in schema.items():
            out.update(property_order_paths(value, path=f"{path}.{key}"))
    elif isinstance(schema, (list, tuple)):
        for idx, value in enumerate(schema):
            out.update(property_order_paths(value, path=f"{path}[{idx}]"))
    return out


def assert_property_order_preserved(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> None:
    """Raise :class:`BackendError` if any property order was changed."""
    before_paths = property_order_paths(before)
    after_paths = property_order_paths(after)
    for path, keys in before_paths.items():
        if path not in after_paths:
            raise BackendError(
                f"schema property-order invariant violated: {path} missing after bind"
            )
        if after_paths[path] != keys:
            raise BackendError(
                "schema property-order invariant violated at "
                f"{path}: expected {keys}, got {after_paths[path]}"
            )


def _find_schema_slots(node: Any, path: str = "$") -> List[str]:
    found: List[str] = []
    if isinstance(node, Mapping):
        if set(node.keys()) == {SCHEMA_SLOT_MARKER} and isinstance(
            node.get(SCHEMA_SLOT_MARKER), str
        ):
            found.append(str(node[SCHEMA_SLOT_MARKER]))
        else:
            for value in node.values():
                found.extend(_find_schema_slots(value, path))
    elif isinstance(node, (list, tuple)):
        for idx, value in enumerate(node):
            found.extend(_find_schema_slots(value, f"{path}[{idx}]"))
    return found


def _bind_schema_slots(node: Any, bindings: Mapping[str, Any]) -> Any:
    if isinstance(node, Mapping):
        if set(node.keys()) == {SCHEMA_SLOT_MARKER} and isinstance(
            node.get(SCHEMA_SLOT_MARKER), str
        ):
            name = str(node[SCHEMA_SLOT_MARKER])
            if name not in bindings:
                raise BackendError(f"schema slot {name!r} has no binding")
            return copy.deepcopy(bindings[name])
        return {
            key: _bind_schema_slots(value, bindings)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_bind_schema_slots(value, bindings) for value in node]
    if isinstance(node, tuple):
        return [_bind_schema_slots(value, bindings) for value in node]
    return copy.deepcopy(node)


class SchemaTemplate:
    """Static JSON-schema AST skeleton with dynamic per-request slot binding.

    Slots are represented by the canonical marker mapping
    ``{"$onb_slot": "slot_name"}`` anywhere inside the static skeleton.
    :meth:`bind` substitutes each slot without sorting object keys, validates
    the property-order invariant, and returns the bound schema.  The cache key
    is the SHA-256 of order-preserving canonical JSON.
    """

    schema_contract = SCHEMA_CONTRACT
    property_order_invariant = PROPERTY_ORDER_INVARIANT

    def __init__(
        self,
        skeleton: Mapping[str, Any],
        *,
        slots: Optional[Sequence[str]] = None,
        name: str = "schema_template",
    ) -> None:
        if not isinstance(skeleton, Mapping):
            raise BackendError("SchemaTemplate skeleton must be a mapping")
        self._skeleton: Dict[str, Any] = copy.deepcopy(dict(skeleton))
        discovered = sorted(set(_find_schema_slots(self._skeleton)))
        declared = sorted({str(s) for s in (slots or ())})
        unknown = sorted(set(declared) - set(discovered))
        if unknown:
            raise BackendError(
                f"SchemaTemplate declares unused slot(s): {unknown}"
            )
        self.slots: Tuple[str, ...] = tuple(declared or discovered)
        self.name = str(name)

    @property
    def skeleton(self) -> Dict[str, Any]:
        return copy.deepcopy(self._skeleton)

    def bind(
        self,
        bindings: Optional[Mapping[str, Any]] = None,
        *,
        route_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        mapping = dict(bindings or {})
        missing = sorted(set(self.slots) - set(mapping))
        if missing:
            raise BackendError(f"SchemaTemplate missing slot binding(s): {missing}")
        bound = _bind_schema_slots(self._skeleton, mapping)
        if not isinstance(bound, dict):
            raise BackendError("bound schema template must produce an object schema")
        # Replace the marker structure's property order check with a check on
        # the static skeleton object/property layout that survived binding.
        for path, keys in property_order_paths(self._skeleton).items():
            target = _lookup_path(bound, path)
            if isinstance(target, Mapping) and isinstance(target.get("properties"), Mapping):
                got = [str(k) for k in target["properties"].keys()]
                if got != keys:
                    raise BackendError(
                        "schema property-order invariant violated at "
                        f"{path}: expected {keys}, got {got}"
                    )
        if route_tag is not None:
            bound = with_routed_suffix(bound, route_tag=route_tag)
        return bound

    def cache_key(
        self,
        bindings: Optional[Mapping[str, Any]] = None,
        *,
        route_tag: Optional[str] = None,
    ) -> str:
        return order_preserving_schema_hash(
            self.bind(bindings, route_tag=route_tag)
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "schema_contract": self.schema_contract,
            "name": self.name,
            "slots": list(self.slots),
            "property_order_invariant": self.property_order_invariant,
        }


def _lookup_path(root: Any, path: str) -> Any:
    if not path.startswith("$"):
        return None
    cur = root
    idx = 1
    while idx < len(path):
        if path[idx] == ".":
            end = idx + 1
            while end < len(path) and path[end] not in ".[":
                end += 1
            key = path[idx + 1 : end]
            if not isinstance(cur, Mapping) or key not in cur:
                return None
            cur = cur[key]
            idx = end
        elif path[idx] == "[":
            end = path.find("]", idx)
            if end < 0:
                return None
            try:
                pos = int(path[idx + 1 : end])
            except ValueError:
                return None
            if not isinstance(cur, list) or pos < 0 or pos >= len(cur):
                return None
            cur = cur[pos]
            idx = end + 1
        else:
            return None
    return cur


# ---------------------------------------------------------------------------
# Lightweight schema validation + incremental prefix grammar (builtin fallback)
# ---------------------------------------------------------------------------


def _schema_types(schema: Mapping[str, Any]) -> List[str]:
    value = schema.get("type")
    if value is None:
        if "properties" in schema:
            return ["object"]
        if "items" in schema:
            return ["array"]
        if "enum" in schema or "const" in schema:
            vals = schema.get("enum", [schema.get("const")])
            out: List[str] = []
            for v in vals:
                if v is None:
                    t = "null"
                elif isinstance(v, bool):
                    t = "boolean"
                elif isinstance(v, int):
                    t = "integer"
                elif isinstance(v, float):
                    t = "number"
                elif isinstance(v, str):
                    t = "string"
                elif isinstance(v, list):
                    t = "array"
                else:
                    t = "object"
                if t not in out:
                    out.append(t)
            return out or ["any"]
        return ["any"]
    if isinstance(value, list):
        return [str(v) for v in value] or ["any"]
    return [str(value)]


def _lookup_local_ref(ref: Any, root: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(part)
    return cur if isinstance(cur, Mapping) else None


def validate_instance(
    value: Any,
    schema: Mapping[str, Any],
    *,
    _root: Optional[Mapping[str, Any]] = None,
    _depth: int = 0,
) -> bool:
    """Validate a decoded JSON value against the supported schema subset."""
    if _depth > 64 or not isinstance(schema, Mapping):
        return False
    root = schema if _root is None else _root
    if "$ref" in schema:
        target = _lookup_local_ref(schema["$ref"], root)
        if target is None or not validate_instance(
            value, target, _root=root, _depth=_depth + 1
        ):
            return False
    for combinator in ("anyOf", "oneOf"):
        variants = schema.get(combinator)
        if isinstance(variants, list):
            matches = 0
            for variant in variants:
                if isinstance(variant, Mapping) and validate_instance(
                    value, variant, _root=root, _depth=_depth + 1
                ):
                    matches += 1
            if combinator == "anyOf" and matches < 1:
                return False
            if combinator == "oneOf" and matches != 1:
                return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    types = _schema_types(schema)
    if "any" not in types:
        ok = False
        for t in types:
            if t == "object" and isinstance(value, dict):
                ok = True
            elif t == "array" and isinstance(value, list):
                ok = True
            elif t == "string" and isinstance(value, str):
                ok = True
            elif t == "boolean" and isinstance(value, bool):
                ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                ok = True
            elif t == "null" and value is None:
                ok = True
        if not ok:
            return False
    if isinstance(value, dict):
        props = schema.get("properties", {}) or {}
        for key in schema.get("required", []) or []:
            if key not in value:
                return False
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                if not validate_instance(
                    item, props[key], _root=root, _depth=_depth + 1
                ):
                    return False
            elif additional is False:
                return False
            elif isinstance(additional, dict):
                if not validate_instance(
                    item, additional, _root=root, _depth=_depth + 1
                ):
                    return False
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            if not all(
                validate_instance(v, items, _root=root, _depth=_depth + 1)
                for v in value
            ):
                return False
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            return False
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return False
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            return False
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            return False
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
    return True


def validate_json_text(text: str, schema: Mapping[str, Any]) -> bool:
    try:
        value = json.loads(text)
    except Exception:
        return False
    return validate_instance(value, schema)


def _ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _parse_string(text: str, i: int) -> Tuple[str, Optional[str], int]:
    """Parse a JSON string starting at quote ``i``.

    Returns ``(status, decoded_or_None, next_pos)`` where status is one of
    ``ok``, ``need_more``, ``invalid``.
    """
    if i >= len(text):
        return "need_more", None, i
    if text[i] != '"':
        return "invalid", None, i
    j = i + 1
    out: List[str] = []
    while j < len(text):
        ch = text[j]
        if ch == '"':
            return "ok", "".join(out), j + 1
        if ch == "\\":
            if j + 1 >= len(text):
                return "need_more", None, j
            esc = text[j + 1]
            if esc in '"\\/':
                out.append(esc)
                j += 2
                continue
            mapping = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
            if esc in mapping:
                out.append(mapping[esc])
                j += 2
                continue
            if esc == "u":
                if j + 6 > len(text):
                    return "need_more", None, j
                hexpart = text[j + 2:j + 6]
                if not re.fullmatch(r"[0-9a-fA-F]{4}", hexpart):
                    return "invalid", None, j
                out.append(chr(int(hexpart, 16)))
                j += 6
                continue
            return "invalid", None, j
        if ord(ch) < 0x20:
            return "invalid", None, j
        out.append(ch)
        j += 1
    return "need_more", None, j


def _string_prefix_matches_enum(raw: str, allowed: Sequence[Any]) -> bool:
    """Check whether an unterminated string literal prefix can reach an enum value."""
    # Compare the raw characters seen so far against the canonical JSON encoding
    # of each allowed string value.
    for value in allowed:
        if not isinstance(value, str):
            continue
        encoded = json.dumps(value)[1:-1]
        if encoded.startswith(raw):
            return True
        # Raw may include escapes producing characters not matched canonically;
        # attempt a tolerant comparison when no backslash is present.
        if "\\" not in raw and value.startswith(raw):
            return True
    return False


class _PrefixParser:
    def __init__(self, schema: Mapping[str, Any]) -> None:
        self.schema = schema
        self.root = schema

    def check(self, text: str) -> str:
        status, pos = self._parse_value(text, 0, self.schema)
        if status == "invalid":
            return "invalid"
        if status == "need_more":
            return "incomplete"
        pos = _ws(text, pos)
        if pos != len(text):
            return "invalid"
        # Confirm the completed text passes strict schema validation.
        if status == "ok" and validate_json_text(text, self.schema):
            return "complete"
        return "invalid"

    def _variants(self, schema: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        if "$ref" in schema:
            target = _lookup_local_ref(schema["$ref"], self.root)
            if target is None:
                return [{"type": "never"}]
            return self._variants(target)
        variants: List[Mapping[str, Any]] = []
        if "anyOf" in schema and isinstance(schema["anyOf"], list):
            variants.extend(schema["anyOf"])
        if "oneOf" in schema and isinstance(schema["oneOf"], list):
            variants.extend(schema["oneOf"])
        types = _schema_types(schema)
        if len(types) > 1 or "any" in types:
            for t in types:
                if t == "any":
                    variants.extend([{"type": "object"}, {"type": "array"},
                                     {"type": "string"}, {"type": "number"},
                                     {"type": "boolean"}, {"type": "null"}])
                else:
                    base = {k: v for k, v in schema.items() if k != "type"}
                    base["type"] = t
                    variants.append(base)
        if not variants:
            variants = [schema]
        return variants

    def _parse_value(self, text: str, i: int, schema: Mapping[str, Any]) -> Tuple[str, int]:
        i = _ws(text, i)
        if i >= len(text):
            return "need_more", i
        variants = self._variants(schema)
        if len(variants) > 1:
            saw_incomplete = False
            for variant in variants:
                status, pos = self._parse_value(text, i, variant)
                if status == "ok":
                    return "ok", pos
                if status == "need_more":
                    saw_incomplete = True
            return ("need_more" if saw_incomplete else "invalid"), i
        node = variants[0]
        types = _schema_types(node)
        t = types[0]
        if t == "object":
            return self._parse_object(text, i, node)
        if t == "array":
            return self._parse_array(text, i, node)
        if t == "string":
            return self._parse_string_value(text, i, node)
        if t == "boolean":
            return self._parse_literal(text, i, "true", "false")
        if t == "null":
            return self._parse_literal(text, i, "null")
        if t in ("number", "integer"):
            return self._parse_number(text, i, node, integer=(t == "integer"))
        return "invalid", i

    def _parse_literal(self, text: str, i: int, *literals: str) -> Tuple[str, int]:
        for lit in literals:
            if attr := text[i:].startswith(lit):
                # require word-ish boundary when the full literal is present
                end = i + len(lit)
                if end < len(text) and (text[end].isalnum() or text[end] == "_"):
                    continue
                return "ok", end
            remaining = len(text) - i
            if remaining < len(lit) and lit.startswith(text[i:]):
                return "need_more", len(text)
        return "invalid", i

    def _parse_number(
        self, text: str, i: int, schema: Mapping[str, Any], *, integer: bool
    ) -> Tuple[str, int]:
        j = i
        while j < len(text) and text[j] in "0123456789+-.eE":
            j += 1
        token = text[i:j]
        if token == "":
            # "e" etc. at start is invalid; a leading sign is a valid prefix.
            if i < len(text) and text[i] == "-":
                return "need_more", len(text)
            return "invalid", i
        # Validate complete syntax and prefix syntax.
        complete = bool(_NUMBER_COMPLETE_RE.fullmatch(token))
        if integer and ("." in token or "e" in token.lower()):
            complete = False
            # An integer can never contain a decimal/exponent.
            return "invalid", i
        if not complete and not _NUMBER_PARTIAL_RE.fullmatch(token):
            return "invalid", i
        at_end = j >= len(text)
        if not complete:
            if not at_end:
                return "invalid", i
            # Partial numeric prefix (e.g. "-", "1.", "1e") can still complete.
            return "need_more", j
        value = float(token) if ("." in token or "e" in token.lower()) else int(token)
        if not validate_instance(value, schema):
            # Numeric bounds may make this token invalid; adding more characters
            # could still produce a valid number only if bounds are open-ended.
            return "invalid", i
        # Complete number followed by delimiter or end is okay.  Even at end of
        # text it remains extendable ("1" -> "12") but "ok" is treated as a
        # valid prefix by the caller.
        return "ok", j

    def _parse_string_value(
        self, text: str, i: int, schema: Mapping[str, Any]
    ) -> Tuple[str, int]:
        if i >= len(text):
            return "need_more", i
        if text[i] != '"':
            return "invalid", i
        status, decoded, pos = _parse_string(text, i)
        if status == "invalid":
            return "invalid", i
        allowed = schema.get("enum")
        if schema.get("const") is not None:
            allowed = [schema["const"]]
        if status == "need_more":
            if allowed is not None and not _string_prefix_matches_enum(text[i + 1:], allowed):
                return "invalid", i
            return "need_more", pos
        assert decoded is not None
        if allowed is not None and decoded not in allowed:
            return "invalid", i
        if not validate_instance(decoded, {k: v for k, v in schema.items()
                                          if k in ("minLength", "maxLength", "pattern")}):
            return "invalid", i
        return "ok", pos

    def _parse_object(
        self, text: str, i: int, schema: Mapping[str, Any]
    ) -> Tuple[str, int]:
        if text[i] != "{":
            return "invalid", i
        props: Mapping[str, Any] = schema.get("properties", {}) or {}
        required = set(schema.get("required", []) or [])
        additional = schema.get("additionalProperties", True)
        seen: set[str] = set()
        required_seen: set[str] = set()
        j = i + 1
        while True:
            j = _ws(text, j)
            if j >= len(text):
                return "need_more", j
            if text[j] == "}":
                if not required.issubset(required_seen):
                    return "invalid", j
                end = j + 1
                # Validate required/known-keys structure via lightweight check.
                if props:
                    for k in seen:
                        if k not in props and additional is False:
                            return "invalid", j
                return "ok", end
            if text[j] != '"':
                return "invalid", j
            status, key, kpos = _parse_string(text, j)
            if status == "invalid":
                return "invalid", j
            if status == "need_more":
                if props or additional is False:
                    raw_key = text[j + 1:]
                    if additional is False and not any(p.startswith(raw_key) for p in props):
                        return "invalid", j
                return "need_more", kpos
            assert key is not None
            if key in seen:
                return "invalid", j
            if key in props:
                child_schema = props[key]
            elif additional is False:
                return "invalid", j
            elif isinstance(additional, dict):
                child_schema = additional
            else:
                child_schema = {"type": "any"}
            j = _ws(text, kpos)
            if j >= len(text):
                return "need_more", j
            if text[j] != ":":
                return "invalid", j
            status, vpos = self._parse_value(text, j + 1, child_schema)
            if status == "invalid":
                return "invalid", j
            if status == "need_more":
                return "need_more", vpos
            seen.add(key)
            if key in required:
                required_seen.add(key)
            j = _ws(text, vpos)
            if j >= len(text):
                return "need_more", j
            if text[j] == ",":
                j += 1
                continue
            if text[j] == "}":
                if not required.issubset(required_seen):
                    return "invalid", j
                return "ok", j + 1
            return "invalid", j

    def _parse_array(
        self, text: str, i: int, schema: Mapping[str, Any]
    ) -> Tuple[str, int]:
        if text[i] != "[":
            return "invalid", i
        items = schema.get("items")
        item_schema = items if isinstance(items, dict) else {"type": "any"}
        min_items = int(schema.get("minItems", 0))
        max_items = schema.get("maxItems")
        count = 0
        j = i + 1
        if max_items is not None and int(max_items) == 0:
            j = _ws(text, j)
            if j >= len(text):
                return "need_more", j
            if text[j] == "]":
                return "ok", j + 1
            return "invalid", j
        while True:
            j = _ws(text, j)
            if j >= len(text):
                return "need_more", j
            if text[j] == "]":
                if count < min_items:
                    return "invalid", j
                return "ok", j + 1
            if max_items is not None and count >= int(max_items):
                return "invalid", j
            status, vpos = self._parse_value(text, j, item_schema)
            if status == "invalid":
                return "invalid", j
            if status == "need_more":
                return "need_more", vpos
            count += 1
            j = _ws(text, vpos)
            if j >= len(text):
                return "need_more", j
            if text[j] == ",":
                j += 1
                continue
            if text[j] == "]":
                if count < min_items:
                    return "invalid", j
                return "ok", j + 1
            return "invalid", j


class JSONSchemaPrefixGrammar:
    """Dependency-free incremental JSON schema prefix matcher."""

    def __init__(self, schema: Mapping[str, Any]) -> None:
        self.schema = copy.deepcopy(dict(schema))
        self._parser = _PrefixParser(self.schema)

    def check(self, text: str) -> str:
        return self._parser.check(text)

    def allows_prefix(self, text: str) -> bool:
        return self.check(text) != "invalid"

    def is_complete(self, text: str) -> bool:
        return self.check(text) == "complete"


# ---------------------------------------------------------------------------
# Optional provider adapters (lazy imports; fall back to builtin)
# ---------------------------------------------------------------------------


_XGRAMMAR_TOKINFO_CACHE: Dict[int, Any] = {}
_XGRAMMAR_COMPILED_CACHE: Dict[str, Any] = {}
_XGRAMMAR_CACHE_STATS: Dict[str, int] = {
    "tokenizer_info_builds": 0,
    "compile_calls": 0,
    "compile_cache_hits": 0,
    "matcher_builds": 0,
}


def xgrammar_cache_stats() -> Dict[str, int]:
    return dict(_XGRAMMAR_CACHE_STATS)


def clear_xgrammar_cache() -> None:
    _XGRAMMAR_TOKINFO_CACHE.clear()
    _XGRAMMAR_COMPILED_CACHE.clear()
    for key in list(_XGRAMMAR_CACHE_STATS):
        _XGRAMMAR_CACHE_STATS[key] = 0


class _XGrammarMask:
    """Thin lazy wrapper around xgrammar's GrammarMatcher bitmask API.

    Compiled grammars and ``TokenizerInfo`` objects are cached per process
    (keyed by tokenizer identity + canonical schema) so ``onb serve`` can
    pre-compile grammars at cartridge load time and every later turn only
    instantiates a fresh matcher instead of paying the multi-second cold
    xgrammar compile.
    """

    def __init__(self, schema: Mapping[str, Any], tokenizer: Any) -> None:
        self.schema = schema
        self.tokenizer = tokenizer
        self._matcher = None
        self._xgr = None
        self._bitmask: Optional[torch.Tensor] = None
        self._compiled = False
        self._grammar_vocab_size: Optional[int] = None
        self._cache_hit = False
        self._compile_ms = 0.0

    def _ensure(self) -> bool:
        if self._compiled:
            return self._matcher is not None
        self._compiled = True
        try:
            import time as _time
            import xgrammar as xgr  # lazy optional dependency

            self._xgr = xgr
            tok_key = id(self.tokenizer)
            tok_info = _XGRAMMAR_TOKINFO_CACHE.get(tok_key)
            if tok_info is None:
                tok_info = xgr.TokenizerInfo.from_huggingface(self.tokenizer)
                _XGRAMMAR_TOKINFO_CACHE[tok_key] = tok_info
                _XGRAMMAR_CACHE_STATS["tokenizer_info_builds"] += 1
            self._grammar_vocab_size = int(
                getattr(tok_info, "vocab_size", 0)
                or len(self.tokenizer)
            )
            # Preserve schema property insertion order: XGrammar enforces
            # object property order from the compiled schema, so sorting keys
            # would force e.g. ``a,b,k,op`` instead of the prompt/trained
            # ``op,a,b,k`` order.  Keep property order in both compile input
            # and cache key.
            schema_text = json.dumps(
                self.schema, sort_keys=False, separators=(",", ":")
            )
            cache_key = f"{tok_key}:{schema_text}"
            compiled = _XGRAMMAR_COMPILED_CACHE.get(cache_key)
            if compiled is not None:
                self._cache_hit = True
                _XGRAMMAR_CACHE_STATS["compile_cache_hits"] += 1
            else:
                t0 = _time.perf_counter()
                compiler = xgr.GrammarCompiler(tok_info)
                try:
                    compiled = compiler.compile_json_schema(
                        schema_text,
                        any_whitespace=False,
                        separators=(",", ":"),
                    )
                except TypeError:  # pragma: no cover - older xgrammar fallback
                    try:
                        compiled = compiler.compile_json_schema(
                            schema_text, any_whitespace=False
                        )
                    except TypeError:
                        compiled = compiler.compile_json_schema(schema_text)
                self._compile_ms = (_time.perf_counter() - t0) * 1000.0
                _XGRAMMAR_COMPILED_CACHE[cache_key] = compiled
                _XGRAMMAR_CACHE_STATS["compile_calls"] += 1
            self._matcher = xgr.GrammarMatcher(compiled)
            _XGRAMMAR_CACHE_STATS["matcher_builds"] += 1
            return True
        except Exception:  # pragma: no cover - depends on optional package
            self._matcher = None
            return False

    def precompile(self) -> Dict[str, Any]:
        import time as _time
        t0 = _time.perf_counter()
        ok = self._ensure()
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0
        return {
            "ok": bool(ok),
            "cached": bool(self._cache_hit),
            "compile_ms": float(self._compile_ms),
            "precompile_ms": float(elapsed_ms),
            "vocab_size": self._grammar_vocab_size,
        }

    def apply(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        if not self._ensure():
            return None
        try:
            vocab = int(logits.shape[-1])
            orig_shape = tuple(int(v) for v in logits.shape)
            flat = logits.reshape(-1, vocab)
            batch = int(flat.shape[0])
            xgr = self._xgr
            # xgrammar's bitmask width is the tokenizer/grammar vocab size
            # (e.g. 151665), which can be narrower than a padded model logits
            # head (e.g. 151936).  Allocate for the grammar width and mask the
            # extra model-only ids closed rather than falling back to the slow
            # Python builtin path.
            grammar_vocab = int(self._grammar_vocab_size or vocab)
            grammar_vocab = max(1, min(grammar_vocab, vocab))
            alloc = getattr(xgr, "allocate_token_bitmask", None)
            if callable(alloc):
                self._bitmask = alloc(batch, grammar_vocab)
            else:  # pragma: no cover - older xgrammar fallback
                self._bitmask = torch.full(
                    (batch, max(1, (grammar_vocab + 31) // 32)),
                    -1,
                    dtype=torch.int32,
                    device=logits.device,
                )
            for row in range(batch):
                self._matcher.fill_next_token_bitmask(self._bitmask, row)
            bitmask = self._bitmask.to(logits.device)
            out = flat.clone()
            apply_inplace = getattr(xgr, "apply_token_bitmask_inplace", None)
            if callable(apply_inplace):
                if grammar_vocab < vocab:
                    sub = out[:, :grammar_vocab].clone()
                    apply_inplace(sub, bitmask, vocab_size=grammar_vocab)
                    out[:, :grammar_vocab] = sub
                    out[:, grammar_vocab:] = float("-inf")
                else:
                    apply_inplace(out, bitmask, vocab_size=vocab)
                return out.view(orig_shape)
            # Manual LSB-first bit unpack fallback (torch 2.5 has no unpackbits).
            words = bitmask.to(torch.int64)
            shifts = torch.arange(32, device=words.device, dtype=torch.int64).view(1, 1, 32)
            bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(batch, -1)
            allowed = torch.zeros((batch, vocab), dtype=torch.bool, device=out.device)
            allowed[:, :grammar_vocab] = bits[:, :grammar_vocab].bool().to(out.device)
            return out.masked_fill(~allowed, float("-inf")).view(orig_shape)
        except Exception:  # pragma: no cover - depends on optional package
            return None

    def accept(self, token_id: int) -> bool:
        if self._matcher is None:
            return True
        try:
            return bool(self._matcher.accept_token(int(token_id)))
        except Exception:
            return True

    def reset(self) -> None:
        self._ensure()
        if self._matcher is not None and self._xgr is not None:
            try:
                self._matcher.reset()
            except Exception:
                pass


class _OutlinesMask:
    """Best-effort lazy wrapper around outlines JSON logits processors."""

    def __init__(self, schema: Mapping[str, Any], tokenizer: Any) -> None:
        self.schema = schema
        self.tokenizer = tokenizer
        self._processor: Optional[Callable[[Any, torch.Tensor], torch.Tensor]] = None
        self._tried = False

    def _ensure(self) -> bool:
        if self._tried:
            return self._processor is not None
        self._tried = True
        try:
            outlines = importlib.import_module("outlines")
            # Outlines v0.x exposes `outlines.processors`; newer versions moved
            # constrained decoding into `outlines_core`.  Support both shapes.
            try:
                import outlines_core  # type: ignore

                proc_cls = getattr(outlines_core, "JSONLogitsProcessor", None)
                if proc_cls is not None:
                    self._processor = proc_cls(json.dumps(self.schema), self.tokenizer)
                    return True
            except Exception:
                pass
            processors = getattr(outlines, "processors", None)
            proc_cls = getattr(processors, "JSONLogitsProcessor", None) if processors else None
            if proc_cls is not None:
                self._processor = proc_cls(json.dumps(self.schema), self.tokenizer)
                return True
            return False
        except Exception:  # pragma: no cover - depends on optional package
            self._processor = None
            return False

    def apply(
        self, logits: torch.Tensor, *, prompt_ids: Optional[Sequence[int]] = None
    ) -> Optional[torch.Tensor]:
        if not self._ensure() or self._processor is None:
            return None
        try:
            out = self._processor(list(prompt_ids or []), logits)
            return out if out is not None else logits
        except Exception:  # pragma: no cover - depends on optional package
            return None

    def accept(self, token_id: int) -> bool:
        return True

    def reset(self) -> None:
        pass


@dataclass
class _VocabCatalog:
    id_to_text: Dict[int, str]
    eos_ids: Tuple[int, ...]


def _build_builtin_vocab(
    tokenizer: Any = None,
    vocab: Optional[Mapping[Any, str]] = None,
) -> _VocabCatalog:
    id_to_text: Dict[int, str] = {}
    eos_ids: List[int] = []
    if vocab is not None:
        for key, text in vocab.items():
            if isinstance(key, int):
                id_to_text[int(key)] = str(text)
    elif tokenizer is not None:
        if hasattr(tokenizer, "get_vocab"):
            try:
                raw = tokenizer.get_vocab()
            except Exception:
                raw = {}
            for tok, idx in raw.items():
                id_to_text[int(idx)] = str(tok)
        if not id_to_text and hasattr(tokenizer, "__len__"):
            n = len(tokenizer)
            for idx in range(int(n)):
                try:
                    id_to_text[idx] = tokenizer.decode([idx], skip_special_tokens=False)
                except Exception:
                    continue
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        eos_ids.append(eos)
    elif isinstance(eos, (list, tuple)):
        eos_ids.extend(int(v) for v in eos)
    if not id_to_text:
        raise BackendUnavailableError(
            "builtin constrained JSON decoding needs a tokenizer or vocab mapping"
        )
    return _VocabCatalog(id_to_text=id_to_text, eos_ids=tuple(eos_ids))


class ConstrainedJSONBackend(ExecutionBackend):
    """Constrained JSON decoding backend with strict idle bypass invariants."""

    kind = CONSTRAINED_JSON

    def __init__(
        self,
        *,
        provider: Optional[str] = None,
        tokenizer: Any = None,
        vocab: Optional[Mapping[Any, str]] = None,
        base_schema: Optional[Mapping[str, Any]] = None,
        eos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.requested_provider = provider
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.base_schema: Dict[str, Any] = copy.deepcopy(dict(base_schema)) if base_schema else {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["action", "args"],
            "additionalProperties": True,
        }
        self.provider = detect_provider(provider or "xgrammar")
        self.eos_token_id = eos_token_id
        self.schema: Optional[Dict[str, Any]] = None
        self.route_tag: Optional[str] = None
        self.grammar: Optional[JSONSchemaPrefixGrammar] = None
        self._native_mask: Any = None
        self._catalog: Optional[_VocabCatalog] = None
        self._prefix_text: str = ""
        self._last_accept_id: Optional[int] = None
        self._row_masks: Dict[int, Any] = {}

    # -- schema / activation -------------------------------------------------
    def build_turn_schema(
        self, *, route_tag: Optional[str], base_schema: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        base = base_schema if base_schema is not None else self.base_schema
        return with_routed_suffix(base, route_tag=route_tag)

    def activate(
        self,
        *,
        route_tag: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
        base_schema: Optional[Mapping[str, Any]] = None,
        turn_tag: Optional[str] = None,
    ) -> None:
        if self.active:
            self.deactivate()
        self.route_tag = route_tag
        built = (
            copy.deepcopy(dict(schema))
            if schema is not None
            else self.build_turn_schema(route_tag=route_tag, base_schema=base_schema)
        )
        self.schema = built
        self.grammar = JSONSchemaPrefixGrammar(built)
        self._prefix_text = ""
        self._row_masks = {}
        self.active = True
        self._active_turn_tag = turn_tag if turn_tag is not None else route_tag
        if self.provider == "xgrammar" and self.tokenizer is not None:
            self._native_mask = _XGrammarMask(built, self.tokenizer)
        elif self.provider == "outlines" and self.tokenizer is not None:
            self._native_mask = _OutlinesMask(built, self.tokenizer)
        else:
            self._native_mask = None

    def deactivate(self) -> None:
        self.schema = None
        self.route_tag = None
        self.grammar = None
        self._native_mask = None
        self._prefix_text = ""
        self._last_accept_id = None
        self._row_masks = {}
        super().deactivate()

    # -- token masking -------------------------------------------------------
    def _get_catalog(self) -> _VocabCatalog:
        if self._catalog is None:
            self._catalog = _build_builtin_vocab(self.tokenizer, self.vocab)
            if self.eos_token_id is not None:
                eos = list(self._catalog.eos_ids)
                if int(self.eos_token_id) not in eos:
                    eos.append(int(self.eos_token_id))
                self._catalog = _VocabCatalog(self._catalog.id_to_text, tuple(eos))
        return self._catalog

    def _token_text(self, token_id: int, prefix_text: str) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
            try:
                return self.tokenizer.decode(
                    [int(token_id)], skip_special_tokens=False
                )
            except TypeError:
                return self.tokenizer.decode([int(token_id)])
        return self._get_catalog().id_to_text.get(int(token_id), "")

    def _prefix_check(self, text: str) -> str:
        assert self.grammar is not None
        return self.grammar.check(text)

    def allowed_token_ids(self, prefix_text: str, vocab_size: int) -> List[int]:
        """Return token ids whose continuation keeps a valid schema prefix."""
        if not self.active or self.grammar is None:
            return list(range(vocab_size))
        catalog = self._get_catalog()
        allowed: List[int] = []
        for tid in range(vocab_size):
            if tid in catalog.eos_ids:
                if self._prefix_check(prefix_text) == "complete":
                    allowed.append(tid)
                continue
            text = self._token_text(tid, prefix_text)
            if self._prefix_check(prefix_text + text) != "invalid":
                allowed.append(tid)
        return allowed

    def token_mask(self, prefix_text: str, vocab_size: int, device: Any = "cpu") -> torch.Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        for tid in self.allowed_token_ids(prefix_text, vocab_size):
            if 0 <= tid < vocab_size:
                mask[tid] = True
        return mask

    def set_prefix_text(self, text: str) -> None:
        # Native providers track tokens incrementally via accept_token(); the
        # builtin fallback reads the text supplied to mask_logits/filter_logits.
        self._prefix_text = str(text)

    def accept_token(self, token_id: int) -> bool:
        if not self.active:
            return True
        if self._native_mask is not None:
            self._native_mask.accept(int(token_id))
        self._last_accept_id = int(token_id)
        return True

    def _decode_prefix_ids(self, prefix_ids: Sequence[int]) -> str:
        if not prefix_ids:
            return ""
        if self.tokenizer is not None:
            try:
                return self.tokenizer.decode(
                    list(prefix_ids), skip_special_tokens=False
                )
            except TypeError:
                return self.tokenizer.decode(list(prefix_ids))
        catalog = self._get_catalog()
        return "".join(
            catalog.id_to_text.get(int(tid), "")
            for tid in prefix_ids
            if int(tid) not in catalog.eos_ids
        )

    def accept_token_row(self, row: int, token_id: int) -> bool:
        """Advance the per-sequence grammar state for batched decoding."""
        if not self.active:
            return True
        mask = self._row_masks.get(int(row))
        if mask is not None:
            mask.accept(int(token_id))
        self._last_accept_id = int(token_id)
        return True

    def mask_logits_batch(
        self,
        logits: torch.Tensor,
        *,
        prefix_ids_batch: Sequence[Sequence[int]],
        finished_batch: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        """Per-sequence constrained logits masking for a padded decode batch.

        Each row owns an independent XGrammar ``GrammarMatcher`` (compiled
        grammar reused from process cache); their bitmasks are filled into one
        ``[B, vocab]`` bitmask and applied together.  Finished rows are left
        untouched.  Inactive returns the exact logits object (idle bypass).
        """
        if not self.active or self.grammar is None:
            return logits
        if logits.dim() == 1:
            squeeze = True
            logits_2d = logits.unsqueeze(0)
        else:
            squeeze = False
            logits_2d = logits
        batch = int(logits_2d.shape[0])
        if len(prefix_ids_batch) != batch:
            raise BackendError(
                f"prefix_ids_batch length {len(prefix_ids_batch)} != batch {batch}"
            )
        active_rows = [
            row
            for row in range(batch)
            if not (
                finished_batch is not None
                and row < len(finished_batch)
                and bool(finished_batch[row])
            )
        ]
        if not active_rows:
            return logits
        vocab = int(logits_2d.shape[-1])
        if isinstance(self._native_mask, _XGrammarMask):
            row_masks: List[_XGrammarMask] = []
            native_ok = True
            for row in active_rows:
                rm = self._row_masks.get(row)
                if rm is None:
                    rm = _XGrammarMask(self.schema or {}, self.tokenizer)
                    self._row_masks[row] = rm
                if not rm._ensure():
                    native_ok = False
                    break
                row_masks.append(rm)
            if native_ok and row_masks:
                xgr = row_masks[0]._xgr
                grammar_vocab = int(row_masks[0]._grammar_vocab_size or vocab)
                grammar_vocab = max(1, min(grammar_vocab, vocab))
                alloc = getattr(xgr, "allocate_token_bitmask", None)
                if callable(alloc):
                    bitmask = alloc(len(active_rows), grammar_vocab)
                else:  # pragma: no cover - older xgrammar fallback
                    bitmask = torch.full(
                        (
                            len(active_rows),
                            max(1, (grammar_vocab + 31) // 32),
                        ),
                        -1,
                        dtype=torch.int32,
                        device=logits_2d.device,
                    )
                for j, rm in enumerate(row_masks):
                    rm._matcher.fill_next_token_bitmask(bitmask, j)
                bitmask = bitmask.to(logits_2d.device)
                out = logits_2d.clone()
                rows = out[active_rows].clone()
                apply_inplace = getattr(xgr, "apply_token_bitmask_inplace", None)
                if callable(apply_inplace):
                    if grammar_vocab < vocab:
                        sub = rows[:, :grammar_vocab].clone()
                        apply_inplace(
                            sub, bitmask, vocab_size=grammar_vocab
                        )
                        rows[:, :grammar_vocab] = sub
                        rows[:, grammar_vocab:] = float("-inf")
                    else:
                        apply_inplace(rows, bitmask, vocab_size=vocab)
                else:
                    # Manual LSB-first bit unpack fallback (torch 2.5 has no unpackbits).
                    words = bitmask.to(torch.int64)
                    shifts = torch.arange(
                        32, device=words.device, dtype=torch.int64
                    ).view(1, 1, 32)
                    bits = (
                        (words.unsqueeze(-1) >> shifts) & 1
                    ).reshape(len(active_rows), -1)
                    allowed = torch.zeros(
                        (len(active_rows), vocab),
                        dtype=torch.bool,
                        device=out.device,
                    )
                    allowed[:, :grammar_vocab] = bits[
                        :, :grammar_vocab
                    ].bool().to(out.device)
                    rows = rows.masked_fill(~allowed, float("-inf"))
                out[active_rows] = rows
                return out.squeeze(0) if squeeze else out
        # Builtin/outlines fallback: stateless per-row prefix grammar mask.
        out = logits_2d.clone()
        for row in active_rows:
            full_prefix = self._decode_prefix_ids(prefix_ids_batch[row])
            mask = self.token_mask(full_prefix, vocab, device=out.device)
            if not bool(mask.any()):
                raise BackendError(
                    "constrained JSON decoder has no valid continuations from "
                    f"prefix {full_prefix!r}"
                )
            out[row] = logits_2d[row].masked_fill(~mask, float("-inf"))
        return out.squeeze(0) if squeeze else out

    def mask_logits(
        self,
        logits: torch.Tensor,
        *,
        prefix_text: str = "",
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Mask logits to schema-valid next tokens for an ACTIVE routed turn."""
        if not self.active or self.grammar is None:
            return logits
        vocab = int(logits.shape[-1])
        if self._native_mask is not None:
            native = self._native_mask.apply(logits)
            if native is not None:
                return native
        # Builtin dependency-free fallback.
        if prefix_ids is not None:
            if self.tokenizer is not None:
                try:
                    full_prefix = self.tokenizer.decode(
                        list(prefix_ids), skip_special_tokens=False
                    )
                except Exception:
                    full_prefix = prefix_text
            else:
                catalog = self._get_catalog()
                full_prefix = "".join(
                    catalog.id_to_text.get(int(tid), "")
                    for tid in prefix_ids
                    if int(tid) not in catalog.eos_ids
                )
        else:
            full_prefix = prefix_text
        mask = self.token_mask(full_prefix, vocab, device=logits.device)
        if not bool(mask.any()):
            raise BackendError(
                "constrained JSON decoder has no valid continuations from prefix "
                f"{full_prefix!r}"
            )
        return logits.masked_fill(~mask, float("-inf"))

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not isinstance(logits, torch.Tensor):  # pragma: no cover - defensive
            return logits
        if kwargs.get("prefix_ids") is not None or kwargs.get("prefix_text"):
            return self.mask_logits(
                logits,
                prefix_text=str(kwargs.get("prefix_text") or ""),
                prefix_ids=kwargs.get("prefix_ids"),
            )
        return self.mask_logits(logits, prefix_text=self._prefix_text)

    def is_valid_output(self, text: str, *, schema: Optional[Mapping[str, Any]] = None) -> bool:
        target = schema if schema is not None else (
            self.schema if self.schema is not None else self.build_turn_schema(route_tag=None)
        )
        return validate_json_text(text, target)

    def precompile(
        self,
        *,
        route_tag: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
        base_schema: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Pre-compile a grammar schema without activating an active turn.

        Safe to call while the backend is idle: it never changes ``active``,
        logits, or the idle path.  Returns timing/cache metadata for
        observability (``onb serve`` calls this at cartridge load time).
        """
        built = (
            copy.deepcopy(dict(schema))
            if schema is not None
            else self.build_turn_schema(route_tag=route_tag, base_schema=base_schema)
        )
        # Legacy v1 field: retain the historical SHA-256 for compatibility.
        schema_text = json.dumps(built, sort_keys=True, separators=(",", ":"))
        schema_hash = hashlib.sha256(schema_text.encode("utf-8")).hexdigest()
        started = time.perf_counter()
        result: Dict[str, Any] = {
            "provider": self.provider,
            "schema_hash": schema_hash,
            "schema_contract": SCHEMA_CONTRACT,
            "order_preserving_schema_hash": order_preserving_schema_hash(built),
            "property_order_preserved": PROPERTY_ORDER_INVARIANT,
            "schema_valid": True,
            "active_turn_changed": False,
        }
        if self.provider == "xgrammar" and self.tokenizer is not None:
            mask = _XGrammarMask(built, self.tokenizer)
            info = mask.precompile()
            result.update(info)
            if not info.get("ok"):
                result["provider_fallback"] = "builtin"
                result["ok"] = True
                result["cached"] = False
        elif self.provider == "outlines" and self.tokenizer is not None:
            mask = _OutlinesMask(built, self.tokenizer)
            t0 = time.perf_counter()
            ok = mask._ensure()
            result.update({
                "ok": bool(ok),
                "cached": False,
                "compile_ms": (time.perf_counter() - t0) * 1000.0,
            })
            if not ok:
                result["provider_fallback"] = "builtin"
                result["ok"] = True
        else:
            t0 = time.perf_counter()
            JSONSchemaPrefixGrammar(built)
            result.update({
                "ok": True,
                "cached": True,
                "provider_fallback": "builtin" if self.provider != "builtin" else None,
                "compile_ms": 0.0,
            })
        result["total_ms"] = float((time.perf_counter() - started) * 1000.0)
        return result

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        info.update({
            "provider": self.provider,
            "requested_provider": self.requested_provider,
            "route_tag": self.route_tag,
            "schema": copy.deepcopy(self.schema) if self.schema is not None else None,
        })
        return info


__all__ = [
    "ConstrainedJSONBackend",
    "JSONSchemaPrefixGrammar",
    "SchemaTemplate",
    "SCHEMA_CONTRACT",
    "SCHEMA_SLOT_MARKER",
    "PROPERTY_ORDER_INVARIANT",
    "order_preserving_schema_text",
    "order_preserving_schema_hash",
    "property_order_paths",
    "assert_property_order_preserved",
    "with_routed_suffix",
    "validate_instance",
    "validate_json_text",
    "detect_provider",
    "provider_available",
]
