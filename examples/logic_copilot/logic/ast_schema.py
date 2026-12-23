"""Flat, XGrammar-friendly JSON Schema for the ONB Logic Copilot constraint AST.

The schema is intentionally shallow and explicit so a frozen ~1.5B model can
emit it reliably inside Constrained JSON decoding:

* top-level ``num_positions``, ``position_base`` (optional, default 0),
  ``categories`` and ``constraints``;
* every constraint object requires ``source_clue`` **first** (before ``op`` and
  arguments) so the model quotes the exact clue span before formalizing it;
* atomic predicates are flat fields (no nested entity objects);
* boolean combinators (``xor`` / ``or`` / ``implies``) take a bounded ``args``
  list of constraint objects; the compiler enforces nesting depth <= 2.

The schema itself only bounds shapes and integer ranges.  Symbol existence and
SQLite policy caps are validated deterministically by :mod:`policy` and
:mod:`compiler` before Z3 is ever invoked.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, Sequence, Tuple

SCHEMA_VERSION = "onb.logic_ast.v1"
SCHEMA_ID = "https://open-neural-bus.dev/schemas/logic_ast.v1.json"

BINARY_OPS: Tuple[str, ...] = (
    "eq",
    "neq",
    "adjacent",
    "left_of",
    "right_of",
    "immediately_left_of",
    "immediately_right_of",
)
POSITION_OPS: Tuple[str, ...] = ("pos_eq", "pos_neq")
DISTANCE_OPS: Tuple[str, ...] = ("distance_eq",)
COMBINATOR_OPS: Tuple[str, ...] = ("xor", "or", "implies")
ATOMIC_OPS: Tuple[str, ...] = BINARY_OPS + POSITION_OPS + DISTANCE_OPS
SUPPORTED_OPS: Tuple[str, ...] = ATOMIC_OPS + COMBINATOR_OPS
FROZEN_ATOMIC_OPS: FrozenSet[str] = frozenset(ATOMIC_OPS)
FROZEN_COMBINATOR_OPS: FrozenSet[str] = frozenset(COMBINATOR_OPS)

# Kept deliberately small: larger finite-domain CSPs belong in a dedicated
# policy DB update rather than silent per-turn growth.
SCHEMA_MAX_DOMAIN_SIZE = 12
SCHEMA_MAX_CATEGORIES = 10
SCHEMA_MAX_CLAUSES = 128
SCHEMA_MAX_NESTING_DEPTH = 2
SCHEMA_MAX_CLUE_CHARS = 400

_CLUE_PROP = {
    "type": "string",
    "minLength": 1,
    "maxLength": SCHEMA_MAX_CLUE_CHARS,
    "description": "Exact natural-language clue span quoted before formalizing the predicate (must be the first property).",
}
_CATEGORY_A = {"type": "string", "minLength": 1, "maxLength": 64}
_VALUE_A = {"type": "string", "minLength": 1, "maxLength": 64}


def _atom_schema(op: str) -> Dict[str, Any]:
    props: Dict[str, Any] = {
        "source_clue": copy.deepcopy(_CLUE_PROP),
        "op": {"const": op},
        "category_a": copy.deepcopy(_CATEGORY_A),
        "value_a": copy.deepcopy(_VALUE_A),
    }
    required = ["source_clue", "op", "category_a", "value_a"]
    if op in BINARY_OPS or op in DISTANCE_OPS:
        props["category_b"] = copy.deepcopy(_CATEGORY_A)
        props["value_b"] = copy.deepcopy(_VALUE_A)
        required += ["category_b", "value_b"]
    if op in POSITION_OPS:
        props["position"] = {
            "type": "integer",
            "minimum": 0,
            "maximum": SCHEMA_MAX_DOMAIN_SIZE,
        }
        required.append("position")
    if op in DISTANCE_OPS:
        props["distance"] = {
            "type": "integer",
            "minimum": 1,
            "maximum": SCHEMA_MAX_DOMAIN_SIZE - 1,
        }
        required.append("distance")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": props,
    }


def _combinator_schema(op: str) -> Dict[str, Any]:
    max_items = 4 if op == "or" else 2
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["source_clue", "op", "args"],
        "properties": {
            "source_clue": copy.deepcopy(_CLUE_PROP),
            "op": {"const": op},
            "args": {
                "type": "array",
                "minItems": 2,
                "maxItems": max_items,
                "items": {"$ref": "#/$defs/constraint"},
            },
        },
    }


def build_logic_ast_schema() -> Dict[str, Any]:
    """Return a fresh JSON Schema mapping for the Phase-1 ZebraLogic AST."""
    atom_variants = [_atom_schema(op) for op in ATOMIC_OPS]
    combinator_variants = [_combinator_schema(op) for op in COMBINATOR_OPS]
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "ONB Logic Copilot Constraint AST v1",
        "description": (
            "Flat finite-domain position-assignment AST for deterministic "
            "QF_LIA Z3 compilation. source_clue is required first in every "
            "constraint object."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["num_positions", "categories", "constraints"],
        "properties": {
            "num_positions": {
                "type": "integer",
                "minimum": 2,
                "maximum": SCHEMA_MAX_DOMAIN_SIZE,
            },
            "position_base": {
                "type": "integer",
                "enum": [0, 1],
                "description": "Index base used by pos_eq/pos_neq position fields (default 0).",
            },
            "categories": {
                "type": "array",
                "minItems": 1,
                "maxItems": SCHEMA_MAX_CATEGORIES,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "values"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1, "maxLength": 64},
                        "values": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": SCHEMA_MAX_DOMAIN_SIZE,
                            "items": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 64,
                            },
                        },
                    },
                },
            },
            "constraints": {
                "type": "array",
                "minItems": 1,
                "maxItems": SCHEMA_MAX_CLAUSES,
                "items": {"$ref": "#/$defs/constraint"},
            },
        },
        "$defs": {
            "atom": {"anyOf": atom_variants},
            "combinator": {"anyOf": combinator_variants},
            "constraint": {
                "anyOf": [
                    {"$ref": "#/$defs/atom"},
                    {"$ref": "#/$defs/combinator"},
                ]
            },
        },
    }
    return schema


LOGIC_AST_SCHEMA: Dict[str, Any] = build_logic_ast_schema()


def schema_json(*, compact: bool = True) -> str:
    if compact:
        return json.dumps(
            build_logic_ast_schema(), sort_keys=True, separators=(",", ":")
        )
    return json.dumps(build_logic_ast_schema(), indent=2)


def write_schema(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(build_logic_ast_schema(), indent=2) + "\n", encoding="utf-8"
    )
    return out


def validate_with_jsonschema(instance: Mapping[str, Any]) -> bool:
    """Validate an AST with jsonschema when available (returns True/False)."""
    try:
        import jsonschema  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        return True
    jsonschema.validate(instance=dict(instance), schema=build_logic_ast_schema())
    return True


def schema_summary() -> Dict[str, Any]:
    schema = build_logic_ast_schema()
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_id": SCHEMA_ID,
        "supported_ops": list(SUPPORTED_OPS),
        "atomic_ops": list(ATOMIC_OPS),
        "combinator_ops": list(COMBINATOR_OPS),
        "max_domain_size": SCHEMA_MAX_DOMAIN_SIZE,
        "max_categories": SCHEMA_MAX_CATEGORIES,
        "max_clauses": SCHEMA_MAX_CLAUSES,
        "max_nesting_depth": SCHEMA_MAX_NESTING_DEPTH,
        "source_clue_first": True,
        "top_level_required": list(schema["required"]),
    }


__all__ = [
    "SCHEMA_VERSION",
    "SCHEMA_ID",
    "BINARY_OPS",
    "POSITION_OPS",
    "DISTANCE_OPS",
    "COMBINATOR_OPS",
    "ATOMIC_OPS",
    "SUPPORTED_OPS",
    "FROZEN_ATOMIC_OPS",
    "FROZEN_COMBINATOR_OPS",
    "SCHEMA_MAX_DOMAIN_SIZE",
    "SCHEMA_MAX_CATEGORIES",
    "SCHEMA_MAX_CLAUSES",
    "SCHEMA_MAX_NESTING_DEPTH",
    "SCHEMA_MAX_CLUE_CHARS",
    "LOGIC_AST_SCHEMA",
    "build_logic_ast_schema",
    "schema_json",
    "write_schema",
    "validate_with_jsonschema",
    "schema_summary",
]
