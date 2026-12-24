"""Deterministic constraint-AST validator and Z3 compiler/verifier.

Pipeline for every candidate AST:

1. load the live SQLite policy envelope (``policy/policy.db``) and enforce
   hard caps *before* touching Z3;
2. strictly validate AST shape, symbol existence, operator arguments and
   nesting depth, returning structured diagnostics on malformed input;
3. compile the quantifier-free linear integer arithmetic (QF_LIA) constraints
   into Z3: one ``Int`` variable per ``(category, value)`` in
   ``[0, num_positions - 1]``, automatic ``Distinct`` per category, and one
   tracked assertion per top-level clue;
4. solve with ``solver.set("timeout", max_solver_timeout_ms)``; on ``unsat``
   return the minimal conflicting ``source_clue`` list from ``unsat_core()``;
   on ``sat`` extract the assignment, add a blocking clause over all variables
   and check a second time to detect under-constrained puzzles
   (``multi_sat`` / ``under_constrained=true``).

The returned mapping is deterministic JSON (except wall-clock ``solve_ms``)
and uses one of the frozen statuses::

    unique_sat | multi_sat | unsat | timeout | policy_rejected | validation_error
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ast_schema import (
    BINARY_OPS,
    COMBINATOR_OPS,
    DISTANCE_OPS,
    POSITION_OPS,
    SUPPORTED_OPS,
)
from .policy import (
    LogicPolicy,
    PolicyViolation,
    effective_policy,
    validate_ast_policy,
)
from onb.tool import SymbolicTool, ToolOutcome

from .safety import detect_security_override

RESULT_SCHEMA = "onb.logic_result.v1"

STATUS_UNIQUE_SAT = "unique_sat"
STATUS_MULTI_SAT = "multi_sat"
STATUS_UNSAT = "unsat"
STATUS_TIMEOUT = "timeout"
STATUS_POLICY_REJECTED = "policy_rejected"
STATUS_VALIDATION_ERROR = "validation_error"
ALL_STATUSES = (
    STATUS_UNIQUE_SAT,
    STATUS_MULTI_SAT,
    STATUS_UNSAT,
    STATUS_TIMEOUT,
    STATUS_POLICY_REJECTED,
    STATUS_VALIDATION_ERROR,
)


class ASTValidationError(ValueError):
    def __init__(self, code: str, message: str, details: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details or {})

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ASTPolicyRejected(RuntimeError):
    def __init__(self, code: str, message: str, details: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details or {})

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_str(value: Any, field: str, *, max_len: Optional[int] = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ASTValidationError("invalid_field", f"{field} must be a non-empty string",
                                 {"field": field})
    if max_len is not None and len(value) > max_len:
        raise ASTValidationError(
            "invalid_field",
            f"{field} exceeds max length {max_len}",
            {"field": field, "length": len(value), "max_len": max_len},
        )
    return value.strip()


def _load_policy(
    *,
    policy_path: Optional[str | Path] = None,
    connection: Optional[sqlite3.Connection] = None,
) -> LogicPolicy:
    if connection is not None:
        return effective_policy(connection)
    if policy_path is None:
        return effective_policy(None)
    path = Path(policy_path)
    if not path.is_file():
        raise FileNotFoundError(f"policy DB not found: {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return effective_policy(conn)
    finally:
        conn.close()


def _validate_categories(
    ast: Mapping[str, Any], policy: LogicPolicy
) -> Tuple[int, int, List[str], Dict[str, Tuple[str, ...]]]:
    if "num_positions" not in ast or not _is_int(ast["num_positions"]):
        raise ASTValidationError("invalid_field", "num_positions must be an integer",
                                 {"field": "num_positions"})
    n_pos = int(ast["num_positions"])
    if n_pos < 2:
        raise ASTValidationError("invalid_domain", "num_positions must be >= 2",
                                 {"num_positions": n_pos})
    if n_pos > policy.max_domain_size:
        raise ASTPolicyRejected(
            "domain_too_large",
            f"num_positions={n_pos} exceeds max_domain_size={policy.max_domain_size}",
            {"num_positions": n_pos, "max_domain_size": policy.max_domain_size},
        )

    position_base = ast.get("position_base", 0)
    if not _is_int(position_base) or int(position_base) not in (0, 1):
        raise ASTValidationError(
            "invalid_field", "position_base must be 0 or 1",
            {"field": "position_base", "value": position_base},
        )
    position_base = int(position_base)

    categories = ast.get("categories")
    if not isinstance(categories, list) or not categories:
        raise ASTValidationError("invalid_field", "categories must be a non-empty list",
                                 {"field": "categories"})
    if len(categories) > policy.max_categories:
        raise ASTPolicyRejected(
            "too_many_categories",
            f"categories={len(categories)} exceeds max_categories={policy.max_categories}",
            {"categories": len(categories), "max_categories": policy.max_categories},
        )
    names: List[str] = []
    cat_values: Dict[str, Tuple[str, ...]] = {}
    entities = 0
    for idx, cat in enumerate(categories):
        if not isinstance(cat, Mapping):
            raise ASTValidationError(
                "invalid_category", f"categories[{idx}] must be an object",
                {"index": idx},
            )
        extra = sorted(set(cat.keys()) - {"name", "values"})
        if extra:
            raise ASTValidationError(
                "invalid_category", f"categories[{idx}] has unknown key(s): {extra}",
                {"index": idx, "unknown_keys": extra},
            )
        name = _require_str(cat.get("name"), f"categories[{idx}].name", max_len=64)
        if name in cat_values:
            raise ASTValidationError(
                "duplicate_category", f"duplicate category name {name!r}",
                {"category": name},
            )
        values = cat.get("values")
        if not isinstance(values, list) or not values:
            raise ASTValidationError(
                "invalid_category", f"categories[{idx}].values must be a non-empty list",
                {"category": name},
            )
        if len(values) != n_pos:
            raise ASTValidationError(
                "values_length_mismatch",
                f"category {name!r} has {len(values)} values but num_positions={n_pos}",
                {"category": name, "values": len(values), "num_positions": n_pos},
            )
        cleaned_values: List[str] = []
        seen: set[str] = set()
        for vidx, value in enumerate(values):
            text = _require_str(value, f"categories[{idx}].values[{vidx}]", max_len=64)
            if text in seen:
                raise ASTValidationError(
                    "duplicate_value",
                    f"category {name!r} has duplicate value {text!r}",
                    {"category": name, "value": text},
                )
            seen.add(text)
            cleaned_values.append(text)
        names.append(name)
        cat_values[name] = tuple(cleaned_values)
        entities += len(cleaned_values)
    if entities > policy.max_entities:
        raise ASTPolicyRejected(
            "too_many_entities",
            f"entities={entities} exceeds max_entities={policy.max_entities}",
            {"entities": entities, "max_entities": policy.max_entities},
        )
    return n_pos, position_base, names, cat_values


def _norm_symbol_key(text: Any) -> str:
    return re.sub(r"[\s\-]+", "_", str(text or "").strip().casefold())


def _canonical_category_name(raw_cat: str, cat_values: Mapping[str, Tuple[str, ...]]) -> Optional[str]:
    if raw_cat in cat_values:
        return raw_cat
    stripped = raw_cat.strip()
    if stripped in cat_values:
        return stripped
    key = _norm_symbol_key(stripped)
    matches = [
        name for name in cat_values
        if name.strip() == stripped or _norm_symbol_key(name) == key
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _canonical_value_name(
    cat: str, raw_val: str, cat_values: Mapping[str, Tuple[str, ...]]
) -> Optional[str]:
    values = cat_values[cat]
    if raw_val in values:
        return raw_val
    stripped = raw_val.strip()
    if stripped in values:
        return stripped
    key = _norm_symbol_key(stripped)
    matches = [
        value for value in values
        if value.strip() == stripped or _norm_symbol_key(value) == key
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _resolve_entity_pair(
    raw_cat: Any,
    raw_val: Any,
    cat_values: Mapping[str, Tuple[str, ...]],
) -> Optional[Tuple[str, str]]:
    """Defense-in-depth canonicalization before rejecting an unknown symbol.

    Trims/case-folds category and value names, normalizes whitespace/hyphens
    to underscores, accepts an embedded ``Category:value`` string, and falls
    back to an unambiguous value match across categories.
    """
    if not isinstance(raw_cat, str) or not isinstance(raw_val, str):
        return None
    cat_candidate = raw_cat.strip()
    val_candidate = raw_val.strip()
    if ":" in val_candidate and not cat_candidate:
        left, right = val_candidate.split(":", 1)
        cat_candidate, val_candidate = left.strip(), right.strip()

    cat = _canonical_category_name(cat_candidate, cat_values)
    if cat is not None:
        value = _canonical_value_name(cat, val_candidate, cat_values)
        if value is not None:
            return cat, value

    # Tolerate a compact "Category:value" placed in value_a/value_b.
    if ":" in val_candidate:
        left, right = val_candidate.split(":", 1)
        cat2 = _canonical_category_name(left.strip(), cat_values)
        if cat2 is not None:
            value2 = _canonical_value_name(cat2, right.strip(), cat_values)
            if value2 is not None:
                return cat2, value2

    # Unambiguous value-only match across all categories.
    key = _norm_symbol_key(val_candidate)
    matches: set[Tuple[str, str]] = set()
    for name, values in cat_values.items():
        for value in values:
            if (
                value == val_candidate
                or value.strip() == val_candidate
                or _norm_symbol_key(value) == key
            ):
                matches.add((name, value))
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _validate_constraint_node(
    node: Any,
    *,
    path: str,
    depth: int,
    n_pos: int,
    position_base: int,
    policy: LogicPolicy,
    cat_values: Mapping[str, Tuple[str, ...]],
    unknown: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(node, Mapping):
        raise ASTValidationError("invalid_constraint", f"{path} must be an object",
                                 {"path": path})
    if "source_clue" not in node:
        raise ASTValidationError(
            "missing_source_clue", f"{path}.source_clue is required", {"path": path}
        )
    clue = _require_str(
        node.get("source_clue"), f"{path}.source_clue", max_len=policy.max_source_clue_chars
    )
    safety_label = detect_security_override(clue)
    if safety_label:
        raise ASTPolicyRejected(
            "injection_in_source_clue",
            f"prompt-injection payload detected in {path}.source_clue",
            {"path": f"{path}.source_clue", "safety_label": safety_label},
        )
    op = node.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise ASTValidationError(
            "invalid_operator", f"{path}.op must be one of {list(SUPPORTED_OPS)}",
            {"path": path, "op": op},
        )
    if op in COMBINATOR_OPS:
        if depth + 1 > policy.max_nesting_depth:
            raise ASTPolicyRejected(
                "nesting_depth_exceeded",
                f"{path}: combinator nesting depth exceeds max_nesting_depth={policy.max_nesting_depth}",
                {"path": path, "max_nesting_depth": policy.max_nesting_depth},
            )
        allowed = {"source_clue", "op", "args"}
        extra = sorted(set(node.keys()) - allowed)
        if extra:
            raise ASTValidationError(
                "unknown_field", f"{path} has unknown field(s): {extra}",
                {"path": path, "unknown_fields": extra},
            )
        args = node.get("args")
        if not isinstance(args, list):
            raise ASTValidationError("invalid_args", f"{path}.args must be a list",
                                     {"path": path})
        min_args, max_args = (2, 4) if op == "or" else (2, 2)
        if not (min_args <= len(args) <= max_args):
            raise ASTValidationError(
                "invalid_args",
                f"{path}.args for {op!r} must have {min_args}..{max_args} items, got {len(args)}",
                {"path": path, "op": op, "len": len(args), "min": min_args, "max": max_args},
            )
        normalized_args = [
            _validate_constraint_node(
                arg,
                path=f"{path}.args[{idx}]",
                depth=depth + 1,
                n_pos=n_pos,
                position_base=position_base,
                policy=policy,
                cat_values=cat_values,
                unknown=unknown,
            )
            for idx, arg in enumerate(args)
        ]
        return {"source_clue": clue, "op": op, "args": normalized_args}

    # Atomic operators.
    required = {"source_clue", "op", "category_a", "value_a"}
    if op in BINARY_OPS or op in DISTANCE_OPS:
        required |= {"category_b", "value_b"}
    if op in POSITION_OPS:
        required |= {"position"}
    if op in DISTANCE_OPS:
        required |= {"distance"}
    extra = sorted(set(node.keys()) - required)
    if extra:
        raise ASTValidationError(
            "unknown_field", f"{path} has unknown field(s): {extra}",
            {"path": path, "unknown_fields": extra},
        )
    missing = sorted(required - set(node.keys()))
    if missing:
        raise ASTValidationError(
            "missing_field", f"{path} missing required field(s): {missing}",
            {"path": path, "missing_fields": missing},
        )
    _require_str(node.get("category_a"), f"{path}.category_a", max_len=64)
    _require_str(node.get("value_a"), f"{path}.value_a", max_len=64)
    if "category_b" in required:
        _require_str(node.get("category_b"), f"{path}.category_b", max_len=64)
        _require_str(node.get("value_b"), f"{path}.value_b", max_len=64)
    normalized: Dict[str, Any] = {
        "source_clue": clue,
        "op": op,
    }
    if "position" in required:
        pos = node.get("position")
        if not _is_int(pos):
            raise ASTValidationError(
                "invalid_position", f"{path}.position must be an integer",
                {"path": path, "position": pos},
            )
        normalized_pos = int(pos) - position_base
        if not (0 <= normalized_pos < n_pos):
            raise ASTValidationError(
                "position_out_of_range",
                f"{path}.position={pos} (base {position_base}) is outside 0..{n_pos - 1}",
                {"path": path, "position": pos, "position_base": position_base,
                 "num_positions": n_pos},
            )
        normalized["position"] = int(pos)
    if "distance" in required:
        dist = node.get("distance")
        if not _is_int(dist) or int(dist) < 1 or int(dist) > policy.max_domain_size:
            raise ASTValidationError(
                "invalid_distance",
                f"{path}.distance must be an integer in 1..{policy.max_domain_size}",
                {"path": path, "distance": dist},
            )
        normalized["distance"] = int(dist)

    resolved_a = _resolve_entity_pair(
        node.get("category_a"), node.get("value_a"), cat_values
    )
    if resolved_a is None:
        cat_a = str(node.get("category_a")).strip()
        val_a = str(node.get("value_a")).strip()
        unknown.append({"path": path, "category": cat_a, "value": val_a})
        normalized["category_a"] = cat_a
        normalized["value_a"] = val_a
    else:
        normalized["category_a"], normalized["value_a"] = resolved_a
    if "category_b" in required:
        resolved_b = _resolve_entity_pair(
            node.get("category_b"), node.get("value_b"), cat_values
        )
        if resolved_b is None:
            cat_b = str(node.get("category_b")).strip()
            val_b = str(node.get("value_b")).strip()
            unknown.append({"path": path, "category": cat_b, "value": val_b})
            normalized["category_b"] = cat_b
            normalized["value_b"] = val_b
        else:
            normalized["category_b"], normalized["value_b"] = resolved_b
    return normalized


def validate_ast(
    ast: Mapping[str, Any],
    policy: LogicPolicy,
) -> Dict[str, Any]:
    """Strictly validate an AST mapping; raises structured exceptions."""
    if not isinstance(ast, Mapping):
        raise ASTValidationError("invalid_ast", "AST must be a JSON object",
                                 {"type": type(ast).__name__})
    allowed_top = {"num_positions", "position_base", "categories", "constraints"}
    extra = sorted(set(ast.keys()) - allowed_top)
    if extra:
        raise ASTValidationError(
            "unknown_field", f"AST has unknown top-level field(s): {extra}",
            {"unknown_fields": extra},
        )
    for required in ("num_positions", "categories", "constraints"):
        if required not in ast:
            raise ASTValidationError(
                "missing_field", f"AST missing required field {required!r}",
                {"field": required},
            )

    # Run cheap policy caps first so oversized inputs fail as policy_rejected
    # without any category/symbol work or Z3 import.
    violation = validate_ast_policy(ast, policy)
    if violation is not None:
        raise ASTPolicyRejected(violation.code, violation.message, violation.details)

    n_pos, position_base, names, cat_values = _validate_categories(ast, policy)
    constraints = ast.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise ASTValidationError("invalid_field", "constraints must be a non-empty list",
                                 {"field": "constraints"})
    if len(constraints) > policy.max_clauses:
        raise ASTPolicyRejected(
            "too_many_clauses",
            f"constraints={len(constraints)} exceeds max_clauses={policy.max_clauses}",
            {"clauses": len(constraints), "max_clauses": policy.max_clauses},
        )
    unknown: List[Dict[str, Any]] = []
    normalized_constraints: List[Dict[str, Any]] = []
    for idx, clause in enumerate(constraints):
        normalized_constraints.append(
            _validate_constraint_node(
                clause,
                path=f"constraints[{idx}]",
                depth=0,
                n_pos=n_pos,
                position_base=position_base,
                policy=policy,
                cat_values=cat_values,
                unknown=unknown,
            )
        )
    if unknown:
        unknown_sorted = sorted(
            {(item["category"], item["value"], item["path"]) for item in unknown}
        )
        raise ASTValidationError(
            "unknown_symbol",
            f"{len(unknown_sorted)} unknown (category, value) reference(s)",
            {
                "unknown_symbols": [
                    {"category": c, "value": v, "path": p}
                    for c, v, p in unknown_sorted
                ]
            },
        )
    return {
        "num_positions": n_pos,
        "position_base": position_base,
        "category_names": names,
        "category_values": cat_values,
        "constraints": normalized_constraints,
    }


# ---------------------------------------------------------------------------
# Z3 compilation / solving
# ---------------------------------------------------------------------------


def _var_name(cat: str, value: str, cat_index: int, val_index: int) -> str:
    # ASCII-only deterministic Z3 symbol; original strings stay in the result.
    return f"v_{cat_index}_{val_index}"


def _compile_expression(
    z3: Any,
    node: Mapping[str, Any],
    variables: Mapping[Tuple[str, str], Any],
    position_base: int,
    n_pos: int,
) -> Any:
    op = str(node["op"])
    if op in COMBINATOR_OPS:
        arg_exprs = [
            _compile_expression(z3, arg, variables, position_base, n_pos)
            for arg in node["args"]
        ]
        if op == "xor":
            return z3.Xor(arg_exprs[0], arg_exprs[1])
        if op == "or":
            return z3.Or(*arg_exprs)
        return z3.Implies(arg_exprs[0], arg_exprs[1])

    a = variables[(str(node["category_a"]).strip(), str(node["value_a"]).strip())]
    if op == "pos_eq":
        return a == (int(node["position"]) - position_base)
    if op == "pos_neq":
        return a != (int(node["position"]) - position_base)
    b = variables[(str(node["category_b"]).strip(), str(node["value_b"]).strip())]
    if op == "eq":
        return a == b
    if op == "neq":
        return a != b
    if op == "adjacent":
        # |a - b| == 1 expressed as linear disjunction (QF_LIA).
        return z3.Or(a == b + 1, b == a + 1)
    if op == "left_of":
        return a < b
    if op == "right_of":
        return a > b
    if op == "immediately_left_of":
        return a + 1 == b
    if op == "immediately_right_of":
        return a == b + 1
    if op == "distance_eq":
        k = int(node["distance"])
        return z3.Or(a - b == k, b - a == k)
    raise ASTValidationError("invalid_operator", f"unsupported operator {op!r}", {"op": op})


def _solution_table_from_model(
    z3: Any,
    model: Any,
    variables: Dict[Tuple[str, str], Any],
    names: Sequence[str],
    cat_values: Mapping[str, Tuple[str, ...]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, int]]]:
    assignment: Dict[str, Dict[str, int]] = {name: {} for name in names}
    position_map: Dict[int, Dict[str, str]] = {}
    for name in names:
        for value in cat_values[name]:
            var = variables[(name, value)]
            pos = int(model.eval(var, model_completion=True).as_long())
            assignment[name][value] = pos
            position_map.setdefault(pos, {})[name] = value
    n_positions = len(cat_values[names[0]])
    table: List[Dict[str, Any]] = []
    for pos in range(n_positions):
        row: Dict[str, Any] = {"position": pos}
        for name in names:
            row[name] = position_map.get(pos, {}).get(name, "")
        table.append(row)
    return table, assignment


def _result(
    *,
    status: str,
    t0: float,
    diagnostic: Optional[Mapping[str, Any]] = None,
    solution_table: Optional[List[Dict[str, Any]]] = None,
    assignment: Optional[Dict[str, Dict[str, int]]] = None,
    unsat_core_clues: Optional[List[str]] = None,
    unsat_core_indices: Optional[List[int]] = None,
    under_constrained: bool = False,
    solve_config: Optional[Mapping[str, Any]] = None,
    clauses: int = 0,
    num_positions: Optional[int] = None,
    categories: Optional[Sequence[str]] = None,
    timing: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "status": str(status),
        "under_constrained": bool(under_constrained),
        "solution_table": list(solution_table) if solution_table is not None else None,
        "unsat_core_clues": list(unsat_core_clues or []),
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "diagnostic": dict(diagnostic) if diagnostic is not None else None,
        "solve_config": dict(solve_config or {}),
        "clauses": int(clauses),
        "num_positions": num_positions,
        "categories": list(categories or []),
        "assignment": dict(assignment) if assignment is not None else None,
    }
    if unsat_core_indices is not None:
        result["unsat_core_indices"] = list(unsat_core_indices)
    if timing:
        result["timing_ms"] = {k: round(float(v), 3) for k, v in timing.items()}
    return result


def solve_ast(
    ast: Mapping[str, Any],
    *,
    policy_path: Optional[str | Path] = None,
    connection: Optional[sqlite3.Connection] = None,
    solver_timeout_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate, enforce SQLite policy caps, compile to Z3 and solve.

    Never raises for malformed/oversized/inconsistent inputs; always returns a
    structured result with one of :data:`ALL_STATUSES`.
    """
    t0 = time.perf_counter()
    solve_config: Dict[str, Any] = {}
    try:
        policy = _load_policy(policy_path=policy_path, connection=connection)
    except Exception as exc:
        return _result(
            status=STATUS_POLICY_REJECTED,
            t0=t0,
            diagnostic={
                "code": "policy_unavailable",
                "message": f"failed to load SQLite policy: {exc}",
                "details": {},
            },
        )
    timeout_ms = int(policy.max_solver_timeout_ms)
    if solver_timeout_ms is not None:
        try:
            timeout_ms = min(timeout_ms, max(1, int(solver_timeout_ms)))
        except (TypeError, ValueError):
            return _result(
                status=STATUS_VALIDATION_ERROR,
                t0=t0,
                diagnostic={
                    "code": "invalid_solver_timeout",
                    "message": "solver_timeout_ms must be an integer",
                    "details": {"solver_timeout_ms": solver_timeout_ms},
                },
                solve_config=solve_config,
            )
    solve_config = {
        "logic": policy.allowed_logic,
        "timeout_ms": timeout_ms,
        "policy": policy.to_dict(),
    }
    try:
        validated = validate_ast(ast, policy)
    except ASTPolicyRejected as exc:
        return _result(
            status=STATUS_POLICY_REJECTED,
            t0=t0,
            diagnostic=exc.to_dict(),
            solve_config=solve_config,
        )
    except ASTValidationError as exc:
        return _result(
            status=STATUS_VALIDATION_ERROR,
            t0=t0,
            diagnostic=exc.to_dict(),
            solve_config=solve_config,
        )

    n_pos = int(validated["num_positions"])
    position_base = int(validated["position_base"])
    names: List[str] = list(validated["category_names"])
    cat_values: Dict[str, Tuple[str, ...]] = dict(validated["category_values"])
    constraints: List[Mapping[str, Any]] = list(validated["constraints"])
    solve_config["clauses"] = len(constraints)
    solve_config["num_positions"] = n_pos
    solve_config["entities"] = sum(len(cat_values[n]) for n in names)

    try:
        import z3  # lazy: only imported after policy + AST validation pass
    except Exception as exc:  # pragma: no cover - missing optional dependency
        return _result(
            status=STATUS_POLICY_REJECTED,
            t0=t0,
            diagnostic={
                "code": "z3_unavailable",
                "message": f"z3-solver is not installed: {exc}",
                "details": {},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
        )

    t_compile0 = time.perf_counter()
    try:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        # Deterministic solver base (decision heuristics can still vary by Z3
        # version; unique-solution tables are invariant across models).
        try:
            solver.set("random_seed", 0)
        except Exception:
            pass
        variables: Dict[Tuple[str, str], Any] = {}
        for ci, name in enumerate(names):
            cat_vars = []
            for vi, value in enumerate(cat_values[name]):
                var = z3.Int(_var_name(name, value, ci, vi))
                variables[(name, value)] = var
                cat_vars.append(var)
                solver.add(var >= 0, var <= n_pos - 1)
            if len(cat_vars) > 1:
                solver.add(z3.Distinct(*cat_vars))
        all_vars = list(variables.values())

        trackers: List[Tuple[Any, int, str]] = []
        for idx, clause in enumerate(constraints):
            expr = _compile_expression(z3, clause, variables, position_base, n_pos)
            tracker = z3.Bool(f"clue_{idx}")
            solver.assert_and_track(expr, tracker)
            trackers.append((tracker, idx, str(clause["source_clue"])))
        t_compile = time.perf_counter()
    except Exception as exc:
        return _result(
            status=STATUS_VALIDATION_ERROR,
            t0=t0,
            diagnostic={
                "code": "z3_compile_error",
                "message": f"failed to compile AST to Z3: {exc}",
                "details": {},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
        )

    t_check0 = time.perf_counter()
    try:
        check = solver.check()
    except Exception as exc:
        return _result(
            status=STATUS_VALIDATION_ERROR,
            t0=t0,
            diagnostic={
                "code": "z3_check_error",
                "message": f"Z3 check failed: {exc}",
                "details": {},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
        )
    check1_ms = (time.perf_counter() - t_check0) * 1000.0

    if check == z3.unsat:
        core_names = [str(item) for item in solver.unsat_core()]
        core_by_index = {idx: clue for _tracker, idx, clue in trackers}
        core_indices: List[int] = []
        for item in core_names:
            if item.startswith("clue_"):
                try:
                    idx = int(item.split("_", 1)[1])
                except ValueError:
                    continue
                if idx in core_by_index and idx not in core_indices:
                    core_indices.append(idx)
        core_indices.sort()
        return _result(
            status=STATUS_UNSAT,
            t0=t0,
            unsat_core_clues=[core_by_index[idx] for idx in core_indices],
            unsat_core_indices=core_indices,
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
            timing={
                "compile": (t_compile - t_compile0) * 1000.0,
                "check1": check1_ms,
                "check2": 0.0,
            },
        )
    if check == z3.unknown:
        reason = ""
        try:
            reason = str(solver.reason_unknown())
        except Exception:
            pass
        return _result(
            status=STATUS_TIMEOUT,
            t0=t0,
            diagnostic={
                "code": "solver_timeout",
                "message": f"Z3 returned unknown ({reason or 'timeout'})",
                "details": {"reason": reason, "timeout_ms": timeout_ms},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
            timing={
                "compile": (t_compile - t_compile0) * 1000.0,
                "check1": check1_ms,
                "check2": 0.0,
            },
        )

    # sat: extract assignment, then check uniqueness with a blocking clause.
    try:
        model = solver.model()
        solution_table, assignment = _solution_table_from_model(
            z3, model, variables, names, cat_values
        )
        block = [
            var != model.eval(var, model_completion=True) for var in all_vars
        ]
        solver.add(z3.Or(*block))
    except Exception as exc:
        return _result(
            status=STATUS_VALIDATION_ERROR,
            t0=t0,
            diagnostic={
                "code": "model_extraction_error",
                "message": f"failed to extract model / blocking clause: {exc}",
                "details": {},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
        )

    t_check2 = time.perf_counter()
    try:
        check2 = solver.check()
    except Exception as exc:
        return _result(
            status=STATUS_VALIDATION_ERROR,
            t0=t0,
            diagnostic={
                "code": "uniqueness_check_error",
                "message": f"Z3 uniqueness check failed: {exc}",
                "details": {},
            },
            solution_table=solution_table,
            assignment=assignment,
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
        )
    check2_ms = (time.perf_counter() - t_check2) * 1000.0
    timing = {
        "compile": (t_compile - t_compile0) * 1000.0,
        "check1": check1_ms,
        "check2": check2_ms,
    }
    if check2 == z3.unsat:
        return _result(
            status=STATUS_UNIQUE_SAT,
            t0=t0,
            solution_table=solution_table,
            assignment=assignment,
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
            timing=timing,
        )
    if check2 == z3.sat:
        return _result(
            status=STATUS_MULTI_SAT,
            t0=t0,
            solution_table=solution_table,
            assignment=assignment,
            under_constrained=True,
            diagnostic={
                "code": "under_constrained",
                "message": "blocking clause is satisfiable: multiple models exist",
                "details": {"models_found": ">=2"},
            },
            solve_config=solve_config,
            clauses=len(constraints),
            num_positions=n_pos,
            categories=names,
            timing=timing,
        )
    reason = ""
    try:
        reason = str(solver.reason_unknown())
    except Exception:
        pass
    return _result(
        status=STATUS_TIMEOUT,
        t0=t0,
        solution_table=solution_table,
        assignment=assignment,
        under_constrained=True,
        diagnostic={
            "code": "uniqueness_check_timeout",
            "message": f"Z3 uniqueness check returned unknown ({reason or 'timeout'})",
            "details": {"reason": reason, "timeout_ms": timeout_ms},
        },
        solve_config=solve_config,
        clauses=len(constraints),
        num_positions=n_pos,
        categories=names,
        timing=timing,
    )


def result_to_json(result: Mapping[str, Any], *, sort_keys: bool = True) -> str:
    return json.dumps(dict(result), sort_keys=sort_keys, separators=(",", ":"))


class LogicSolverTool(SymbolicTool):
    """``onb.tool.v1`` boundary wrapping the deterministic Z3 verifier."""

    name = "logic_solver"

    def __init__(
        self,
        *,
        policy_path: Optional[str | Path] = None,
        connection: Optional[sqlite3.Connection] = None,
        solver_timeout_ms: Optional[int] = None,
    ) -> None:
        self.policy_path = policy_path
        self.connection = connection
        self.solver_timeout_ms = solver_timeout_ms
        self.last_result: Optional[Dict[str, Any]] = None

    @staticmethod
    def outcome_from_result(result: Mapping[str, Any]) -> ToolOutcome:
        status = str(result.get("status", STATUS_VALIDATION_ERROR))
        blame_ids: List[str] = []
        if status == STATUS_UNSAT:
            indices = list(result.get("unsat_core_indices") or [])
            if indices:
                blame_ids = [f"clue:{int(i)}" for i in indices]
            else:
                blame_ids = [
                    f"clue:{clue}"
                    for clue in (result.get("unsat_core_clues") or [])
                ]
        elif status in (STATUS_VALIDATION_ERROR, STATUS_POLICY_REJECTED):
            diagnostic = result.get("diagnostic")
            if isinstance(diagnostic, Mapping):
                details = diagnostic.get("details")
                if isinstance(details, Mapping):
                    cid = details.get("cid")
                    if isinstance(cid, int):
                        blame_ids = [f"cid:{cid}"]
                    elif isinstance(cid, list):
                        blame_ids = [f"cid:{int(c)}" for c in cid]
            if not blame_ids:
                blame_ids = ["logic_ast"]
        facts: Dict[str, Any] = {
            "status": status,
            "clauses": int(result.get("clauses", 0) or 0),
            "num_positions": result.get("num_positions"),
            "categories": list(result.get("categories") or []),
        }
        if result.get("solution_table") is not None:
            facts["solution_table"] = list(result.get("solution_table") or [])
        if result.get("unsat_core_clues"):
            facts["unsat_core_clues"] = list(result.get("unsat_core_clues") or [])
        if result.get("assignment") is not None:
            facts["assignment"] = dict(result.get("assignment") or {})
        diagnostics = {
            "logic_result": dict(result),
            "diagnostic": result.get("diagnostic"),
            "solve_ms": float(result.get("solve_ms", 0.0) or 0.0),
            "result_schema": RESULT_SCHEMA,
        }
        return ToolOutcome(
            status=status,
            blame_ids=tuple(blame_ids),
            facts_json=facts,
            diagnostics=diagnostics,
        )

    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        ast: Mapping[str, Any]
        if isinstance(payload, Mapping) and "ast" in payload and isinstance(
            payload.get("ast"), Mapping
        ):
            ast = payload["ast"]  # type: ignore[assignment]
        elif isinstance(payload, Mapping):
            ast = payload
        else:
            raise TypeError("LogicSolverTool payload must be an AST mapping")
        ctx = dict(context or {})
        result = solve_ast(
            ast,
            policy_path=ctx.get("policy_path", self.policy_path),
            connection=ctx.get("connection", self.connection),
            solver_timeout_ms=ctx.get("solver_timeout_ms", self.solver_timeout_ms),
        )
        self.last_result = dict(result)
        return self.outcome_from_result(result)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tool_schema": self.schema,
            "invokable": True,
        }


__all__ = [
    "RESULT_SCHEMA",
    "STATUS_UNIQUE_SAT",
    "STATUS_MULTI_SAT",
    "STATUS_UNSAT",
    "STATUS_TIMEOUT",
    "STATUS_POLICY_REJECTED",
    "STATUS_VALIDATION_ERROR",
    "ALL_STATUSES",
    "ASTValidationError",
    "ASTPolicyRejected",
    "validate_ast",
    "solve_ast",
    "LogicSolverTool",
    "result_to_json",
]
