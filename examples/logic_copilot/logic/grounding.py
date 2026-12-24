"""Logic Copilot grounding contract adapter (``onb.grounding.v1``).

Implements Planes 2 and 4 for the logic cartridge:

* :meth:`LogicGrounding.scatter_and_extract` decomposes a puzzle header into
  per-clue micro-tasks and exposes the candidate entity symbol table.
* :meth:`LogicGrounding.sanity_gate` classifies post-decode failures as
  ``coverage_fail`` (missing/duplicate clue ids), ``grounding_fail`` (lexical
  entity mismatch against the source clue) or ``bounds_fail`` (out-of-range
  position/cid/domain metadata), with deterministic ``blame_ids``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from onb.grounding import (
    ERROR_BOUNDS,
    ERROR_COVERAGE,
    ERROR_GROUNDING,
    GROUNDING_SCHEMA,
    GroundedBatch,
    GroundingIssue,
    GroundingResult,
)

from .translation import (
    AT_HOUSE_1_BASED,
    NOT_AT_HOUSE_1_BASED,
    NOT_SAME_ENTITY,
    SAME_ENTITY,
    PuzzleHeader,
    grounding_issues_for_constraints,
    parse_puzzle_header,
)

_POSITION_CUE_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|leftmost|rightmost|"
    r"house\s*(?:#\s*)?[1-6]|house\s+(?:one|two|three|four|five|six))\b",
    re.IGNORECASE,
)


def coverage_issues(
    header: PuzzleHeader,
    compact_constraints: Sequence[Mapping[str, Any]],
    *,
    allow_multi_per_cid: bool = False,
) -> Tuple[List[int], List[int]]:
    counts: Dict[int, int] = {}
    for node in compact_constraints:
        try:
            cid = int(node.get("cid", -1))
        except (TypeError, ValueError):
            continue
        counts[cid] = counts.get(cid, 0) + 1
    all_cids = set(range(1, len(header.clues) + 1))
    missing = sorted(cid for cid in all_cids if cid not in counts)
    duplicate = sorted(
        cid
        for cid, n in counts.items()
        if n > 1 and cid in all_cids and not allow_multi_per_cid
    )
    return missing, duplicate


def suspect_repair_cids(
    header: PuzzleHeader,
    compact_constraints: Sequence[Mapping[str, Any]],
) -> List[int]:
    """Deterministic suspect signals for per-clue repair targeting.

    Flags clues whose parsed operator contradicts the surface position cue:
    an ``at_house_1_based`` / ``not_at_house_1_based`` operator on a clue with
    no positional phrase, or a ``same_entity`` / ``not_same_entity`` operator
    on a clue that explicitly names a house position.
    """
    ops_by_cid: Dict[int, List[str]] = {}
    for constraint in compact_constraints:
        try:
            cid = int(constraint.get("cid", -1))
        except (TypeError, ValueError):
            continue
        ops_by_cid.setdefault(cid, []).append(str(constraint.get("op", "")))
    suspects: List[int] = []
    clues = list(getattr(header, "clues", []) or [])
    for cid, ops in ops_by_cid.items():
        if not (1 <= cid <= len(clues)):
            continue
        has_position_cue = bool(_POSITION_CUE_RE.search(str(clues[cid - 1])))
        if any(
            op in (AT_HOUSE_1_BASED, NOT_AT_HOUSE_1_BASED)
            and not has_position_cue
            for op in ops
        ):
            suspects.append(cid)
        elif any(
            op in (SAME_ENTITY, NOT_SAME_ENTITY) and has_position_cue
            for op in ops
        ):
            suspects.append(cid)
    return sorted(set(suspects))


class LogicGrounding:
    """``onb.grounding.v1`` implementation for logic-grid puzzles."""

    schema = GROUNDING_SCHEMA
    pass_through = False
    is_noop = False

    def __init__(self, *, allow_multi_per_cid: bool = False) -> None:
        self.allow_multi_per_cid = bool(allow_multi_per_cid)

    def _header(self, raw_input: Any) -> PuzzleHeader:
        if isinstance(raw_input, PuzzleHeader):
            return raw_input
        if isinstance(raw_input, Mapping) and isinstance(
            raw_input.get("header"), PuzzleHeader
        ):
            return raw_input["header"]
        return parse_puzzle_header(str(raw_input))

    def scatter_and_extract(
        self,
        raw_input: Any,
        *,
        allow_multi_per_cid: Optional[bool] = None,
    ) -> GroundedBatch:
        header = self._header(raw_input)
        micro_tasks = tuple(
            {
                "cid": cid,
                "clue_id": f"cid:{cid}",
                "clue": header.clues[cid - 1],
            }
            for cid in range(1, len(header.clues) + 1)
        )
        symbols = tuple(header.entity_strings())
        flags = dict(
            allow_multi_per_cid=(
                self.allow_multi_per_cid
                if allow_multi_per_cid is None
                else bool(allow_multi_per_cid)
            )
        )
        return GroundedBatch(
            raw_input=raw_input,
            micro_tasks=micro_tasks,
            symbols=symbols,
            metadata={
                "header": header,
                "num_positions": int(header.num_positions),
                "num_categories": len(header.categories),
                "num_clues": len(header.clues),
                "entity_mode": header.entity_mode(),
                "source": "logic_lexical",
                **flags,
            },
        )

    @staticmethod
    def _decode_constraints(decoded_outputs: Any) -> Any:
        if isinstance(decoded_outputs, Mapping):
            if "constraints" in decoded_outputs:
                value = decoded_outputs.get("constraints")
                return list(value) if isinstance(value, (list, tuple)) else value
            if "ast" in decoded_outputs and isinstance(decoded_outputs["ast"], Mapping):
                value = decoded_outputs["ast"].get("constraints")
                return list(value) if isinstance(value, (list, tuple)) else value
            return decoded_outputs
        if isinstance(decoded_outputs, (list, tuple)):
            return list(decoded_outputs)
        return decoded_outputs

    def issues_for_constraints(
        self,
        header: PuzzleHeader,
        compact_constraints: Sequence[Mapping[str, Any]],
        *,
        allow_multi_per_cid: Optional[bool] = None,
        num_positions: Optional[int] = None,
    ) -> Dict[str, Any]:
        allow_multi = (
            self.allow_multi_per_cid
            if allow_multi_per_cid is None
            else bool(allow_multi_per_cid)
        )
        nodes = [dict(n) for n in compact_constraints if isinstance(n, Mapping)]
        missing, duplicate = coverage_issues(
            header, nodes, allow_multi_per_cid=allow_multi
        )
        grounding = list(grounding_issues_for_constraints(header, nodes))
        bounds: List[Dict[str, Any]] = []
        n_clues = len(header.clues)
        for node in nodes:
            try:
                cid = int(node.get("cid", -1))
            except (TypeError, ValueError):
                cid = -1
            if cid < 1 or cid > n_clues:
                bounds.append({
                    "kind": "cid_out_of_range",
                    "cid": cid,
                    "num_clues": n_clues,
                })
            for field in ("k", "position"):
                if field in node:
                    try:
                        value = int(node[field])
                    except (TypeError, ValueError):
                        bounds.append({
                            "kind": "invalid_position_field",
                            "cid": cid,
                            "field": field,
                            "value": node[field],
                        })
                    else:
                        max_k = (
                            max(2, header.num_positions)
                            if field == "k"
                            else header.num_positions
                        )
                        min_k = 1 if field == "k" and node.get("op") in (
                            AT_HOUSE_1_BASED,
                            NOT_AT_HOUSE_1_BASED,
                        ) else 0
                        if value < min_k or value > max_k:
                            bounds.append({
                                "kind": "position_out_of_bounds",
                                "cid": cid,
                                "field": field,
                                "value": value,
                                "min": min_k,
                                "max": max_k,
                            })
        if num_positions is not None and int(num_positions) != int(header.num_positions):
            bounds.append({
                "kind": "num_positions_mismatch",
                "expected": int(header.num_positions),
                "got": int(num_positions),
            })
        return {
            "missing_cids": missing,
            "duplicate_cids": duplicate,
            "grounding_issues": grounding,
            "bounds_issues": bounds,
        }

    def sanity_gate(
        self,
        decoded_outputs: Any,
        raw_input: Any,
        grounded_batch: GroundedBatch,
    ) -> GroundingResult:
        header = (
            grounded_batch.metadata.get("header")
            if grounded_batch is not None
            else None
        )
        if not isinstance(header, PuzzleHeader):
            header = self._header(raw_input)
        allow_multi = bool(
            (grounded_batch.metadata.get("allow_multi_per_cid", False)
             if grounded_batch is not None
             else self.allow_multi_per_cid)
        )
        num_positions = None
        if isinstance(decoded_outputs, Mapping) and "num_positions" in decoded_outputs:
            try:
                num_positions = int(decoded_outputs["num_positions"])
            except (TypeError, ValueError):
                num_positions = None
        extracted = self._decode_constraints(decoded_outputs)
        if not isinstance(extracted, list):
            return GroundingResult(
                ok=False,
                errors=(
                    GroundingIssue(
                        kind=ERROR_COVERAGE,
                        message="decoded output has no constraint list",
                        blame_ids=("decoded_outputs",),
                        details={"value_type": type(extracted).__name__},
                    ),
                ),
                blame_ids=("decoded_outputs",),
                metadata={"missing_cids": list(range(1, len(header.clues) + 1))},
            )
        normalized_nodes: List[Dict[str, Any]] = []
        for idx, node in enumerate(extracted):
            if not isinstance(node, Mapping):
                continue
            item = dict(node)
            if "cid" not in item and "source_clue" in item:
                cid = header.cid_for_clue(str(item.get("source_clue")))
                if cid is not None:
                    item["cid"] = int(cid)
            normalized_nodes.append(item)
        info = self.issues_for_constraints(
            header,
            normalized_nodes,
            allow_multi_per_cid=allow_multi,
            num_positions=num_positions,
        )
        errors: List[GroundingIssue] = []
        for issue in info["grounding_issues"]:
            try:
                cid = int(issue.get("cid", -1))
            except (TypeError, ValueError):
                cid = -1
            blame = (f"cid:{cid}",) if cid > 0 else ("decoded_outputs",)
            errors.append(
                GroundingIssue(
                    kind=ERROR_GROUNDING,
                    message=(
                        f"{issue.get('field', 'entity')}={issue.get('entity')!r} "
                        "has no lexical overlap with its source clue"
                    ),
                    blame_ids=blame,
                    details=dict(issue),
                )
            )
        missing = list(info["missing_cids"])
        duplicate = list(info["duplicate_cids"])
        coverage_blame: List[str] = []
        for cid in missing:
            coverage_blame.append(f"cid:{int(cid)}")
            errors.append(
                GroundingIssue(
                    kind=ERROR_COVERAGE,
                    message=f"missing constraint for clue cid {int(cid)}",
                    blame_ids=(f"cid:{int(cid)}",),
                    details={"cid": int(cid), "coverage": "missing"},
                )
            )
        for cid in duplicate:
            coverage_blame.append(f"cid:{int(cid)}")
            errors.append(
                GroundingIssue(
                    kind=ERROR_COVERAGE,
                    message=f"duplicate constraint for clue cid {int(cid)}",
                    blame_ids=(f"cid:{int(cid)}",),
                    details={"cid": int(cid), "coverage": "duplicate"},
                )
            )
        for bound in info["bounds_issues"]:
            cid = bound.get("cid")
            blame = (
                (f"cid:{int(cid)}",)
                if isinstance(cid, int) and cid > 0
                else ("decoded_outputs",)
            )
            errors.append(
                GroundingIssue(
                    kind=ERROR_BOUNDS,
                    message=f"bounds violation: {bound.get('kind')}",
                    blame_ids=blame,
                    details=dict(bound),
                )
            )
        return GroundingResult(
            ok=not errors,
            errors=tuple(errors),
            metadata={
                "missing_cids": missing,
                "duplicate_cids": duplicate,
                "grounding_issues": list(info["grounding_issues"]),
                "ungrounded_cids": sorted({
                    int(i["cid"])
                    for i in info["grounding_issues"]
                    if "cid" in i
                }),
                "bounds_issues": list(info["bounds_issues"]),
                "coverage_complete": not missing and not duplicate,
            },
        )

    # Backwards-compatible alias used by controller repair targeting.
    def suspect_ids(
        self,
        header: PuzzleHeader,
        compact_constraints: Sequence[Mapping[str, Any]],
    ) -> List[int]:
        return suspect_repair_cids(header, compact_constraints)


__all__ = [
    "LogicGrounding",
    "coverage_issues",
    "suspect_repair_cids",
]
