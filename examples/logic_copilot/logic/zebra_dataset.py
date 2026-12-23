"""Deterministic held-out ZebraLogic-style evaluation subset generator.

Produces a small stratified suite across finite-domain grid sizes from 3x3 up
to 5x6 / 6x6.  Every puzzle is generated independently from the sensor
training dataset (different template wording, values, and hashes) and is
verified by the deterministic Z3 compiler to have exactly one solution before
it is admitted to the evaluation set.

Each :class:`Puzzle` carries:

* ``prompt`` — natural-language puzzle for direct/CoT baselines and the
  ``logic_intent`` sensor;
* ``translation_prompt`` — the prompt passed to Constrained JSON decoding
  (identical puzzle with an explicit AST-only instruction);
* ``gold_ast`` — the reference constraint AST (1-indexed positions,
  ``position_base=1``) used only for offline verification / diagnostics, never
  shown to the model;
* ``solution_table`` — unique ground-truth assignment.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .compiler import solve_ast
from .policy import init_db

SCHEMA = "onb.zebra_eval.v1"
DEFAULT_SIZES: Tuple[Tuple[int, int], ...] = (
    (3, 3),
    (4, 4),
    (5, 5),
    (5, 6),
    (6, 6),
)
DEFAULT_PER_SIZE = 2

_CATEGORY_POOLS: Dict[str, Tuple[str, ...]] = {
    "color": ("red", "green", "ivory", "yellow", "blue", "white"),
    "nationality": ("Englishman", "Spaniard", "Ukrainian", "Norwegian", "Japanese", "Brazilian"),
    "drink": ("coffee", "tea", "milk", "orange_juice", "water", "cocoa"),
    "pet": ("dog", "snails", "fox", "horse", "zebra", "parrot"),
    "fruit": ("apple", "banana", "cherry", "grape", "kiwi", "mango"),
    "hobby": ("reading", "chess", "painting", "gardening", "cycling", "cooking"),
    "flower": ("rose", "tulip", "lily", "daisy", "orchid", "violet"),
    "smoke": ("OldGold", "Kools", "Chesterfields", "LuckyStrike", "Parliaments", "Marlboro"),
}

_DISPLAY_CATEGORY = {
    "color": "Color",
    "nationality": "Nationality",
    "drink": "Drink",
    "pet": "Pet",
    "fruit": "Fruit",
    "hobby": "Hobby",
    "flower": "Flower",
    "smoke": "Smoke",
}

# Candidate sizes: (num_positions, num_categories).  Values per category always
# equal num_positions.
QUANTIFIER_FREE_ONLY = True


@dataclass
class Puzzle:
    puzzle_id: str
    num_positions: int
    num_categories: int
    categories: List[Dict[str, Any]]
    constraints: List[Dict[str, Any]]
    prompt: str
    translation_prompt: str
    gold_ast: Dict[str, Any]
    solution_table: List[Dict[str, Any]]
    seed: int
    difficulty: str = "medium"

    @property
    def size_label(self) -> str:
        return f"{self.num_positions}x{self.num_categories}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "puzzle_id": self.puzzle_id,
            "size_label": self.size_label,
            "num_positions": self.num_positions,
            "num_categories": self.num_categories,
            "categories": self.categories,
            "constraints": self.constraints,
            "prompt": self.prompt,
            "translation_prompt": self.translation_prompt,
            "gold_ast": self.gold_ast,
            "solution_table": self.solution_table,
            "seed": self.seed,
            "difficulty": self.difficulty,
        }


@dataclass
class EvalDataset:
    schema: str = SCHEMA
    puzzles: List[Puzzle] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "stats": self.stats(),
            "puzzles": [p.to_dict() for p in self.puzzles],
        }

    def stats(self) -> Dict[str, Any]:
        by_size: Dict[str, int] = {}
        for p in self.puzzles:
            by_size[p.size_label] = by_size.get(p.size_label, 0) + 1
        return {"total": len(self.puzzles), "by_size": by_size}


def _solution_table(assignment: Mapping[str, str]) -> List[Dict[str, Any]]:
    raise NotImplementedError


def _ensure_unique(
    n_positions: int,
    category_names: Sequence[str],
    cat_values: Mapping[str, Sequence[str]],
    position_base: int,
    constraints: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    ast = {
        "num_positions": n_positions,
        "position_base": position_base,
        "categories": [
            {"name": name, "values": list(cat_values[name])}
            for name in category_names
        ],
        "constraints": list(constraints),
    }
    conn = init_db(":memory:")
    try:
        return solve_ast(ast, connection=conn)
    finally:
        conn.close()


def _clue_ast(
    *,
    op: str,
    clue: str,
    category_a: str,
    value_a: str,
    category_b: Optional[str] = None,
    value_b: Optional[str] = None,
    position: Optional[int] = None,
    distance: Optional[int] = None,
) -> Dict[str, Any]:
    # source_clue is intentionally inserted first (grounding field for 1.5B).
    node: Dict[str, Any] = {"source_clue": clue, "op": op, "category_a": category_a, "value_a": value_a}
    if category_b is not None:
        node["category_b"] = category_b
        node["value_b"] = value_b
    if position is not None:
        node["position"] = position
    if distance is not None:
        node["distance"] = distance
    return node


def generate_puzzle(
    *,
    num_positions: int,
    num_categories: int,
    seed: int,
    puzzle_id: str,
    category_names: Optional[Sequence[str]] = None,
) -> Puzzle:
    """Generate one unique-solution ZebraLogic-style puzzle with 1-indexed clues."""
    rng = random.Random(seed)
    names = list(category_names or list(_CATEGORY_POOLS.keys())[:num_categories])
    if len(names) < num_categories:
        raise ValueError("not enough category pools")
    names = names[:num_categories]
    categories: List[Dict[str, Any]] = []
    truth: Dict[str, List[str]] = {}
    for name in names:
        pool = list(_CATEGORY_POOLS[name])
        if len(pool) < num_positions:
            raise ValueError(f"category pool {name!r} too small for n={num_positions}")
        values = pool[:num_positions]
        rng.shuffle(values)
        categories.append({"name": name, "values": values})
        truth[name] = values

    pos_of = {
        name: {value: pos for pos, value in enumerate(truth[name])}
        for name in names
    }

    def label(name: str) -> str:
        return _DISPLAY_CATEGORY.get(name, name.capitalize())

    candidates: List[Dict[str, Any]] = []
    seen_nodes: set[Tuple[Any, ...]] = set()

    def add(op: str, clue: str, **kw: Any) -> None:
        node = _clue_ast(op=op, clue=clue, **kw)
        key = (
            node["op"], node["category_a"], node["value_a"],
            node.get("category_b"), node.get("value_b"),
            node.get("position"), node.get("distance"),
        )
        if key in seen_nodes:
            return
        seen_nodes.add(key)
        candidates.append(node)

    # Position anchors (1-indexed): one or two per category depending on size.
    for ci, name in enumerate(names):
        positions = list(range(num_positions))
        if len(positions) > 1:
            # choose deterministic anchor positions (not every value)
            chosen = positions[:: max(2, num_positions // 2)]
        else:
            chosen = positions
        if ci % 2 == 1 and len(chosen) > 1:
            chosen = chosen[:1]
        for p in chosen:
            val = truth[name][p]
            add(
                "pos_eq",
                f"The {val} {label(name).lower()} is in position {p + 1}.",
                category_a=name, value_a=val, position=p + 1,
            )

    # Cross-category same-position ("with"), adjacency, left/right, distance, neq.
    for i, ca in enumerate(names):
        for cb in names[i + 1:]:
            for p in range(num_positions):
                va, vb = truth[ca][p], truth[cb][p]
                add(
                    "eq",
                    f"The {va} {label(ca).lower()} is with the {vb} {label(cb).lower()}.",
                    category_a=ca, value_a=va, category_b=cb, value_b=vb,
                )
            for p in range(num_positions - 1):
                va, vb = truth[ca][p], truth[cb][p + 1]
                add(
                    "adjacent",
                    f"The {va} {label(ca).lower()} is next to the {vb} {label(cb).lower()}.",
                    category_a=ca, value_a=va, category_b=cb, value_b=vb,
                )
                add(
                    "immediately_left_of",
                    f"The {va} {label(ca).lower()} is immediately to the left of the {vb} {label(cb).lower()}.",
                    category_a=ca, value_a=va, category_b=cb, value_b=vb,
                )
                vright, vleft = truth[ca][p + 1], truth[cb][p]
                add(
                    "immediately_right_of",
                    f"The {vright} {label(ca).lower()} is immediately to the right of the {vleft} {label(cb).lower()}.",
                    category_a=ca, value_a=vright, category_b=cb, value_b=vleft,
                )
            for pa in range(num_positions):
                for pb in range(num_positions):
                    if pa == pb:
                        continue
                    va, vb = truth[ca][pa], truth[cb][pb]
                    if pa < pb:
                        add(
                            "left_of",
                            f"The {va} {label(ca).lower()} is somewhere to the left of the {vb} {label(cb).lower()}.",
                            category_a=ca, value_a=va, category_b=cb, value_b=vb,
                        )
                    else:
                        add(
                            "right_of",
                            f"The {va} {label(ca).lower()} is somewhere to the right of the {vb} {label(cb).lower()}.",
                            category_a=ca, value_a=va, category_b=cb, value_b=vb,
                        )
                    dist = abs(pa - pb)
                    if dist >= 2:
                        add(
                            "distance_eq",
                            f"The {va} {label(ca).lower()} is exactly {dist} positions away from the {vb} {label(cb).lower()}.",
                            category_a=ca, value_a=va, category_b=cb, value_b=vb,
                            distance=dist,
                        )

    # A few true neq clues (different categories, different positions).
    for i, ca in enumerate(names):
        for cb in names[i + 1:]:
            for _ in range(min(4, num_positions)):
                pa = rng.randrange(num_positions)
                pb = rng.randrange(num_positions)
                if pa == pb:
                    pb = (pb + 1) % num_positions
                va, vb = truth[ca][pa], truth[cb][pb]
                add(
                    "neq",
                    f"The {va} {label(ca).lower()} is not with the {vb} {label(cb).lower()}.",
                    category_a=ca, value_a=va, category_b=cb, value_b=vb,
                )

    rng.shuffle(candidates)
    # Prefer a diverse set: start with a small shuffled core, then add until
    # the Z3 solver reports a unique solution.  We bias against copying the
    # entire truth through pos_eq clues by retaining only a few pos_eq clues.
    pos_eq_seen = 0
    ordered: List[Dict[str, Any]] = []
    for node in candidates:
        if node["op"] == "pos_eq":
            pos_eq_seen += 1
            if pos_eq_seen > max(2, num_positions // 2):
                continue
        ordered.append(node)

    selected: List[Dict[str, Any]] = []
    result: Optional[Dict[str, Any]] = None
    batch = 3 if num_positions <= 4 else 4
    idx = 0
    while idx < len(ordered):
        selected.extend(ordered[idx:idx + batch])
        idx += batch
        result = _ensure_unique(num_positions, names, truth, 1, selected)
        if result["status"] == "unique_sat":
            break
    if result is None or result["status"] != "unique_sat":
        raise RuntimeError(
            f"failed to construct unique puzzle {puzzle_id}: {result and result.get('status')}"
        )

    # Prune redundant clues while preserving uniqueness (deterministic order).
    kept_indices = list(range(len(selected)))
    for i in range(len(selected)):
        trial_indices = [j for j in kept_indices if j != i]
        trial = [selected[j] for j in trial_indices]
        trial_res = _ensure_unique(num_positions, names, truth, 1, trial)
        if trial_res["status"] == "unique_sat":
            kept_indices = trial_indices
    selected = [selected[j] for j in kept_indices]
    final = _ensure_unique(num_positions, names, truth, 1, selected)
    if final["status"] != "unique_sat":
        raise RuntimeError(f"pruned puzzle {puzzle_id} lost uniqueness")

    # Sanity check: ground truth matches Z3 solution table.
    expected_table = []
    for p in range(num_positions):
        row = {"position": p}
        for name in names:
            row[name] = truth[name][p]
        expected_table.append(row)
    if final["solution_table"] != expected_table:
        raise RuntimeError(f"puzzle {puzzle_id}: Z3 table disagrees with truth")

    gold_ast = {
        "num_positions": num_positions,
        "position_base": 1,
        "categories": [
            {"name": name, "values": list(truth[name])}
            for name in names
        ],
        "constraints": selected,
    }
    prompt = _render_prompt(num_positions, names, truth, selected)
    translation_prompt = (
        prompt
        + "\n\nConvert this puzzle into the ONB Logic AST JSON.\n"
        + "Rules:\n"
        + "- Put source_clue FIRST in every constraint object and copy the exact clue sentence from a numbered clue above.\n"
        + "- category_a/category_b must be exact category names from the categories list; "
        + "value_a/value_b must be values listed under that same category.\n"
        + "- Operators: eq = same position (with); neq = different positions (not with); "
        + "pos_eq/pos_neq = fixed position with position_base=1; adjacent = next to (distance 1 either direction); "
        + "left_of = somewhere to the left; right_of = somewhere to the right; "
        + "immediately_left_of = directly to the left (b is one position right of a); "
        + "immediately_right_of = directly to the right (a is one position right of b); "
        + "distance_eq = exactly k positions away with distance=k.\n"
        + "- Emit exactly one constraint per numbered clue; keep the operator that matches the clue wording.\n"
        + "Unrelated format example: {\"source_clue\": \"The red color is next to the dog pet.\", "
        + "\"op\": \"adjacent\", \"category_a\": \"Color\", \"value_a\": \"red\", "
        + "\"category_b\": \"Pet\", \"value_b\": \"dog\"}.\n"
        + "Output JSON only."
    )
    return Puzzle(
        puzzle_id=puzzle_id,
        num_positions=num_positions,
        num_categories=num_categories,
        categories=gold_ast["categories"],
        constraints=selected,
        prompt=prompt,
        translation_prompt=translation_prompt,
        gold_ast=gold_ast,
        solution_table=final["solution_table"],
        seed=seed,
        difficulty="small" if num_positions <= 4 else "large",
    )


def _render_prompt(
    num_positions: int,
    names: Sequence[str],
    truth: Mapping[str, Sequence[str]],
    constraints: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        f"ZebraLogic puzzle with {num_positions} positions numbered 1 to {num_positions}.",
        f"There are {len(names)} categories. Every category uses each of its {num_positions} values exactly once:",
    ]
    for name in names:
        display = _DISPLAY_CATEGORY.get(name, name.capitalize())
        lines.append(f"- {display}: {', '.join(truth[name])}")
    lines.append("Clues:")
    for i, node in enumerate(constraints, 1):
        lines.append(f"{i}. {node['source_clue']}")
    lines.append(
        "Find the unique assignment and return the value for every category at each position."
    )
    return "\n".join(lines)


def generate_eval_dataset(
    *,
    sizes: Sequence[Tuple[int, int]] = DEFAULT_SIZES,
    per_size: int = DEFAULT_PER_SIZE,
    base_seed: int = 20261226,
    validate: bool = True,
) -> EvalDataset:
    puzzles: List[Puzzle] = []
    seen_prompts: set[str] = set()
    for si, (n_pos, n_cat) in enumerate(sizes):
        for k in range(int(per_size)):
            seed = int(base_seed) + si * 1000 + k * 37
            ident = f"zebra_{n_pos}x{n_cat}_{k:02d}"
            puzzle = generate_puzzle(
                num_positions=int(n_pos),
                num_categories=int(n_cat),
                seed=seed,
                puzzle_id=ident,
            )
            if puzzle.prompt in seen_prompts:
                puzzle = generate_puzzle(
                    num_positions=int(n_pos),
                    num_categories=int(n_cat),
                    seed=seed + 1,
                    puzzle_id=ident,
                )
            seen_prompts.add(puzzle.prompt)
            puzzles.append(puzzle)
    ds = EvalDataset(puzzles=puzzles)
    if validate:
        report = validate_eval_dataset(ds)
        if not report["ok"]:
            raise RuntimeError(f"invalid eval dataset: {report['errors']}")
    return ds


def validate_eval_dataset(ds: EvalDataset) -> Dict[str, Any]:
    errors: List[str] = []
    if not ds.puzzles:
        errors.append("eval dataset is empty")
    seen: set[str] = set()
    for p in ds.puzzles:
        if p.prompt in seen:
            errors.append(f"duplicate prompt in {p.puzzle_id}")
        seen.add(p.prompt)
        result = _ensure_unique(
            p.num_positions,
            [c["name"] for c in p.categories],
            {c["name"]: c["values"] for c in p.categories},
            1,
            p.constraints,
        )
        if result["status"] != "unique_sat":
            errors.append(f"{p.puzzle_id}: expected unique_sat, got {result['status']}")
        elif result["solution_table"] != p.solution_table:
            errors.append(f"{p.puzzle_id}: solution table mismatch")
    return {"ok": len(errors) == 0, "errors": errors, "stats": ds.stats()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    parser.add_argument("--per-size", type=int, default=DEFAULT_PER_SIZE)
    args = parser.parse_args(argv)
    ds = generate_eval_dataset(per_size=args.per_size)
    report = validate_eval_dataset(ds)
    if args.out:
        Path(args.out).write_text(json.dumps(ds.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
