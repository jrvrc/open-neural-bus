"""Deterministic procedural synthetic single-clue CSP dataset (zero leakage).

Generates 4,000-6,000 single-clue translation examples across 2x2 .. 6x6 grids
plus ~500 targeted per-clue repair examples.  All category pools and entity
values are disjoint from the held-out ``zebra_dataset`` / ZebraLogic-style
evaluation pools, and validation asserts programmatically that zero synthetic
clue strings, entity value pools, or puzzle entity-sets overlap the evaluation
reference.

Each example uses the exact same prompt builders as inference
(:func:`translation.build_single_clue_prompt` and
:func:`translation.build_single_clue_repair_prompt`) so synthetic LoRA training
and inference are prompt- and layer-parity matched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import translation
from .translation import (
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    AT_HOUSE_1_BASED,
    BINARY_TRANSLATION_OPS,
    DISTANCE_EQ,
    DISTANCE_TRANSLATION_OPS,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
    NOT_AT_HOUSE_1_BASED,
    NOT_SAME_ENTITY,
    POSITION_TRANSLATION_OPS,
    SAME_ENTITY,
    TRANSLATION_OPS,
    CategorySpec,
    PuzzleHeader,
)

SYNTH_SCHEMA = "onb.logic_synth.v1"
DEFAULT_SEED = 20261227
DEFAULT_TRAIN_SINGLE = 4000
DEFAULT_VAL_SINGLE = 500
DEFAULT_REPAIR_TOTAL = 500
DEFAULT_REPAIR_VAL = 50

# Completely disjoint from zebra_dataset._CATEGORY_POOLS (ZebraLogic-style eval)
# and globally unique across categories so entity_mode() == "value" matches
# the held-out evaluation prompt shape.
_CATEGORY_POOLS: Dict[str, Tuple[str, ...]] = {
    "person": ("Alice", "Bruno", "Celine", "Darius", "Elena", "Farid", "Greta", "Hector"),
    "color": ("amber", "teal", "crimson", "silver", "emerald", "coral"),
    "drink": ("espresso", "matcha", "cider", "lemonade", "smoothie", "broth"),
    "pet": ("turtle", "rabbit", "hamster", "ferret", "iguana", "canary"),
    "job": ("baker", "pilot", "tailor", "chemist", "farmer", "cashier"),
    "hobby": ("origami", "juggling", "knitting", "rowing", "archery", "pottery"),
    "nationality": ("Canadian", "Kenyan", "Swedish", "Polish", "Greek", "Thai"),
    "flower": ("cactus", "fern", "jasmine", "peony", "marigold", "clover"),
    "fruit": ("apricot", "fig", "guava", "lychee", "melon", "papaya"),
    "brand": ("Acme", "Nimbus", "Vertex", "Zephyr", "Lumen", "Kestrel"),
}

_DISPLAY = {
    "person": "Person",
    "color": "Color",
    "drink": "Drink",
    "pet": "Pet",
    "job": "Job",
    "hobby": "Hobby",
    "nationality": "Nationality",
    "flower": "Flower",
    "fruit": "Fruit",
    "brand": "Brand",
}

# Weighted operational coverage over a 40-slot cycle (loaded toward the v2/v3
# failure modes: distance_eq, adjacent, same/not_same, immediate L/R).
_OP_CYCLE: Tuple[str, ...] = (
    (DISTANCE_EQ,) * 7
    + (ADJACENT,) * 5
    + (SAME_ENTITY,) * 6
    + (NOT_SAME_ENTITY,) * 4
    + (IMMEDIATELY_LEFT_OF,) * 4
    + (IMMEDIATELY_RIGHT_OF,) * 4
    + (ANYWHERE_LEFT_OF,) * 3
    + (ANYWHERE_RIGHT_OF,) * 3
    + (AT_HOUSE_1_BASED,) * 2
    + (NOT_AT_HOUSE_1_BASED,) * 2
)


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _hash(text: Any) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _ent(cat_key: str, label: str, value: str) -> str:
    if cat_key == "person":
        return value
    return f"the {value} {label.lower()}"


@dataclass
class SynthDataset:
    examples: List[Dict[str, Any]] = field(default_factory=list)
    seed: int = DEFAULT_SEED
    stats: Dict[str, Any] = field(default_factory=dict)

    def by_split(self, split: str) -> List[Dict[str, Any]]:
        return [ex for ex in self.examples if ex.get("split") == split]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SYNTH_SCHEMA,
            "seed": int(self.seed),
            "stats": dict(self.stats),
            "examples": self.examples,
        }


def _make_puzzle(rng: random.Random, *, n_pos: int, n_cat: int) -> Dict[str, Any]:
    keys = rng.sample(list(_CATEGORY_POOLS), n_cat)
    cats: List[Dict[str, Any]] = []
    at_pos: Dict[str, List[str]] = {}
    pos_of: Dict[str, Dict[str, int]] = {}
    for key in keys:
        pool = list(_CATEGORY_POOLS[key])
        values = rng.sample(pool, n_pos)
        rng.shuffle(values)
        at_pos[key] = list(values)
        pos_of[key] = {v: i for i, v in enumerate(values)}
        header_values = list(values)
        rng.shuffle(header_values)
        cats.append({
            "key": key,
            "label": _DISPLAY[key],
            "values": header_values,
        })
    return {"cats": cats, "at_pos": at_pos, "pos_of": pos_of, "n_pos": n_pos}


def _pick_pair(rng: random.Random, puzzle: Dict[str, Any], op: str) -> Dict[str, Any]:
    """Select two values (and k when needed) that satisfy ``op`` in truth."""
    cats = puzzle["cats"]
    n = int(puzzle["n_pos"])
    at_pos = puzzle["at_pos"]
    pos_of = puzzle["pos_of"]
    c1, c2 = rng.sample(cats, 2)
    k1, k2 = c1["key"], c2["key"]
    if op == SAME_ENTITY:
        p = rng.randrange(n)
        return {"ca": c1, "cb": c2, "va": at_pos[k1][p], "vb": at_pos[k2][p]}
    if op == NOT_SAME_ENTITY:
        pa = rng.randrange(n)
        pb = rng.choice([p for p in range(n) if p != pa])
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pa], "vb": at_pos[k2][pb]}
    if op == ADJACENT:
        p = rng.randrange(n - 1)
        if rng.random() < 0.5:
            return {"ca": c1, "cb": c2, "va": at_pos[k1][p], "vb": at_pos[k2][p + 1]}
        return {"ca": c1, "cb": c2, "va": at_pos[k1][p + 1], "vb": at_pos[k2][p]}
    if op == ANYWHERE_LEFT_OF:
        pa, pb = sorted(rng.sample(range(n), 2))
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pa], "vb": at_pos[k2][pb]}
    if op == ANYWHERE_RIGHT_OF:
        pb, pa = sorted(rng.sample(range(n), 2))
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pa], "vb": at_pos[k2][pb]}
    if op == IMMEDIATELY_LEFT_OF:
        pa = rng.randrange(n - 1)
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pa], "vb": at_pos[k2][pa + 1]}
    if op == IMMEDIATELY_RIGHT_OF:
        pb = rng.randrange(n - 1)
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pb + 1], "vb": at_pos[k2][pb]}
    if op == DISTANCE_EQ:
        k = rng.randint(2, n - 1)
        pa = rng.randrange(0, n - k)
        pb = pa + k
        if rng.random() < 0.5:
            return {"ca": c1, "cb": c2, "va": at_pos[k1][pa], "vb": at_pos[k2][pb], "k": k}
        return {"ca": c1, "cb": c2, "va": at_pos[k1][pb], "vb": at_pos[k2][pa], "k": k}
    if op == AT_HOUSE_1_BASED:
        p = rng.randrange(n)
        return {"ca": c1, "cb": c2, "va": at_pos[k1][p], "vb": at_pos[k2][p], "k": p + 1}
    if op == NOT_AT_HOUSE_1_BASED:
        p = rng.randrange(n)
        k = rng.choice([cand for cand in range(1, n + 1) if cand != p + 1])
        return {"ca": c1, "cb": c2, "va": at_pos[k1][p], "vb": at_pos[k2][p], "k": k}
    raise ValueError(f"unsupported synthetic op {op!r}")


def _render_clue(
    rng: random.Random,
    op: str,
    pick: Dict[str, Any],
    puzzle: Dict[str, Any],
) -> Tuple[str, str, Optional[str], Optional[int], str]:
    """Return ``(clue, a, b_or_None, k_or_None, template_id)``."""
    ca, cb = pick["ca"], pick["cb"]
    va, vb = str(pick["va"]), str(pick["vb"])
    la, lb = ca["label"], cb["label"]
    ka, kb = ca["key"], cb["key"]
    A = _cap(_ent(ka, la, va))
    B = _ent(kb, lb, vb)
    n = int(puzzle["n_pos"])
    k = pick.get("k")
    if op == SAME_ENTITY:
        # Natural category-specific phrasings first, then generic templates.
        variants: List[Tuple[str, str, Optional[str], str]] = []
        if ka == "drink" and kb == "person":
            variants.append((f"The {va} drinker is {vb}.", va, vb, "same_drinker_is_person"))
        if ka == "person" and kb == "drink":
            variants.append((f"{va} drinks {vb}.", va, vb, "same_person_drinks"))
        if ka == "color" and kb == "drink":
            variants.append((f"The person in the {va} house drinks {vb}.", va, vb, "same_color_drinks"))
        if ka == "drink" and kb == "color":
            variants.append((f"The person in the {vb} house drinks {va}.", va, vb, "same_drinker_color"))
        variants.extend([
            (f"{A} is with {B}.", va, vb, "same_is_with"),
            (f"{A} and {B} share the same house.", va, vb, "same_share_house"),
            (f"{A} lives in the same house as {B}.", va, vb, "same_same_as"),
            (f"{A} and {B} are in the same position.", va, vb, "same_same_position"),
        ])
        clue, a, b, tid = rng.choice(variants)
        return clue, a, b, None, tid
    if op == NOT_SAME_ENTITY:
        variants = []
        if ka == "drink" and kb == "person":
            variants.append((f"The {va} drinker is not {vb}.", va, vb, "not_same_drinker_not_person"))
        if ka == "person" and kb == "drink":
            variants.append((f"{va} does not drink {vb}.", va, vb, "not_same_person_no_drink"))
        if ka == "color" and kb == "drink":
            variants.append((f"The person in the {va} house does not drink {vb}.", va, vb, "not_same_color_no_drink"))
        variants.extend([
            (f"{A} is not with {B}.", va, vb, "not_same_is_not_with"),
            (f"{A} and {B} are not in the same house.", va, vb, "not_same_not_same_house"),
            (f"{A} does not share a house with {B}.", va, vb, "not_same_does_not_share"),
            (f"{A} and {B} are in different positions.", va, vb, "not_same_different_position"),
        ])
        clue, a, b, tid = rng.choice(variants)
        return clue, a, b, None, tid
    if op == ADJACENT:
        templates = [
            ("{A} is next to {B}.", "adj_is_next_to"),
            ("{A} lives next to {B}.", "adj_lives_next_to"),
            ("{A} and {B} are next to each other.", "adj_each_other"),
            ("{A} is adjacent to {B}.", "adj_is_adjacent"),
            ("{A} lives next door to {B}.", "adj_next_door"),
            ("{A} sits beside {B}.", "adj_beside"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op in (ANYWHERE_LEFT_OF, ANYWHERE_RIGHT_OF):
        side = "left" if op == ANYWHERE_LEFT_OF else "right"
        opname = "anywhere_left_of" if op == ANYWHERE_LEFT_OF else "anywhere_right_of"
        templates = [
            ("{A} is somewhere to the %s of {B}." % side, f"any_{side}_somewhere"),
            ("{A} is to the %s of {B}." % side, f"any_{side}_is_to"),
            ("{A} sits somewhere %s of {B}." % side, f"any_{side}_sits"),
            ("{A} is positioned to the %s of {B}." % side, f"any_{side}_positioned"),
            ("To the %s of {B} is {A}." % side, f"any_{side}_fronted"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op in (IMMEDIATELY_LEFT_OF, IMMEDIATELY_RIGHT_OF):
        side = "left" if op == IMMEDIATELY_LEFT_OF else "right"
        templates = [
            ("{A} is immediately to the %s of {B}." % side, f"imm_{side}_immediately"),
            ("{A} is directly to the %s of {B}." % side, f"imm_{side}_directly"),
            ("{A} sits directly to the %s of {B}." % side, f"imm_{side}_sits"),
            ("Immediately to the %s of {B} is {A}." % side, f"imm_{side}_fronted"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op == DISTANCE_EQ:
        assert k is not None
        m = int(k) - 1
        house_word = "house" if m == 1 else "houses"
        between_verb = "is" if m == 1 else "are"
        templates = [
            ("{A} is exactly %d positions away from {B}." % k, "dist_exact_away"),
            ("{A} and {B} are %d positions apart." % k, "dist_positions_apart"),
            (
                "There %s %d %s between {A} and {B}." % (between_verb, m, house_word),
                "dist_between_houses",
            ),
            (
                "{A} and {B} are separated by %d %s." % (m, house_word),
                "dist_separated_by",
            ),
            ("The distance between {A} and {B} is exactly %d positions." % k, "dist_distance_is"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, int(k), tid
    if op == AT_HOUSE_1_BASED:
        assert k is not None
        templates = [
            ("{A} is in position %d." % k, "at_position"),
            ("{A} lives in house %d." % k, "at_lives_house"),
            ("{A} is in the %s house." % _ordinal(k), "at_ordinal"),
        ]
        if k == 1:
            templates.append(("{A} is in the first house.", "at_first"))
        if k == n:
            templates.append(("{A} is in the last house.", "at_last"))
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A), va, None, int(k), tid
    if op == NOT_AT_HOUSE_1_BASED:
        assert k is not None
        templates = [
            ("{A} is not in position %d." % k, "not_at_position"),
            ("{A} does not live in house %d." % k, "not_at_no_house"),
            ("{A} is not in the %s house." % _ordinal(k), "not_at_ordinal"),
            ("{A} does not live in the %s house." % _ordinal(k), "not_at_no_ordinal"),
        ]
        if k == 1:
            templates.append(("{A} is not in the first house.", "not_at_first"))
        if k == n:
            templates.append(("{A} is not in the last house.", "not_at_last"))
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A), va, None, int(k), tid
    raise ValueError(f"unsupported synthetic op {op!r}")


def _target_json(op: str, a: str, b: Optional[str], k: Optional[int]) -> str:
    node: Dict[str, Any] = {"op": op, "a": a}
    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        node["b"] = b
    if op in POSITION_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        node["k"] = int(k)
    return json.dumps({"constraints": [node]}, separators=(",", ":"))


def _random_failed_constraint(
    rng: random.Random, puzzle: Dict[str, Any], correct_op: str
) -> Dict[str, Any]:
    op = rng.choice([o for o in TRANSLATION_OPS if o != correct_op])
    cats = puzzle["cats"]
    n = int(puzzle["n_pos"])
    c1, c2 = rng.sample(cats, 2)
    a = rng.choice(c1["values"])
    node: Dict[str, Any] = {"op": op, "a": a}
    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        node["b"] = rng.choice(c2["values"])
    if op in POSITION_TRANSLATION_OPS:
        node["k"] = rng.randint(1, n)
    elif op in DISTANCE_TRANSLATION_OPS:
        node["k"] = rng.randint(1, max(1, n - 1))
    return node


def _header_for(puzzle: Dict[str, Any], clue: str) -> PuzzleHeader:
    return PuzzleHeader(
        num_positions=int(puzzle["n_pos"]),
        position_base=1,
        categories=tuple(
            CategorySpec(
                name=cat["key"],
                display_name=cat["label"],
                values=tuple(cat["values"]),
            )
            for cat in puzzle["cats"]
        ),
        clues=(clue,),
        raw_prompt="",
        source="synthetic",
    )


def _gen_one(
    rng: random.Random,
    *,
    idx: int,
    split: str,
    kind: str,
    op: str,
) -> Dict[str, Any]:
    if op == DISTANCE_EQ:
        n_pos = rng.choice([3, 4, 5, 6])
    else:
        n_pos = rng.choices([2, 3, 4, 5, 6], weights=[1, 2, 3, 3, 2], k=1)[0]
    n_cat = rng.choices([2, 3, 4, 5, 6], weights=[1, 2, 3, 3, 2], k=1)[0]
    puzzle = _make_puzzle(rng, n_pos=n_pos, n_cat=n_cat)
    pick = _pick_pair(rng, puzzle, op)
    clue, a, b, k, template_id = _render_clue(rng, op, pick, puzzle)
    header = _header_for(puzzle, clue)
    target = _target_json(op, a, b, k)
    if kind == "translate":
        prompt = translation.build_single_clue_prompt(header, 1)
        target_obj = json.loads(target)
    else:
        failed = _random_failed_constraint(rng, puzzle, op)
        failed_op = str(failed["op"])
        prompt = translation.build_single_clue_repair_prompt(
            header,
            1,
            [failed],
            failed_attempts=[{
                "hop": 1,
                "cid": 1,
                "patch_constraints": [failed],
                "status": "unsat",
            }],
            banned_ops=[failed_op],
        )
        target_obj = {
            "constraints": [
                {
                    kk: vv for kk, vv in json.loads(target)["constraints"][0].items()
                }
            ]
        }
        target = json.dumps(target_obj, separators=(",", ":"))
        template_id = f"repair_{template_id}"
    entity_values = sorted(
        str(v) for cat in puzzle["cats"] for v in cat["values"]
    )
    return {
        "example_id": f"synth_{kind}_{split}_{idx:05d}",
        "split": split,
        "kind": kind,
        "prompt": prompt,
        "target": target,
        "target_obj": target_obj,
        "metadata": {
            "kind": kind,
            "op": op,
            "clue_text": clue,
            "template_id": template_id,
            "size": f"{n_pos}x{n_cat}",
            "num_positions": n_pos,
            "num_categories": n_cat,
            "num_entities": len(entity_values),
            "entity_values": entity_values,
            "header_spec": {
                "num_positions": n_pos,
                "categories": [
                    {
                        "name": cat["key"],
                        "display_name": cat["label"],
                        "values": list(cat["values"]),
                    }
                    for cat in puzzle["cats"]
                ],
            },
        },
    }


def _is_disjoint_pool_value(value: str, forbidden_values: set[str]) -> bool:
    return _norm(value) not in forbidden_values


@lru_cache(maxsize=1)
def _forbidden_reference() -> Dict[str, Any]:
    """Held-out ZebraLogic-style eval clues, entity sets, and pool values."""
    from . import zebra_dataset

    eval_set = zebra_dataset.generate_eval_dataset(
        sizes=zebra_dataset.DEFAULT_SIZES, per_size=1, validate=False
    )
    clue_hashes: set[str] = set()
    entity_sets: set[frozenset[str]] = set()
    prompt_hashes: set[str] = set()
    for puzzle in eval_set.puzzles:
        for constraint in puzzle.constraints:
            clue_hashes.add(_hash(constraint["source_clue"]))
        entity_sets.add(frozenset(
            str(v) for cat in puzzle.categories for v in cat["values"]
        ))
        prompt_hashes.add(_hash(puzzle.prompt))
    pool_values: set[str] = set()
    for pool in zebra_dataset._CATEGORY_POOLS.values():
        pool_values.update(_norm(v) for v in pool)
    for puzzle in eval_set.puzzles:
        for cat in puzzle.categories:
            pool_values.update(_norm(v) for v in cat["values"])
    return {
        "clue_hashes": clue_hashes,
        "entity_sets": entity_sets,
        "prompt_hashes": prompt_hashes,
        "pool_values": pool_values,
        "puzzle_count": len(eval_set.puzzles),
    }


def validate_zero_leakage(dataset: SynthDataset | Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Programmatically assert zero clue/entity/pool overlap with eval."""
    examples = (
        dataset.examples if isinstance(dataset, SynthDataset) else list(dataset)
    )
    ref = _forbidden_reference()
    synthetic_values: set[str] = set()
    synthetic_clue_hashes: set[str] = set()
    synthetic_entity_sets: set[frozenset[str]] = set()
    synthetic_prompt_hashes: set[str] = set()
    for ex in examples:
        meta = ex.get("metadata") or {}
        clue = str(meta.get("clue_text", ""))
        if clue:
            synthetic_clue_hashes.add(_hash(clue))
        vals = [str(v) for v in meta.get("entity_values", [])]
        synthetic_values.update(_norm(v) for v in vals)
        if vals:
            synthetic_entity_sets.add(frozenset(vals))
        synthetic_prompt_hashes.add(_hash(ex.get("prompt", "")))
    value_overlap = sorted(synthetic_values & ref["pool_values"])
    clue_overlap = sorted(synthetic_clue_hashes & ref["clue_hashes"])
    entity_set_overlap = sorted(
        ["|".join(sorted(s)) for s in (synthetic_entity_sets & ref["entity_sets"])]
    )
    prompt_overlap = sorted(synthetic_prompt_hashes & ref["prompt_hashes"])
    # Explicit pool-level disjointness (regardless of row counts).
    synth_pools = {_norm(v) for pool in _CATEGORY_POOLS.values() for v in pool}
    pool_overlap = sorted(synth_pools & ref["pool_values"])
    ok = not (value_overlap or clue_overlap or entity_set_overlap or prompt_overlap or pool_overlap)
    report = {
        "ok": bool(ok),
        "eval_reference_puzzles": int(ref["puzzle_count"]),
        "synthetic_examples": len(examples),
        "synthetic_values": len(synthetic_values),
        "synthetic_clue_hashes": len(synthetic_clue_hashes),
        "value_overlap_count": len(value_overlap),
        "clue_overlap_count": len(clue_overlap),
        "entity_set_overlap_count": len(entity_set_overlap),
        "prompt_overlap_count": len(prompt_overlap),
        "pool_overlap_count": len(pool_overlap),
    }
    if not ok:
        raise ValueError(f"synthetic dataset leaked held-out reference: {report}")
    return report


def generate_synthetic_dataset(
    *,
    train_single: int = DEFAULT_TRAIN_SINGLE,
    val_single: int = DEFAULT_VAL_SINGLE,
    repair_total: int = DEFAULT_REPAIR_TOTAL,
    repair_val: int = DEFAULT_REPAIR_VAL,
    seed: int = DEFAULT_SEED,
    validate: bool = True,
) -> SynthDataset:
    """Generate deterministic train/val single-clue + repair examples."""
    total_single = int(train_single) + int(val_single)
    if total_single < 4000 or total_single > 6000:
        raise ValueError(
            f"single-clue total {total_single} must be within 4000..6000"
        )
    rng = random.Random(int(seed))
    examples: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_clues: set[str] = set()

    def _add_until(count: int, split: str, kind: str, start_idx: int) -> int:
        idx = start_idx
        added = 0
        attempts = 0
        while added < count:
            attempts += 1
            if attempts > count * 50:
                raise RuntimeError("could not generate unique synthetic prompts")
            op = _OP_CYCLE[len(examples) % len(_OP_CYCLE)]
            ex = _gen_one(rng, idx=idx, split=split, kind=kind, op=op)
            ph = _hash(ex["prompt"])
            ch = _hash(ex["metadata"]["clue_text"])
            if ph in seen_prompts or ch in seen_clues:
                idx += 1
                continue
            seen_prompts.add(ph)
            seen_clues.add(ch)
            examples.append(ex)
            idx += 1
            added += 1
        return idx

    next_idx = 0
    next_idx = _add_until(int(train_single), "train", "translate", next_idx)
    next_idx = _add_until(int(val_single), "val", "translate", next_idx)
    repair_val_n = min(int(repair_val), int(repair_total))
    repair_train_n = max(0, int(repair_total) - repair_val_n)
    next_idx = _add_until(repair_train_n, "train", "repair", next_idx)
    next_idx = _add_until(repair_val_n, "val", "repair", next_idx)

    op_counts: Dict[str, int] = {}
    size_counts: Dict[str, int] = {}
    for ex in examples:
        op = str(ex["metadata"]["op"])
        op_counts[op] = op_counts.get(op, 0) + 1
        size = str(ex["metadata"]["size"])
        size_counts[size] = size_counts.get(size, 0) + 1
    stats = {
        "total": len(examples),
        "train": sum(1 for ex in examples if ex["split"] == "train"),
        "val": sum(1 for ex in examples if ex["split"] == "val"),
        "single_clue": sum(1 for ex in examples if ex["kind"] == "translate"),
        "repair": sum(1 for ex in examples if ex["kind"] == "repair"),
        "train_single": int(train_single),
        "val_single": int(val_single),
        "repair_total": int(repair_total),
        "op_counts": dict(sorted(op_counts.items())),
        "size_counts": dict(sorted(size_counts.items())),
        "seed": int(seed),
        "generator": "examples/logic_copilot/logic/synth_dataset.py",
        "zero_leakage": None,
    }
    ds = SynthDataset(examples=examples, seed=int(seed), stats=stats)
    if validate:
        report = validate_zero_leakage(ds)
        ds.stats["zero_leakage"] = report
    return ds


def dataset_to_dict(dataset: SynthDataset) -> Dict[str, Any]:
    return dataset.to_dict()


def write_jsonl(dataset: SynthDataset, path: str | Path) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in dataset.examples:
            fh.write(json.dumps(ex, separators=(",", ":")) + "\n")
    return str(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    parser.add_argument("--train-single", type=int, default=DEFAULT_TRAIN_SINGLE)
    parser.add_argument("--val-single", type=int, default=DEFAULT_VAL_SINGLE)
    parser.add_argument("--repair-total", type=int, default=DEFAULT_REPAIR_TOTAL)
    parser.add_argument("--repair-val", type=int, default=DEFAULT_REPAIR_VAL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    ds = generate_synthetic_dataset(
        train_single=args.train_single,
        val_single=args.val_single,
        repair_total=args.repair_total,
        repair_val=args.repair_val,
        seed=args.seed,
        validate=True,
    )
    if args.out:
        out_path = Path(args.out)
        if str(out_path).endswith(".jsonl"):
            write_jsonl(ds, out_path)
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(ds.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ds.stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
