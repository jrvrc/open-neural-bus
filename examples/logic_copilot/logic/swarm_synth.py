"""Deterministic zero-leakage synthetic data for the ZebraLogic swarm roles.

Three artifacts are produced strictly from the disjoint procedural entity
pools in :mod:`examples.logic_copilot.logic.synth_dataset` (never from the
ZebraLogicBench test puzzles or the v7 failure labels):

* an **Inverse Verifier** calibration/training set: synthetic clue/translation
  pairs paired with subtle hard negatives (operator/negation/direction swap,
  wrong a/b order, same-category entity swap, or shifted ``k``);
* a **diverse Parser B** training/validation set using a different seed and a
  distinct template mix (new paraphrases plus the synthetic legacy/descriptive
  families);
* a shared verifier prompt + canonical rewriter prompt builder so training and
  inference are exact prompt/layer-parity matched.

All generators are deterministic and every example carries the same metadata
fields required by :func:`synth_dataset.validate_zero_leakage`.  In addition
:func:`validate_swarm_zero_leakage` explicitly checks 0/0/0 clue/entity-set/
prompt overlap against the frozen 1,000-puzzle ZebraLogicBench split file.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import synth_dataset as sd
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

SWARM_SYNTH_SCHEMA = "onb.logic_swarm_synth.v1"
VERIFIER_DEFAULT_SEED = 20261231
PARSER_B_DEFAULT_SEED = 20261229
DEFAULT_VERIFIER_TRAIN_POS = 3000
DEFAULT_VERIFIER_TRAIN_NEG = 3000
DEFAULT_VERIFIER_VAL_POS = 500
DEFAULT_VERIFIER_VAL_NEG = 500
DEFAULT_PARSER_B_TRAIN = 6000
DEFAULT_PARSER_B_VAL = 1000

_DIRECTIONAL_BINARY_OPS = (
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
)

# New diverse Parser B templates.  Each template keeps the subject/clue-first
# entity as ``a`` and the second-mentioned entity as ``b`` (same rule as the
# Parser A prompt), and preserves the standard ZebraLogic operator semantics.
_DIVERSE_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    SAME_ENTITY: (
        "{A} and {B} occupy the same house.",
        "{A} is located in the same house as {B}.",
        "{A} shares a house with {B}.",
        "{A} is the person who is {B}.",
        "{A} and {B} refer to the same person.",
    ),
    NOT_SAME_ENTITY: (
        "{A} and {B} occupy different houses.",
        "{A} does not share a house with {B}.",
        "{A} is in a different house from {B}.",
        "{A} and {B} are different people.",
        "{A} is not the person who is {B}.",
    ),
    ADJACENT: (
        "{A} is neighboring {B}.",
        "{A} is right beside {B}.",
        "{A} lives side by side with {B}.",
        "{A} lives next door to {B}.",
        "{A} and {B} are neighbors.",
    ),
    ANYWHERE_LEFT_OF: (
        "{A} is farther left than {B}.",
        "{A} lies somewhere to the left of {B}.",
        "{A} comes earlier than {B}.",
        "{A} is in a lower-numbered house than {B}.",
        "{A} is placed to the left of {B}.",
    ),
    ANYWHERE_RIGHT_OF: (
        "{A} is farther right than {B}.",
        "{A} lies somewhere to the right of {B}.",
        "{A} comes later than {B}.",
        "{A} is in a higher-numbered house than {B}.",
        "{A} is placed to the right of {B}.",
    ),
    IMMEDIATELY_LEFT_OF: (
        "{A} is one house directly left of {B}.",
        "{A} is in the house immediately to the left of {B}.",
        "{A} sits directly left of {B}.",
        "{A} is the immediate left neighbor of {B}.",
        "{A} is just to the left of {B}.",
    ),
    IMMEDIATELY_RIGHT_OF: (
        "{A} is one house directly right of {B}.",
        "{A} is in the house immediately to the right of {B}.",
        "{A} sits directly right of {B}.",
        "{A} is the immediate right neighbor of {B}.",
        "{A} is just to the right of {B}.",
    ),
    DISTANCE_EQ: (
        "{A} is separated from {B} by exactly {k} positions.",
        "{A} and {B} differ in position by exactly {k}.",
        "The distance between {A} and {B} is {k} positions.",
        "{A} is exactly {k} houses away from {B}.",
    ),
    AT_HOUSE_1_BASED: (
        "{A} occupies house {k}.",
        "{A} is located at position {k}.",
        "{A} can be found in house number {k}.",
        "{A} lives at position {k}.",
    ),
    NOT_AT_HOUSE_1_BASED: (
        "{A} does not occupy house {k}.",
        "{A} is not located at position {k}.",
        "{A} cannot be found in house number {k}.",
        "{A} does not live at position {k}.",
    ),
}


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _hash(text: Any) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def _header_from_spec(spec: Mapping[str, Any], clue: str) -> PuzzleHeader:
    cats: List[CategorySpec] = []
    for c in spec.get("categories", []):
        cats.append(
            CategorySpec(
                name=str(c["name"]),
                display_name=str(c.get("display_name", c["name"])),
                values=tuple(str(v) for v in c.get("values", [])),
            )
        )
    return PuzzleHeader(
        num_positions=int(spec["num_positions"]),
        position_base=1,
        categories=tuple(cats),
        clues=(str(clue),),
        raw_prompt="",
        source="swarm_synthetic",
    )


def _canonical_nodes(constraints: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for node in constraints:
        clean = {k: node[k] for k in ("op", "a", "b", "k") if k in node}
        nodes.append(clean)
    return nodes


def build_verifier_prompt(
    header: PuzzleHeader,
    clue: str,
    constraints: Sequence[Mapping[str, Any]],
) -> str:
    """Compact YES/NO inverse-verifier prompt (training/inference parity)."""
    cats = "; ".join(
        f"{cat.display_name}: {', '.join(cat.values)}"
        for cat in header.categories
    )
    payload = json.dumps(
        {"constraints": _canonical_nodes(constraints)},
        separators=(",", ":"),
        sort_keys=True,
    )
    return "\n".join([
        f"Verify a ZebraLogic clue translation. Positions 1..{header.num_positions}. Categories: {cats}.",
        "a=subject/first-mentioned entity, b=second-mentioned entity after of/from; never swap. "
        "same_entity=same house; not_same_entity=different houses; adjacent=next to (either side); "
        "anywhere_left_of=left of b; anywhere_right_of=right of b; immediately_left_of=directly one "
        "position left of b; immediately_right_of=directly one position right of b; distance_eq=exactly "
        "k positions apart ('m houses between' means k=m+1); at_house_1_based=a at position k; "
        "not_at_house_1_based=a not at position k; first=1, last=N.",
        f"Clue: {clue}",
        f"Constraint: {payload}",
        "Is the constraint a faithful translation of the clue (same op, a/b direction, entities, k)? "
        "Answer only YES or NO.",
    ])


def build_rewriter_prompt(header: PuzzleHeader, clue: str) -> str:
    """Frozen-host canonical clue rewriter prompt (output <=40 tokens)."""
    cats = "; ".join(
        f"{cat.display_name}: {', '.join(cat.values)}"
        for cat in header.categories
    )
    return "\n".join([
        "Rewrite one ZebraLogic clue into a single short canonical clue (max 40 tokens). "
        "Keep every entity name and number unchanged. Use one standard phrase: "
        "'is with'->'is in the same house as'; 'is not with'->'is not in the same house as'; "
        "'next to'->'is next to'; 'left/right of'->'is somewhere to the left/right of'; "
        "'directly/immediately left/right'->'is immediately to the left/right of'; "
        "'k positions away/apart'->'is exactly k positions away from'; "
        "'first/last house'->'is in position 1/N'; 'not in house k'->'is not in position k'. "
        "Output only the rewritten clue, with no explanation.",
        f"Positions 1..{header.num_positions}. Categories: {cats}.",
        f"Original clue: {clue}",
        "Canonical clue:",
    ])


def _format_entity_for_nodes(header: PuzzleHeader, cat: CategorySpec, value: str) -> str:
    return header.format_entity(cat.name, value)


def _entity_catalog(
    header: PuzzleHeader,
) -> Tuple[Dict[str, Tuple[CategorySpec, str]], List[str]]:
    catalog: Dict[str, Tuple[CategorySpec, str]] = {}
    ordered: List[str] = []
    for cat in header.categories:
        for value in cat.values:
            rendered = header.format_entity(cat.name, value)
            catalog[rendered] = (cat, value)
            if rendered not in ordered:
                ordered.append(rendered)
    return catalog, ordered


def _mutate_negative(
    rng: random.Random,
    node: Mapping[str, Any],
    header: PuzzleHeader,
) -> Tuple[Dict[str, Any], str]:
    """Return (schema-valid but semantically wrong constraint, mutation kind)."""
    n = int(header.num_positions)
    op = str(node.get("op"))
    a = str(node.get("a"))
    b = node.get("b")
    k = node.get("k")
    catalog, ordered = _entity_catalog(header)

    def _encode(op_: str, a_: str, b_: Any, k_: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {"op": op_, "a": a_}
        if op_ in BINARY_TRANSLATION_OPS or op_ in DISTANCE_TRANSLATION_OPS:
            out["b"] = str(b_)
        if op_ in POSITION_TRANSLATION_OPS or op_ in DISTANCE_TRANSLATION_OPS:
            out["k"] = int(k_)
        return out

    def _op_variants() -> List[str]:
        if op == SAME_ENTITY:
            return [NOT_SAME_ENTITY, ADJACENT, ANYWHERE_LEFT_OF]
        if op == NOT_SAME_ENTITY:
            return [SAME_ENTITY, ADJACENT, IMMEDIATELY_LEFT_OF]
        if op == ADJACENT:
            return [SAME_ENTITY, NOT_SAME_ENTITY, IMMEDIATELY_LEFT_OF, ANYWHERE_LEFT_OF]
        if op == ANYWHERE_LEFT_OF:
            return [ANYWHERE_RIGHT_OF, IMMEDIATELY_LEFT_OF, SAME_ENTITY]
        if op == ANYWHERE_RIGHT_OF:
            return [ANYWHERE_LEFT_OF, IMMEDIATELY_RIGHT_OF, SAME_ENTITY]
        if op == IMMEDIATELY_LEFT_OF:
            return [IMMEDIATELY_RIGHT_OF, ANYWHERE_LEFT_OF, ANYWHERE_RIGHT_OF, ADJACENT]
        if op == IMMEDIATELY_RIGHT_OF:
            return [IMMEDIATELY_LEFT_OF, ANYWHERE_RIGHT_OF, ANYWHERE_LEFT_OF, ADJACENT]
        if op == DISTANCE_EQ:
            return [ADJACENT, ANYWHERE_LEFT_OF, ANYWHERE_RIGHT_OF, SAME_ENTITY]
        if op == AT_HOUSE_1_BASED:
            return [NOT_AT_HOUSE_1_BASED]
        if op == NOT_AT_HOUSE_1_BASED:
            return [AT_HOUSE_1_BASED]
        return [o for o in TRANSLATION_OPS if o != op]

    def _op_swap() -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        for new_op in _op_variants():
            if new_op == op:
                continue
            nb = b
            nk = k
            if new_op in BINARY_TRANSLATION_OPS or new_op in DISTANCE_TRANSLATION_OPS:
                if nb is None:
                    # Pick a distinct entity.
                    nb = next((e for e in ordered if e != a), a)
            if new_op in POSITION_TRANSLATION_OPS:
                if nk is None:
                    nk = rng.randint(1, n)
                nk = max(1, min(n, int(nk)))
            if new_op in DISTANCE_TRANSLATION_OPS:
                if nk is None:
                    nk = rng.randint(1, max(1, n - 1))
                nk = max(1, min(max(1, n - 1), int(nk)))
            cand = _encode(new_op, a, nb, nk)
            if cand != dict(_canonical_nodes([node])[0]):
                candidates.append(cand)
        if not candidates:
            # Fallback: flip to a different valid binary/position op.
            new_op = next(o for o in TRANSLATION_OPS if o != op)
            return _encode(new_op, a, b or next((e for e in ordered if e != a), a), k or 1)
        return rng.choice(candidates)

    def _direction_swap() -> Optional[Dict[str, Any]]:
        if op not in _DIRECTIONAL_BINARY_OPS or b is None or str(a) == str(b):
            return None
        return _encode(op, str(b), str(a), k)

    def _entity_swap() -> Optional[Dict[str, Any]]:
        cat_a, val_a = catalog.get(a, (None, None))
        cat_b, val_b = catalog.get(str(b), (None, None)) if b is not None else (None, None)
        choices = ["a"] + (["b"] if b is not None else [])
        rng.shuffle(choices)
        for which in choices:
            cat = cat_a if which == "a" else cat_b
            orig = a if which == "a" else str(b)
            if cat is None:
                continue
            others = [
                header.format_entity(cat.name, v)
                for v in cat.values
                if header.format_entity(cat.name, v) != orig
            ]
            if not others:
                continue
            new_ent = rng.choice(others)
            if which == "a":
                return _encode(op, new_ent, b, k)
            return _encode(op, a, new_ent, k)
        return None

    def _k_shift() -> Optional[Dict[str, Any]]:
        if op in DISTANCE_TRANSLATION_OPS:
            cur = int(k if k is not None else rng.randint(1, max(1, n - 1)))
            options = [v for v in range(1, max(1, n - 1) + 1) if v != cur]
            if not options:
                return None
            return _encode(op, a, b, rng.choice(options))
        if op in POSITION_TRANSLATION_OPS:
            cur = int(k if k is not None else rng.randint(1, n))
            options = [v for v in range(1, n + 1) if v != cur]
            if not options:
                return None
            return _encode(op, a, b, rng.choice(options))
        return None

    kind = rng.choices(
        ["op_swap", "direction_swap", "entity_swap", "k_shift"],
        weights=[32, 20, 28, 20],
        k=1,
    )[0]
    if kind == "direction_swap":
        cand = _direction_swap()
        if cand is not None:
            return cand, kind
        kind = "op_swap"
    if kind == "entity_swap":
        cand = _entity_swap()
        if cand is not None:
            return cand, kind
        kind = "op_swap"
    if kind == "k_shift":
        cand = _k_shift()
        if cand is not None:
            return cand, kind
        kind = "op_swap"
    return _op_swap(), "op_swap"


@dataclass
class SwarmSynthDataset:
    examples: List[Dict[str, Any]] = field(default_factory=list)
    kind: str = "verifier"
    seed: int = VERIFIER_DEFAULT_SEED
    stats: Dict[str, Any] = field(default_factory=dict)

    def by_split(self, split: str) -> List[Dict[str, Any]]:
        return [ex for ex in self.examples if ex.get("split") == split]

    def __iter__(self):
        return iter(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SWARM_SYNTH_SCHEMA,
            "kind": self.kind,
            "seed": int(self.seed),
            "stats": dict(self.stats),
            "examples": self.examples,
        }


def _base_metadata_stats(examples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ops: Dict[str, int] = {}
    styles: Dict[str, int] = {}
    modes: Dict[str, int] = {}
    templates: Dict[str, int] = {}
    for ex in examples:
        md = ex.get("metadata") or {}
        op = str(md.get("op", "?"))
        ops[op] = ops.get(op, 0) + 1
        style = str(md.get("style", "?"))
        styles[style] = styles.get(style, 0) + 1
        mode = str(md.get("entity_mode", "?"))
        modes[mode] = modes.get(mode, 0) + 1
        tid = str(md.get("template_id", "?"))
        templates[tid] = templates.get(tid, 0) + 1
    return {
        "op_counts": dict(sorted(ops.items())),
        "style_counts": dict(sorted(styles.items())),
        "entity_mode_counts": dict(sorted(modes.items())),
        "template_counts": dict(sorted(templates.items())),
        "unique_templates": len(templates),
    }


def generate_verifier_dataset(
    *,
    train_pos: int = DEFAULT_VERIFIER_TRAIN_POS,
    train_neg: int = DEFAULT_VERIFIER_TRAIN_NEG,
    val_pos: int = DEFAULT_VERIFIER_VAL_POS,
    val_neg: int = DEFAULT_VERIFIER_VAL_NEG,
    seed: int = VERIFIER_DEFAULT_SEED,
    validate: bool = True,
) -> SwarmSynthDataset:
    """Generate balanced synthetic verifier positives + hard negatives."""
    rng = random.Random(int(seed))
    examples: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_clues: set[str] = set()
    mutation_counts: Dict[str, int] = {}
    idx = 0

    def _one_base(op: str, split: str, label: str) -> Optional[Dict[str, Any]]:
        nonlocal idx
        for _attempt in range(24):
            ex = sd._gen_one(rng, idx=idx, split=split, kind="translate", op=op)
            idx += 1
            md = ex.get("metadata") or {}
            clue = str(md.get("clue_text", ""))
            if not clue or _hash(clue) in seen_clues:
                continue
            header = _header_from_spec(md["header_spec"], clue)
            node = dict(ex["target_obj"]["constraints"][0])
            nodes = _canonical_nodes([node])
            if label == "NO":
                neg, mutation = _mutate_negative(rng, node, header)
                nodes = _canonical_nodes([neg])
                mutation_counts[mutation] = mutation_counts.get(mutation, 0) + 1
                target = "NO"
            else:
                mutation = "positive"
                mutation_counts["positive"] = mutation_counts.get("positive", 0) + 1
                target = "YES"
            prompt = build_verifier_prompt(header, clue, nodes)
            ph = _hash(prompt)
            if ph in seen_prompts:
                continue
            seen_prompts.add(ph)
            seen_clues.add(_hash(clue))
            meta = dict(md)
            meta.update({
                "kind": "verifier",
                "label": int(target == "YES"),
                "label_text": target,
                "mutation": mutation,
                "constraint_nodes": nodes,
                "clue_text": clue,
                "header_spec": md["header_spec"],
                "entity_values": list(md.get("entity_values", [])),
            })
            return {
                "example_id": f"swarm_verifier_{split}_{len(examples):05d}",
                "split": split,
                "kind": "verifier",
                "prompt": prompt,
                "target": target,
                "target_obj": {"constraints": nodes},
                "metadata": meta,
            }
        return None

    # Interleave positive/negative pairs so batches see balanced classes.
    for split, n_pos, n_neg in (
        ("train", int(train_pos), int(train_neg)),
        ("val", int(val_pos), int(val_neg)),
    ):
        usable_pos = 0
        usable_neg = 0
        while usable_pos < n_pos or usable_neg < n_neg:
            if usable_pos < n_pos:
                op = sd._OP_CYCLE[len(examples) % len(sd._OP_CYCLE)]
                ex = _one_base(op, split, "YES")
                if ex is not None:
                    examples.append(ex)
                    usable_pos += 1
            if usable_neg < n_neg:
                op = sd._OP_CYCLE[(len(examples) + 1) % len(sd._OP_CYCLE)]
                ex = _one_base(op, split, "NO")
                if ex is not None:
                    examples.append(ex)
                    usable_neg += 1

    stats = {
        "total": len(examples),
        "train": sum(1 for e in examples if e["split"] == "train"),
        "val": sum(1 for e in examples if e["split"] == "val"),
        "positives": sum(1 for e in examples if e["target"] == "YES"),
        "negatives": sum(1 for e in examples if e["target"] == "NO"),
        "mutation_counts": dict(sorted(mutation_counts.items())),
        "seed": int(seed),
        "generator": "examples/logic_copilot/logic/swarm_synth.py",
        "zero_leakage": None,
        **_base_metadata_stats(examples),
    }
    ds = SwarmSynthDataset(examples=examples, kind="verifier", seed=int(seed), stats=stats)
    if validate:
        ds.stats["zero_leakage"] = validate_swarm_zero_leakage(ds)
    return ds


def _parse_node_entities(
    header: PuzzleHeader,
    node: Mapping[str, Any],
) -> Tuple[CategorySpec, str, Optional[CategorySpec], Optional[str]]:
    catalog, _ordered = _entity_catalog(header)
    a = str(node.get("a"))
    b = node.get("b")
    cat_a, val_a = catalog.get(a, (None, None))
    if cat_a is None:
        raise ValueError(f"unknown entity {a!r} for header")
    if b is None:
        return cat_a, val_a, None, None
    cat_b, val_b = catalog.get(str(b), (None, None))
    if cat_b is None:
        raise ValueError(f"unknown entity {b!r} for header")
    return cat_a, val_a, cat_b, val_b


def _phrase_entity(
    rng: random.Random,
    cat: CategorySpec,
    value: str,
    *,
    cap: bool = False,
    descriptive: bool = True,
) -> str:
    if cat.name == "name":
        return value
    if descriptive:
        return sd._describe(
            {"key": cat.name, "label": cat.display_name}, value, rng, cap=cap
        )
    phrase = f"the {value} {cat.display_name.lower()}"
    return phrase[:1].upper() + phrase[1:] if cap else phrase


def _rerender_diverse_clue(
    rng: random.Random,
    base_ex: Mapping[str, Any],
) -> Optional[str]:
    md = base_ex.get("metadata") or {}
    spec = md.get("header_spec")
    if not isinstance(spec, Mapping):
        return None
    clue = str(md.get("clue_text", ""))
    header = _header_from_spec(spec, clue)
    target_obj = base_ex.get("target_obj") or {}
    constraints = target_obj.get("constraints") or []
    if len(constraints) != 1:
        return None
    node = constraints[0]
    op = str(node.get("op"))
    templates = _DIVERSE_TEMPLATES.get(op)
    if not templates:
        return None
    try:
        cat_a, val_a, cat_b, val_b = _parse_node_entities(header, node)
    except ValueError:
        return None
    descriptive = rng.random() < 0.62
    A = _phrase_entity(rng, cat_a, val_a, cap=True, descriptive=descriptive)
    B = (
        _phrase_entity(rng, cat_b, val_b, cap=False, descriptive=descriptive)
        if cat_b is not None and val_b is not None
        else ""
    )
    k = node.get("k")
    tmpl = rng.choice(templates)
    try:
        new_clue = tmpl.format(A=A, B=B, k=int(k) if k is not None else "")
    except Exception:
        return None
    return new_clue.strip()


def generate_parser_b_dataset(
    *,
    train: int = DEFAULT_PARSER_B_TRAIN,
    val: int = DEFAULT_PARSER_B_VAL,
    seed: int = PARSER_B_DEFAULT_SEED,
    diverse_fraction: float = 0.60,
    validate: bool = True,
) -> SwarmSynthDataset:
    """Generate diverse Parser B single-clue translation train/val data."""
    rng = random.Random(int(seed))
    examples: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_clues: set[str] = set()
    idx = 0
    diverse_used = 0
    original_used = 0

    for split, count in (("train", int(train)), ("val", int(val))):
        added = 0
        attempts = 0
        while added < count:
            attempts += 1
            if attempts > count * 60:
                raise RuntimeError("could not generate unique Parser B prompts")
            op = sd._OP_CYCLE[(len(examples) + attempt_mix(idx)) % len(sd._OP_CYCLE)]
            ex = sd._gen_one(rng, idx=idx, split=split, kind="translate", op=op)
            idx += 1
            md = dict(ex.get("metadata") or {})
            clue = str(md.get("clue_text", ""))
            if not clue or _hash(clue) in seen_clues:
                continue
            use_diverse = rng.random() < float(diverse_fraction)
            if use_diverse:
                new_clue = _rerender_diverse_clue(rng, ex)
                if new_clue and _hash(new_clue) not in seen_clues:
                    clue = new_clue
                    md["clue_text"] = clue
                    md["style"] = "diverse"
                    md["template_id"] = f"diverse_{md.get('template_id', '?')}"
                    md["diverse_template"] = True
                    header = _header_from_spec(md["header_spec"], clue)
                    ex["prompt"] = translation.build_single_clue_prompt(header, 1)
                    diverse_used += 1
                else:
                    md["diverse_template"] = False
                    original_used += 1
            else:
                md["diverse_template"] = False
                original_used += 1
            ph = _hash(ex["prompt"])
            ch = _hash(clue)
            if ph in seen_prompts or ch in seen_clues:
                continue
            seen_prompts.add(ph)
            seen_clues.add(ch)
            md["kind"] = "parser_b"
            md["seed"] = int(seed)
            md["pin_removed"] = True
            md.pop("pin_removed", None)
            ex = dict(ex)
            ex["kind"] = "parser_b"
            ex["example_id"] = f"swarm_parser_b_{split}_{added:05d}"
            ex["metadata"] = md
            examples.append(ex)
            added += 1

    stats = {
        "total": len(examples),
        "train": sum(1 for e in examples if e["split"] == "train"),
        "val": sum(1 for e in examples if e["split"] == "val"),
        "diverse_template_examples": int(diverse_used),
        "original_template_examples": int(original_used),
        "diverse_fraction_requested": float(diverse_fraction),
        "seed": int(seed),
        "generator": "examples/logic_copilot/logic/swarm_synth.py",
        "zero_leakage": None,
        **_base_metadata_stats(examples),
    }
    ds = SwarmSynthDataset(examples=examples, kind="parser_b", seed=int(seed), stats=stats)
    if validate:
        ds.stats["zero_leakage"] = validate_swarm_zero_leakage(ds)
    return ds


def attempt_mix(idx: int) -> int:
    # Deterministic small rotation so Parser B op frequencies differ from the
    # Parser A generator while keeping balanced coverage.
    return (int(idx) // 7) % len(sd._OP_CYCLE)


@lru_cache(maxsize=1)
def _split1000_reference() -> Dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "eval" / "zebralogic1000_split.json"
    clue_hashes: set[str] = set()
    entity_sets: set[frozenset[str]] = set()
    prompt_hashes: set[str] = set()
    n_puzzles = 0
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        for rec in data.get("puzzles", []):
            n_puzzles += 1
            for constraint in rec.get("constraints", []):
                clue = constraint.get("source_clue")
                if clue:
                    clue_hashes.add(_hash(clue))
            vals = [
                str(v)
                for cat in rec.get("categories", [])
                for v in cat.get("values", [])
            ]
            if vals:
                entity_sets.add(frozenset(vals))
            if rec.get("prompt"):
                prompt_hashes.add(_hash(rec["prompt"]))
    return {
        "available": bool(path.is_file()),
        "n_puzzles": n_puzzles,
        "clue_hashes": clue_hashes,
        "entity_sets": entity_sets,
        "prompt_hashes": prompt_hashes,
    }


def check_split1000_overlap(
    dataset: SwarmSynthDataset | Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    examples = dataset.examples if isinstance(dataset, SwarmSynthDataset) else list(dataset)
    ref = _split1000_reference()
    synth_clues: set[str] = set()
    synth_entity_sets: set[frozenset[str]] = set()
    synth_prompts: set[str] = set()
    for ex in examples:
        md = ex.get("metadata") or {}
        clue = str(md.get("clue_text", ""))
        if clue:
            synth_clues.add(_hash(clue))
        vals = [str(v) for v in md.get("entity_values", [])]
        if vals:
            synth_entity_sets.add(frozenset(vals))
        if ex.get("prompt"):
            synth_prompts.add(_hash(ex["prompt"]))
    clue_overlap = len(synth_clues & ref["clue_hashes"])
    entity_overlap = len(synth_entity_sets & ref["entity_sets"])
    prompt_overlap = len(synth_prompts & ref["prompt_hashes"])
    return {
        "split1000_path_available": bool(ref["available"]),
        "split1000_reference_puzzles": int(ref["n_puzzles"]),
        "split1000_clue_overlap_count": int(clue_overlap),
        "split1000_entity_set_overlap_count": int(entity_overlap),
        "split1000_prompt_overlap_count": int(prompt_overlap),
        "split1000_ok": bool(
            ref["n_puzzles"] == 1000
            and clue_overlap == 0
            and entity_overlap == 0
            and prompt_overlap == 0
        ),
    }


def validate_swarm_zero_leakage(
    dataset: SwarmSynthDataset | Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Assert 0/0/0 overlap vs dev/frozen/full corpus and 1,000 test split."""
    base = sd.validate_zero_leakage(dataset)
    split_check = check_split1000_overlap(dataset)
    report = dict(base)
    report.update(split_check)
    report["clue_overlap_1000"] = int(split_check["split1000_clue_overlap_count"])
    report["entity_set_overlap_1000"] = int(split_check["split1000_entity_set_overlap_count"])
    report["prompt_overlap_1000"] = int(split_check["split1000_prompt_overlap_count"])
    report["ok"] = bool(
        base.get("ok")
        and split_check.get("split1000_ok")
        and report["clue_overlap_1000"] == 0
        and report["entity_set_overlap_1000"] == 0
        and report["prompt_overlap_1000"] == 0
    )
    if not report["ok"]:
        raise ValueError(f"swarm synthetic dataset leaked reference: {report}")
    return report


def parse_verifier_label(tokenizer: Any) -> Dict[str, Any]:
    """Resolve single-token YES/NO ids and assert single-token tokenization."""
    enc_yes = tokenizer.encode("YES", add_special_tokens=False)
    enc_no = tokenizer.encode("NO", add_special_tokens=False)
    if len(enc_yes) != 1 or len(enc_no) != 1:
        raise ValueError(
            f"verifier labels must be single tokens: YES={enc_yes} NO={enc_no}"
        )
    return {
        "yes_id": int(enc_yes[0]),
        "no_id": int(enc_no[0]),
        "yes_token": str(tokenizer.decode([int(enc_yes[0])])),
        "no_token": str(tokenizer.decode([int(enc_no[0])])),
    }


__all__ = [
    "SWARM_SYNTH_SCHEMA",
    "VERIFIER_DEFAULT_SEED",
    "PARSER_B_DEFAULT_SEED",
    "SwarmSynthDataset",
    "build_verifier_prompt",
    "build_rewriter_prompt",
    "generate_verifier_dataset",
    "generate_parser_b_dataset",
    "validate_swarm_zero_leakage",
    "check_split1000_overlap",
    "parse_verifier_label",
]
