"""Deterministic procedural synthetic single-clue CSP dataset (zero leakage).

Generates ~9,000 single-clue translation examples across 2x2 .. 6x6 grids
plus ~800 targeted per-clue repair examples.  The generator now covers:

* attribute-to-attribute ZebraLogic-style descriptive clauses (no Name in
  the clue) so the halo host cannot fall back to a ``Name`` value when a
  clue says "the person who uses/owns/keeps/whose ...";
* pair-mode headers (duplicate values across categories -> strict
  ``Category:value`` entity pairs) for every operator;
* explicit negation/house-position disambiguation (``not_same_entity`` vs
  ``not_at_house_1_based`` vs ``same_entity``);
* a small alias/imperfect-match slice so training teaches fallback to the
  full entity table when the deterministic matched-candidates hint is empty;
* entity-fix repair examples (correct operator, wrong entities) in addition
  to operator-fix repair examples.

Every example uses the exact same prompt builders as inference
(:func:`translation.build_single_clue_prompt` and
:func:`translation.build_single_clue_repair_prompt`) so LoRA training and
inference are prompt- and layer-parity matched.  Validation asserts zero
clue-string, full entity-set, and prompt overlap against the 5 dev puzzles,
the frozen ZebraLogicBench-100 split, and the full 1,000-puzzle ZebraLogicBench
``grid_mode`` corpus.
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

SYNTH_SCHEMA = "onb.logic_synth.v3_grounded_scatter_batch"
DEFAULT_SEED = 20261227
DEFAULT_TRAIN_SINGLE = 9000
DEFAULT_VAL_SINGLE = 1000
DEFAULT_REPAIR_TOTAL = 800
DEFAULT_REPAIR_VAL = 50

# Disjoint from the held-out zebra_dataset / ZebraLogicBench entity values
# (except a few month tokens used to teach birthday phrasing; overlap is
# reported honestly as informational, never clue/entity-set/prompt overlap).
_CATEGORY_POOLS: Dict[str, Tuple[str, ...]] = {
    "name": ("Zara", "Bram", "Cora", "Dax", "Etta", "Hugo", "Inez", "Jude"),
    "color": ("amber", "teal", "crimson", "silver", "emerald", "coral"),
    # Deliberate duplicate-category pools for pair-mode cue disambiguation.
    "haircolor": ("amber", "teal", "crimson", "silver", "emerald", "coral"),
    "drink": ("espresso", "matcha", "cider", "lemonade", "mocha", "broth"),
    "pet": ("turtle", "gecko", "otter", "badger", "panda", "koala"),
    "animal": ("turtle", "gecko", "otter", "badger", "panda", "koala"),
    "job": ("baker", "pilot", "tailor", "chemist", "farmer", "cashier"),
    "hobby": ("origami", "juggling", "calligraphy", "rowing", "archery", "pottery"),
    "nationality": ("Canadian", "Kenyan", "Polish", "Greek", "Thai", "Dutch"),
    "flower": ("cactus", "fern", "jasmine", "peony", "marigold", "clover"),
    "fruit": ("apricot", "fig", "guava", "lychee", "melon", "papaya"),
    "brand": ("Acme", "Nimbus", "Vertex", "Zephyr", "Lumen", "Kestrel"),
    "phone": ("Pixel 9", "Nokia 3310", "OnePlus 12", "Xperia 5", "Moto G", "Fairphone 5"),
    "car": ("Volvo 240", "Mini Cooper", "Fiat 500", "Mazda MX5", "Ford Ka", "Subaru Justy"),
    "food": ("paella", "ramen", "tacos", "curry", "risotto", "gnocchi"),
    "sport": ("kayaking", "curling", "judo", "sailing", "triathlon", "luge"),
    "birthday": ("jan", "feb", "mar", "apr", "may", "jun"),
    "mother": ("Yvonne", "Nadia", "Opal", "Ruth", "Tessa", "Vera"),
    "child": ("Milo", "Nina", "Owen", "Pia", "Quinn", "Rex"),
    "smoothie": ("kumquat", "persimmon", "nectarine", "plantain", "starfruit", "tamarind"),
    "bookgenre": ("folklore", "poetry", "satire", "dystopia", "western", "essays"),
    "vacation": ("island", "spa", "safari", "skiing", "roadtrip", "hostel"),
    "cigar": ("maduro", "cheroot", "panatela", "stogie", "lonsdale", "cigarillo"),
    "education": (
        "diploma", "apprenticeship", "certificate", "fellowship",
        "licentiate", "baccalaureate",
    ),
    "height": ("petite", "stocky", "lanky", "diminutive", "towering", "gangly"),
    "housestyle": ("gothic", "minimalist", "rustic", "baroque", "bauhaus", "cottage"),
    "musicgenre": ("blues", "folk", "reggae", "soul", "techno", "opera"),
}

_DISPLAY = {
    "name": "Name",
    "color": "Color",
    "haircolor": "HairColor",
    "drink": "Drink",
    "pet": "Pet",
    "animal": "Animal",
    "job": "Occupation",
    "hobby": "Hobby",
    "nationality": "Nationality",
    "flower": "Flower",
    "fruit": "Fruit",
    "brand": "Brand",
    "phone": "PhoneModel",
    "car": "CarModel",
    "food": "Food",
    "sport": "FavoriteSport",
    "birthday": "Birthday",
    "mother": "Mother",
    "child": "Children",
    "smoothie": "Smoothie",
    "bookgenre": "BookGenre",
    "vacation": "Vacation",
    "cigar": "Cigar",
    "education": "Education",
    "height": "Height",
    "housestyle": "HouseStyle",
    "musicgenre": "MusicGenre",
}

_NON_NAME_KEYS: Tuple[str, ...] = tuple(k for k in _CATEGORY_POOLS if k != "name")

# Natural synonyms/aliases deliberately not understood by the deterministic
# matcher so the host learns to fall back to the full entity table.
_SYNTH_ALIASES: Dict[str, str] = {
    "turtle": "tortoise",
    "gecko": "lizard",
    "otter": "weasel",
    "panda": "bear",
    "amber": "golden",
    "teal": "turquoise",
    "crimson": "scarlet",
    "silver": "grey",
    "emerald": "jade",
    "coral": "salmon",
    "espresso": "cappuccino",
    "cider": "applejuice",
    "lemonade": "citrusdrink",
    "broth": "soup",
    "baker": "cook",
    "pilot": "aviator",
    "tailor": "seamstress",
    "chemist": "pharmacist",
    "farmer": "grower",
    "cashier": "clerk",
    "origami": "paperfolding",
    "juggling": "tossing",
    "calligraphy": "penmanship",
    "rowing": "sculling",
    "archery": "bowmanship",
    "pottery": "ceramics",
    "cactus": "succulent",
    "fern": "frond",
    "jasmine": "moonflower",
    "peony": "peonia",
    "marigold": "calendula",
    "clover": "trefoil",
    "apricot": "peach",
    "guava": "guayaba",
    "lychee": "litchi",
    "melon": "cantaloupe",
    "papaya": "pawpaw",
    "acme": "zenith",
    "nimbus": "cloud",
    "vertex": "apex",
    "zephyr": "breeze",
    "lumen": "light",
    "kestrel": "falcon",
    "paella": "ricedish",
    "ramen": "noodlesoup",
    "tacos": "tortillas",
    "curry": "spicedstew",
    "risotto": "ricedish2",
    "gnocchi": "dumplings",
    "curling": "icestones",
    "judo": "martialart",
    "sailing": "yachting",
    "triathlon": "multisport",
    "luge": "sledding",
    "kayaking": "canoeing",
}

# Weighted operational coverage over a 40-slot cycle (loaded toward the v2/v3
# failure modes: distance_eq, adjacent, same/not_same, immediate L/R).
_OP_CYCLE: Tuple[str, ...] = (
    (DISTANCE_EQ,) * 7
    + (ADJACENT,) * 4
    + (SAME_ENTITY,) * 7
    + (NOT_SAME_ENTITY,) * 4
    + (IMMEDIATELY_LEFT_OF,) * 4
    + (IMMEDIATELY_RIGHT_OF,) * 4
    + (ANYWHERE_LEFT_OF,) * 4
    + (ANYWHERE_RIGHT_OF,) * 4
    + (AT_HOUSE_1_BASED,) * 3
    + (NOT_AT_HOUSE_1_BASED,) * 3
)

_NUMBER_WORDS: Dict[int, str] = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
}

_RELATIONAL_OPS: Tuple[str, ...] = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
    DISTANCE_EQ,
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


def _article(word: str) -> str:
    return "an" if str(word).strip()[:1].lower() in "aeiou" else "a"


def _plural(word: str) -> str:
    w = str(word)
    if not w:
        return w
    if w.endswith("s"):
        return w
    return w + "s"


def _ent(cat_key: str, label: str, value: str) -> str:
    if cat_key == "name":
        return value
    return f"the {value} {label.lower()}"


def _describe(cat: Mapping[str, Any], value: str, rng: random.Random, *, cap: bool = False) -> str:
    """ZebraLogic-style attribute phrase for one entity (value appears verbatim)."""
    key = str(cat["key"])
    val = str(value)
    if key == "name":
        phrase = val
    elif key == "color":
        phrase = rng.choice([
            f"the person whose favorite color is {val}",
            f"the person who loves {val}",
            f"the person in the {val} house",
            f"the {val} lover",
        ])
    elif key == "haircolor":
        phrase = rng.choice([
            f"the person who has {val} hair",
            f"the person with {val} hair",
            f"the person whose hair is {val}",
        ])
    elif key == "drink":
        phrase = rng.choice([
            f"the person who drinks {val}",
            f"the {val} drinker",
            f"the person who loves {val}",
        ])
    elif key == "pet":
        phrase = rng.choice([
            f"the person who owns {_article(val)} {val}",
            f"the person who has {_article(val)} {val}",
            f"the person with a pet {val}",
            f"the person who keeps a pet {val}",
        ])
    elif key == "animal":
        phrase = rng.choice([
            f"the {val} owner",
            f"the {val} lover",
            f"the {val} enthusiast",
            f"the {val} keeper",
            f"the person who keeps {_plural(val)}",
        ])
    elif key == "job":
        phrase = rng.choice([
            f"the person who works as {_article(val)} {val}",
            f"the person who is {_article(val)} {val}",
            f"the {val}",
            f"the person working as {_article(val)} {val}",
        ])
    elif key == "hobby":
        phrase = rng.choice([
            f"the person who enjoys {val}",
            f"the {val} enthusiast",
            f"the person who does {val}",
        ])
    elif key == "nationality":
        phrase = rng.choice([
            f"the {val} person",
            f"the person who is {val}",
            f"the {val}",
        ])
    elif key == "flower":
        phrase = rng.choice([
            f"the person who loves {_article(val)} {val} arrangement",
            f"the person with a bouquet of {val}",
            f"the {val} lover",
            f"the person with a vase of {val}",
        ])
    elif key == "fruit":
        phrase = rng.choice([
            f"the person who eats {val}",
            f"the person who loves {val}",
            f"the {val} lover",
        ])
    elif key == "brand":
        phrase = rng.choice([
            f"the person who works for {val}",
            f"the person who uses {val}",
            f"the {val} user",
        ])
    elif key == "phone":
        phrase = rng.choice([
            f"the person who uses {_article(val)} {val}",
            f"the person with {_article(val)} {val} phone",
            f"the {val} user",
        ])
    elif key == "car":
        phrase = rng.choice([
            f"the person who owns {_article(val)} {val}",
            f"the person who drives {_article(val)} {val}",
            f"the {val} owner",
        ])
    elif key == "food":
        phrase = rng.choice([
            f"the person who loves eating {val}",
            f"the person who eats {val}",
            f"the {val} eater",
            f"the {val} lover",
            f"the person partial to {val}",
        ])
    elif key == "sport":
        phrase = rng.choice([
            f"the person who loves {val}",
            f"the person who plays {val}",
            f"the {val} enthusiast",
        ])
    elif key == "birthday":
        phrase = rng.choice([
            f"the person whose birthday falls in {_cap(val)}",
            f"the person whose birthday is in {_cap(val)}",
            f"the person born in {_cap(val)}",
        ])
    elif key == "mother":
        phrase = rng.choice([
            f"the person whose mother's name is {val}",
            f"the person whose mother is named {val}",
            f"the person whose mother is {val}",
        ])
    elif key == "child":
        phrase = rng.choice([
            f"the person's child is named {val}",
            f"the person whose child is named {val}",
            f"the person who is the mother of {val}",
            f"the person who is the father of {val}",
            f"the person who is the parent of {val}",
        ])
    elif key == "smoothie":
        phrase = rng.choice([
            f"the {val} smoothie lover",
            f"the person who drinks {val} smoothies",
            f"the {val} smoothie drinker",
            f"the person who loves {val} smoothies",
        ])
    elif key == "musicgenre":
        phrase = rng.choice([
            f"the person who loves {val} music",
            f"the person who prefers {val} music",
            f"the {val} music lover",
            f"the {val} music fan",
        ])
    elif key == "bookgenre":
        phrase = rng.choice([
            f"the person who loves {val} books",
            f"the person who reads {val} books",
            f"the {val} book lover",
            f"the {val} book enthusiast",
        ])
    elif key == "vacation":
        phrase = rng.choice([
            f"the person who loves {val} vacations",
            f"the person who prefers {val} breaks",
            f"the person who enjoys {val} trips",
            f"the {val} vacation lover",
        ])
    elif key == "education":
        phrase = rng.choice([
            f"the person with {_article(val)} {val}",
            f"the person holding {_article(val)} {val}",
            f"the person who has {_article(val)} {val}",
            f"the person with {_article(val)} {val} credential",
            f"the person whose education is {_article(val)} {val}",
        ])
    elif key == "height":
        phrase = rng.choice([
            f"the person who is {val}",
            f"the person with {_article(val)} {val} build",
            f"the person of {val} stature",
        ])
    elif key == "housestyle":
        phrase = rng.choice([
            f"the person living in {_article(val)} {val}-style house",
            f"the person residing in {_article(val)} {val} house",
            f"the person in {_article(val)} {val}-style home",
            f"the person who lives in {_article(val)} {val} house",
        ])
    elif key == "cigar":
        phrase = rng.choice([
            f"the {val} smoker",
            f"the person who smokes {val}",
            f"the person partial to {val}",
            f"the {val} cigar lover",
        ])
    else:
        phrase = f"the person with {val} {str(cat['label']).lower()}"
    return _cap(phrase) if cap else phrase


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


def _make_puzzle(
    rng: random.Random,
    *,
    n_pos: int,
    n_cat: int,
    allow_name: bool = True,
    pair_mode: bool = False,
) -> Dict[str, Any]:
    candidate_keys = list(_CATEGORY_POOLS) if allow_name else list(_NON_NAME_KEYS)
    overlap_pairs = [
        ("pet", "animal"),
        ("color", "haircolor"),
    ]
    if pair_mode and n_cat >= 2:
        # Exercise duplicate-category disambiguation (Pet vs Animal,
        # Color vs HairColor) present in real pair-mode puzzles.  Only
        # semantically compatible pools share values.
        available_pairs = [
            pair for pair in overlap_pairs
            if all(k in candidate_keys for k in pair)
        ]
        pair = rng.choice(available_pairs)
        rest = [k for k in candidate_keys if k not in pair]
        if len(rest) >= n_cat - 2:
            if allow_name and n_cat >= 3 and "name" in rest:
                rest_no_name = [k for k in rest if k != "name"]
                keys = (
                    list(pair)
                    + ["name"]
                    + rng.sample(rest_no_name, n_cat - 3)
                )
            else:
                keys = list(pair) + rng.sample(rest, n_cat - 2)
            rng.shuffle(keys)
        else:
            keys = rng.sample(candidate_keys, n_cat)
    elif allow_name:
        # Include the Name category in most allow_name puzzles so mixed
        # Name + attribute-description clues are well represented (real
        # ZebraLogic puzzles almost always carry a Name category).
        non_name = [k for k in candidate_keys if k != "name"]
        keys = ["name"] + rng.sample(non_name, n_cat - 1)
        rng.shuffle(keys)
    else:
        keys = rng.sample(candidate_keys, n_cat)
    if not pair_mode:
        # Value-mode headers must have globally unique values; avoid selecting
        # both members of a deliberate duplicate-category pair.
        for a, b in overlap_pairs:
            if a in keys and b in keys:
                swap_pool = [k for k in candidate_keys if k not in keys]
                if swap_pool:
                    keys[keys.index(b)] = rng.choice(swap_pool)
    at_pos: Dict[str, List[str]] = {}
    for key in keys:
        pool = list(_CATEGORY_POOLS[key])
        values = rng.sample(pool, n_pos)
        rng.shuffle(values)
        at_pos[key] = list(values)
    if pair_mode:
        # Ensure every intentional overlap pair shares at least one value so
        # the header uses strict "Category:value" entity pairs, and derange
        # the permutations so the same value is not at the same position.
        for a, b in overlap_pairs:
            if a not in at_pos or b not in at_pos:
                continue
            shared = next(
                (v for v in at_pos[a] if v not in at_pos[b]), None
            )
            if shared is not None:
                replace_idx = rng.randrange(len(at_pos[b]))
                at_pos[b][replace_idx] = shared
            if at_pos[a] == at_pos[b] and len(at_pos[b]) > 1:
                at_pos[b] = at_pos[b][1:] + at_pos[b][:1]
    pos_of: Dict[str, Dict[str, int]] = {}
    cats: List[Dict[str, Any]] = []
    for key in keys:
        values = at_pos[key]
        if len(set(values)) != len(values):
            # Duplicate within a category should never happen; fall back.
            values = list(dict.fromkeys(values))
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


def _render_descriptive_clue(
    rng: random.Random,
    op: str,
    pick: Dict[str, Any],
    puzzle: Dict[str, Any],
) -> Tuple[str, str, Optional[str], Optional[int], str]:
    ca, cb = pick["ca"], pick["cb"]
    va, vb = str(pick["va"]), str(pick["vb"])
    A = _describe(ca, va, rng, cap=True)
    B = _describe(cb, vb, rng)
    n = int(puzzle["n_pos"])
    k = pick.get("k")
    if op == SAME_ENTITY:
        templates = [
            ("{A} is {B}.", "desc_same_is"),
            ("{A} lives in the same house as {B}.", "desc_same_same_house"),
            ("{A} and {B} share the same position.", "desc_same_share"),
            ("{A} is the same person as {B}.", "desc_same_person"),
            ("{A} is with {B}.", "desc_same_with"),
            ("{A} shares a house with {B}.", "desc_same_shares_house"),
            ("{A} is the same as {B}.", "desc_same_same_as"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op == NOT_SAME_ENTITY:
        templates = [
            ("{A} is not {B}.", "desc_not_same_is_not"),
            ("{A} does not share a house with {B}.", "desc_not_same_no_share"),
            ("{A} and {B} are not in the same house.", "desc_not_same_not_same"),
            ("{A} does not live with {B}.", "desc_not_same_no_live"),
            ("{A} does not live in the same house as {B}.", "desc_not_same_no_live_house"),
            ("{A} is not the same person as {B}.", "desc_not_same_not_person"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op == ADJACENT:
        templates = [
            ("{A} is next to {B}.", "desc_adj_next_to"),
            ("{A} lives next to {B}.", "desc_adj_lives_next_to"),
            ("{A} and {B} are next to each other.", "desc_adj_each_other"),
            ("{A} sits beside {B}.", "desc_adj_beside"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op in (ANYWHERE_LEFT_OF, ANYWHERE_RIGHT_OF):
        side = "left" if op == ANYWHERE_LEFT_OF else "right"
        templates = [
            ("{A} is somewhere to the %s of {B}." % side, f"desc_any_{side}_somewhere"),
            ("{A} lives somewhere to the %s of {B}." % side, f"desc_any_{side}_lives"),
            ("{A} is to the %s of {B}." % side, f"desc_any_{side}_is_to"),
            ("{A} sits somewhere %s of {B}." % side, f"desc_any_{side}_sits"),
            ("{A} is positioned to the %s of {B}." % side, f"desc_any_{side}_positioned"),
            ("{A} is located somewhere to the %s of {B}." % side, f"desc_any_{side}_located"),
            ("{A} is somewhere %s of {B}." % side, f"desc_any_{side}_somewhere_no_to"),
            ("{A} is %s of {B}." % side, f"desc_any_{side}_is_side"),
        ]
        if side == "left":
            templates.extend([
                ("{A} is before {B}.", "desc_any_left_before"),
                ("{A} comes before {B}.", "desc_any_left_comes_before"),
                ("{A} is located before {B}.", "desc_any_left_before_located"),
            ])
        else:
            templates.extend([
                ("{A} is after {B}.", "desc_any_right_after"),
                ("{A} comes after {B}.", "desc_any_right_comes_after"),
                ("{A} is located after {B}.", "desc_any_right_after_located"),
            ])
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op in (IMMEDIATELY_LEFT_OF, IMMEDIATELY_RIGHT_OF):
        side = "left" if op == IMMEDIATELY_LEFT_OF else "right"
        templates = [
            ("{A} is directly to the %s of {B}." % side, f"desc_imm_{side}_directly_to"),
            ("{A} is directly %s of {B}." % side, f"desc_imm_{side}_directly"),
            ("{A} lives immediately to the %s of {B}." % side, f"desc_imm_{side}_immediately"),
            ("{A} sits directly to the %s of {B}." % side, f"desc_imm_{side}_sits"),
            ("{A} is immediately %s of {B}." % side, f"desc_imm_{side}_immediately_no_to"),
            ("{A} is located immediately to the %s of {B}." % side, f"desc_imm_{side}_located"),
            ("{A} sits immediately %s of {B}." % side, f"desc_imm_{side}_sits_no_to"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op == DISTANCE_EQ:
        assert k is not None
        m = int(k) - 1
        house_word = "house" if m == 1 else "houses"
        between_verb = "is" if m == 1 else "are"
        m_word = _NUMBER_WORDS.get(m, str(m))
        k_word = _NUMBER_WORDS.get(int(k), str(k))
        templates = [
            (
                "There %s %d %s between {A} and {B}." % (between_verb, m, house_word),
                "desc_dist_between",
            ),
            (
                "There %s %s %s between {A} and {B}." % (between_verb, m_word, house_word),
                "desc_dist_between_words",
            ),
            ("{A} is exactly %d positions away from {B}." % k, "desc_dist_exact_away"),
            (
                "{A} is exactly %s positions away from {B}." % k_word,
                "desc_dist_exact_away_words",
            ),
            ("{A} and {B} are %d positions apart." % k, "desc_dist_apart"),
            (
                "{A} and {B} are %s positions apart." % k_word,
                "desc_dist_apart_words",
            ),
            ("{A} and {B} are separated by %d %s." % (m, house_word), "desc_dist_separated"),
            (
                "{A} and {B} are separated by %s %s." % (m_word, house_word),
                "desc_dist_separated_words",
            ),
            (
                "The distance between {A} and {B} is exactly %d positions." % k,
                "desc_dist_distance_is",
            ),
            (
                "The distance between {A} and {B} is exactly %s positions." % k_word,
                "desc_dist_distance_is_words",
            ),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, int(k), tid
    if op == AT_HOUSE_1_BASED:
        assert k is not None
        templates = [
            ("{A} is in the %s house." % _ordinal(k), "desc_at_ordinal"),
            ("{A} lives in house %d." % k, "desc_at_house_num"),
            ("{A} is in position %d." % k, "desc_at_position"),
        ]
        if k == 1:
            templates.append(("{A} is in the first house.", "desc_at_first"))
        if k == n:
            templates.append(("{A} is in the last house.", "desc_at_last"))
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A), va, None, int(k), tid
    if op == NOT_AT_HOUSE_1_BASED:
        assert k is not None
        templates = [
            ("{A} is not in the %s house." % _ordinal(k), "desc_not_at_ordinal"),
            ("{A} does not live in house %d." % k, "desc_not_at_house_num"),
            ("{A} is not in position %d." % k, "desc_not_at_position"),
            ("{A} does not live in the %s house." % _ordinal(k), "desc_not_at_no_ordinal"),
        ]
        if k == 1:
            templates.append(("{A} is not in the first house.", "desc_not_at_first"))
        if k == n:
            templates.append(("{A} is not in the last house.", "desc_not_at_last"))
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A), va, None, int(k), tid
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
        variants: List[Tuple[str, str, Optional[str], str]] = []
        if ka == "drink" and kb == "name":
            variants.append((f"The {va} drinker is {vb}.", va, vb, "same_drinker_is_person"))
        if ka == "name" and kb == "drink":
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
            (f"{A} is in the same house as {B}.", va, vb, "same_in_house"),
        ])
        clue, a, b, tid = rng.choice(variants)
        return clue, a, b, None, tid
    if op == NOT_SAME_ENTITY:
        variants = []
        if ka == "drink" and kb == "name":
            variants.append((f"The {va} drinker is not {vb}.", va, vb, "not_same_drinker_not_person"))
        if ka == "name" and kb == "drink":
            variants.append((f"{va} does not drink {vb}.", va, vb, "not_same_person_no_drink"))
        if ka == "color" and kb == "drink":
            variants.append((f"The person in the {va} house does not drink {vb}.", va, vb, "not_same_color_no_drink"))
        variants.extend([
            (f"{A} is not with {B}.", va, vb, "not_same_is_not_with"),
            (f"{A} and {B} are not in the same house.", va, vb, "not_same_not_same_house"),
            (f"{A} does not share a house with {B}.", va, vb, "not_same_does_not_share"),
            (f"{A} and {B} are in different positions.", va, vb, "not_same_different_position"),
            (f"{A} does not live with {B}.", va, vb, "not_same_no_live_with"),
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
        templates = [
            ("{A} is somewhere to the %s of {B}." % side, f"any_{side}_somewhere"),
            ("{A} is to the %s of {B}." % side, f"any_{side}_is_to"),
            ("{A} sits somewhere %s of {B}." % side, f"any_{side}_sits"),
            ("{A} is positioned to the %s of {B}." % side, f"any_{side}_positioned"),
            ("{A} is located to the %s of {B}." % side, f"any_{side}_located"),
            ("{A} lives somewhere to the %s of {B}." % side, f"any_{side}_lives"),
            ("{A} is %s of {B}." % side, f"any_{side}_is_side"),
        ]
        if side == "left":
            templates.extend([
                ("{A} is before {B}.", "any_left_before"),
                ("{A} comes before {B}.", "any_left_comes_before"),
                ("{A} is located before {B}.", "any_left_before_located"),
            ])
        else:
            templates.extend([
                ("{A} is after {B}.", "any_right_after"),
                ("{A} comes after {B}.", "any_right_comes_after"),
                ("{A} is located after {B}.", "any_right_after_located"),
            ])
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op in (IMMEDIATELY_LEFT_OF, IMMEDIATELY_RIGHT_OF):
        side = "left" if op == IMMEDIATELY_LEFT_OF else "right"
        templates = [
            ("{A} is immediately to the %s of {B}." % side, f"imm_{side}_immediately"),
            ("{A} is directly to the %s of {B}." % side, f"imm_{side}_directly"),
            ("{A} sits directly to the %s of {B}." % side, f"imm_{side}_sits"),
            ("{A} is located immediately to the %s of {B}." % side, f"imm_{side}_located"),
            ("{A} is directly %s of {B}." % side, f"imm_{side}_directly_no_to"),
            ("{A} is immediately %s of {B}." % side, f"imm_{side}_immediately_no_to"),
            ("{A} lives directly to the %s of {B}." % side, f"imm_{side}_lives"),
        ]
        tmpl, tid = rng.choice(templates)
        return tmpl.format(A=A, B=B), va, vb, None, tid
    if op == DISTANCE_EQ:
        assert k is not None
        m = int(k) - 1
        house_word = "house" if m == 1 else "houses"
        between_verb = "is" if m == 1 else "are"
        m_word = _NUMBER_WORDS.get(m, str(m))
        k_word = _NUMBER_WORDS.get(int(k), str(k))
        templates = [
            ("{A} is exactly %d positions away from {B}." % k, "dist_exact_away"),
            (
                "{A} is exactly %s positions away from {B}." % k_word,
                "dist_exact_away_words",
            ),
            ("{A} and {B} are %d positions apart." % k, "dist_positions_apart"),
            (
                "{A} and {B} are %s positions apart." % k_word,
                "dist_positions_apart_words",
            ),
            (
                "There %s %d %s between {A} and {B}." % (between_verb, m, house_word),
                "dist_between_houses",
            ),
            (
                "There %s %s %s between {A} and {B}." % (between_verb, m_word, house_word),
                "dist_between_words",
            ),
            (
                "{A} and {B} are separated by %d %s." % (m, house_word),
                "dist_separated_by",
            ),
            (
                "{A} and {B} are separated by %s %s." % (m_word, house_word),
                "dist_separated_by_words",
            ),
            ("The distance between {A} and {B} is exactly %d positions." % k, "dist_distance_is"),
            (
                "The distance between {A} and {B} is exactly %s positions." % k_word,
                "dist_distance_is_words",
            ),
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


def _format_entity(header: PuzzleHeader, cat_key: str, value: str) -> str:
    if header.entity_mode() == "pair":
        return header.format_entity(cat_key, value)
    return value


def _random_failed_constraint(
    rng: random.Random,
    puzzle: Dict[str, Any],
    header: PuzzleHeader,
    correct_op: str,
    pick: Dict[str, Any],
    *,
    entity_fix: bool,
) -> Dict[str, Any]:
    cats = puzzle["cats"]
    n = int(puzzle["n_pos"])
    if entity_fix:
        op = correct_op
        ca, cb = pick["ca"], pick["cb"]
        wrong_a = rng.choice([v for v in ca["values"] if v != pick["va"]] or [pick["va"]])
        node: Dict[str, Any] = {
            "op": op,
            "a": _format_entity(header, ca["key"], wrong_a),
        }
        if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
            wrong_b = rng.choice([v for v in cb["values"] if v != pick["vb"]] or [pick["vb"]])
            node["b"] = _format_entity(header, cb["key"], wrong_b)
        if op in POSITION_TRANSLATION_OPS:
            node["k"] = int(pick.get("k") or rng.randint(1, n))
        elif op in DISTANCE_TRANSLATION_OPS:
            node["k"] = int(pick.get("k") or rng.randint(1, max(1, n - 1)))
        return node
    op = rng.choice([o for o in TRANSLATION_OPS if o != correct_op])
    c1, c2 = rng.sample(cats, 2)
    a = rng.choice(c1["values"])
    node = {"op": op, "a": _format_entity(header, c1["key"], a)}
    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        b = rng.choice(c2["values"])
        node["b"] = _format_entity(header, c2["key"], b)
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
    pair_mode = (int(idx) % 5 == 0)
    style_roll = (int(idx) * 37 + 11) % 100
    if style_roll < 3:
        style = "alias"
    elif style_roll < 62 or pair_mode:
        style = "descriptive"
    else:
        style = "legacy"
    # Mixed descriptive cues (Name + attribute clause in both orders) teach
    # canonical a=first-mentioned / b=second-mentioned ordering.
    allow_name = style == "legacy" or (
        style in ("descriptive", "alias") and rng.random() < 0.5
    )
    puzzle = _make_puzzle(
        rng, n_pos=n_pos, n_cat=n_cat, allow_name=allow_name, pair_mode=pair_mode
    )
    for _attempt in range(32):
        pick = _pick_pair(rng, puzzle, op)
        if (
            "vb" in pick
            and str(pick["va"]).casefold() == str(pick["vb"]).casefold()
        ):
            continue
        break
    if style == "alias":
        # Ensure at least one selected value has a natural alias; otherwise use
        # the normal descriptive renderer (still an unseen wording slice).
        for _ in range(10):
            ca_key = str(pick["ca"]["key"])
            cb_key = str(pick["cb"]["key"])
            va_l = str(pick["va"]).casefold()
            vb_l = str(pick["vb"]).casefold()
            if va_l in _SYNTH_ALIASES or vb_l in _SYNTH_ALIASES:
                break
            pick = _pick_pair(rng, puzzle, op)
        else:
            style = "descriptive"
    if style in ("descriptive", "alias"):
        clue, a_val, b_val, k, template_id = _render_descriptive_clue(
            rng, op, pick, puzzle
        )
        if style == "alias":
            candidates = [
                (str(pick["va"]), pick["ca"]),
                (str(pick["vb"]), pick["cb"]),
            ]
            alias_applied = False
            for orig, _cat in candidates:
                alias = _SYNTH_ALIASES.get(orig.casefold())
                if not alias or alias.casefold() == orig.casefold():
                    continue
                if alias.casefold() in {
                    str(v).casefold() for cat in puzzle["cats"] for v in cat["values"]
                }:
                    continue
                if translation.is_entity_grounded_in_clue(orig, alias):
                    continue
                replaced = re.sub(
                    r"(?i)(?<![a-z0-9])" + re.escape(orig) + r"(?![a-z0-9])",
                    alias,
                    clue,
                    count=1,
                )
                if replaced != clue:
                    clue = replaced
                    template_id = f"{template_id}_alias"
                    alias_applied = True
                    break
            if not alias_applied:
                style = "descriptive"
    else:
        clue, a_val, b_val, k, template_id = _render_clue(
            rng, op, pick, puzzle
        )
    header = _header_for(puzzle, clue)
    pair_header = header.entity_mode() == "pair"
    ca_key = str(pick["ca"]["key"])
    cb_key = str(pick["cb"]["key"])
    a_ent = header.format_entity(ca_key, a_val) if pair_header else str(a_val)
    b_ent = (
        header.format_entity(cb_key, b_val)
        if (pair_header and b_val is not None)
        else (str(b_val) if b_val is not None else None)
    )
    target = _target_json(op, a_ent, b_ent, k)
    target_obj = json.loads(target)
    repair_mode: Optional[str] = None
    if kind == "translate":
        prompt = translation.build_single_clue_prompt(header, 1)
    else:
        entity_fix = (int(idx) % 2 == 1)
        failed = _random_failed_constraint(
            rng, puzzle, header, op, pick, entity_fix=entity_fix
        )
        failed_op = str(failed["op"])
        repair_mode = "entity_fix" if entity_fix else "op_fix"
        banned_ops = (
            [failed_op] if failed_op != op else []
        )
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
            banned_ops=banned_ops,
        )
        target_obj = {
            "constraints": [
                {kk: vv for kk, vv in json.loads(target)["constraints"][0].items()}
            ]
        }
        target = json.dumps(target_obj, separators=(",", ":"))
        template_id = f"repair_{repair_mode}_{template_id}"
    entity_values = sorted(
        str(v) for cat in puzzle["cats"] for v in cat["values"]
    )
    matched = translation.matched_entity_candidates(header, clue)
    descriptive_attr_to_attr = bool(
        style in ("descriptive", "alias")
        and ca_key != "name"
        and cb_key != "name"
        and op in _RELATIONAL_OPS
    )
    word_number_distance = bool(
        op == DISTANCE_EQ and "_words" in template_id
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
            "style": style,
            "entity_mode": header.entity_mode(),
            "pair_mode": bool(pair_header),
            "matched_candidates": matched,
            "imperfect_match": bool(
                style == "alias"
                and not all(
                    e in matched
                    for e in ([a_ent] + ([b_ent] if b_ent is not None else []))
                )
            ),
            "descriptive_attribute_to_attribute": descriptive_attr_to_attr,
            "word_number_distance": word_number_distance,
            "repair_mode": repair_mode,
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
    """Held-out dev + frozen split + full ZebraLogicBench grid_mode reference."""
    from . import zebra_dataset, zebralogic_bench

    eval_set = zebra_dataset.generate_eval_dataset(
        sizes=zebra_dataset.DEFAULT_SIZES, per_size=1, validate=False
    )
    dev_clue_hashes: set[str] = set()
    dev_entity_sets: set[frozenset[str]] = set()
    dev_prompt_hashes: set[str] = set()
    for puzzle in eval_set.puzzles:
        for constraint in puzzle.constraints:
            dev_clue_hashes.add(_hash(constraint["source_clue"]))
        dev_entity_sets.add(frozenset(
            str(v) for cat in puzzle.categories for v in cat["values"]
        ))
        dev_prompt_hashes.add(_hash(puzzle.prompt))
    pool_values: set[str] = set()
    for pool in zebra_dataset._CATEGORY_POOLS.values():
        pool_values.update(_norm(v) for v in pool)
    for puzzle in eval_set.puzzles:
        for cat in puzzle.categories:
            pool_values.update(_norm(v) for v in cat["values"])

    split_clue_hashes: set[str] = set()
    split_entity_sets: set[frozenset[str]] = set()
    split_prompt_hashes: set[str] = set()
    split_path = Path(__file__).resolve().parents[1] / "eval" / "zebralogic100_split.json"
    split_records: List[Mapping[str, Any]] = []
    if split_path.is_file():
        split_records = list(
            json.loads(split_path.read_text(encoding="utf-8")).get("puzzles", [])
        )
        for rec in split_records:
            for constraint in rec.get("constraints", []):
                if constraint.get("source_clue"):
                    split_clue_hashes.add(_hash(constraint["source_clue"]))
            vals = [
                str(v)
                for cat in rec.get("categories", [])
                for v in cat.get("values", [])
            ]
            if vals:
                split_entity_sets.add(frozenset(vals))
            if rec.get("prompt"):
                split_prompt_hashes.add(_hash(rec["prompt"]))

    full_clue_hashes: set[str] = set()
    full_entity_sets: set[frozenset[str]] = set()
    full_prompt_hashes: set[str] = set()
    full_rows: Optional[List[Mapping[str, Any]]] = None
    try:
        full_rows = zebralogic_bench.load_zebralogicbench_grid_rows()
    except Exception:
        full_rows = None
    if full_rows:
        for row in full_rows:
            try:
                n_pos, categories, clues = zebralogic_bench._parse_header(row)
            except Exception:
                continue
            for clue in clues:
                full_clue_hashes.add(_hash(clue))
            vals = [str(v) for cat in categories for v in cat["values"]]
            if vals:
                full_entity_sets.add(frozenset(vals))
            rendered = zebralogic_bench.render_structured_prompt(n_pos, categories, clues)
            full_prompt_hashes.add(_hash(rendered))
    full_values: set[str] = set()
    if full_rows:
        for row in full_rows:
            try:
                _n, categories, _clues = zebralogic_bench._parse_header(row)
            except Exception:
                continue
            for cat in categories:
                full_values.update(_norm(v) for v in cat["values"])

    def _overlap_count(a: set[str], b: set[str]) -> int:
        return len(a & b)

    return {
        "dev_clue_hashes": dev_clue_hashes,
        "dev_entity_sets": dev_entity_sets,
        "dev_prompt_hashes": dev_prompt_hashes,
        "pool_values": pool_values,
        "puzzle_count": len(eval_set.puzzles),
        "split_clue_hashes": split_clue_hashes,
        "split_entity_sets": split_entity_sets,
        "split_prompt_hashes": split_prompt_hashes,
        "split_puzzle_count": len(split_records),
        "full_clue_hashes": full_clue_hashes,
        "full_entity_sets": full_entity_sets,
        "full_prompt_hashes": full_prompt_hashes,
        "full_puzzle_count": len(full_rows) if full_rows else 0,
        "full_checked": bool(full_rows),
        "full_values": full_values,
    }


def validate_zero_leakage(dataset: SynthDataset | Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Programmatically assert zero clue/entity-set/prompt overlap with refs."""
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
    clue_overlap = sorted(synthetic_clue_hashes & ref["dev_clue_hashes"])
    entity_set_overlap = sorted(
        ["|".join(sorted(s)) for s in (synthetic_entity_sets & ref["dev_entity_sets"])]
    )
    prompt_overlap = sorted(synthetic_prompt_hashes & ref["dev_prompt_hashes"])
    split_clue_overlap = sorted(synthetic_clue_hashes & ref["split_clue_hashes"])
    split_entity_overlap = sorted(
        ["|".join(sorted(s)) for s in (synthetic_entity_sets & ref["split_entity_sets"])]
    )
    split_prompt_overlap = sorted(synthetic_prompt_hashes & ref["split_prompt_hashes"])
    full_clue_overlap = sorted(synthetic_clue_hashes & ref["full_clue_hashes"])
    full_entity_overlap = sorted(
        ["|".join(sorted(s)) for s in (synthetic_entity_sets & ref["full_entity_sets"])]
    )
    full_prompt_overlap = sorted(synthetic_prompt_hashes & ref["full_prompt_hashes"])
    full_value_overlap = sorted(synthetic_values & ref["full_values"])
    # Explicit pool-level disjointness against the dev reference.
    synth_pools = {_norm(v) for pool in _CATEGORY_POOLS.values() for v in pool}
    pool_overlap = sorted(synth_pools & ref["pool_values"])
    ok = not (
        clue_overlap
        or entity_set_overlap
        or prompt_overlap
        or pool_overlap
        or split_clue_overlap
        or split_entity_overlap
        or split_prompt_overlap
        or full_clue_overlap
        or full_entity_overlap
        or full_prompt_overlap
    )
    report = {
        "ok": bool(ok),
        "eval_reference_puzzles": int(ref["puzzle_count"]),
        "split_reference_puzzles": int(ref["split_puzzle_count"]),
        "full_reference_puzzles": int(ref["full_puzzle_count"]),
        "full_corpus_checked": bool(ref["full_checked"]),
        "synthetic_examples": len(examples),
        "synthetic_values": len(synthetic_values),
        "synthetic_clue_hashes": len(synthetic_clue_hashes),
        "value_overlap_count": len(value_overlap),
        "clue_overlap_count": len(clue_overlap),
        "entity_set_overlap_count": len(entity_set_overlap),
        "prompt_overlap_count": len(prompt_overlap),
        "pool_overlap_count": len(pool_overlap),
        "split_clue_overlap_count": len(split_clue_overlap),
        "split_entity_set_overlap_count": len(split_entity_overlap),
        "split_prompt_overlap_count": len(split_prompt_overlap),
        "full_clue_overlap_count": len(full_clue_overlap),
        "full_entity_set_overlap_count": len(full_entity_overlap),
        "full_prompt_overlap_count": len(full_prompt_overlap),
        "full_value_overlap_count": len(full_value_overlap),
        "full_value_overlap_examples": full_value_overlap[:20],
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
    if total_single < 8000 or total_single > 12000:
        raise ValueError(
            f"single-clue total {total_single} must be within 8000..12000"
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
            if attempts > count * 80:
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
    style_counts: Dict[str, int] = {}
    entity_mode_counts: Dict[str, int] = {}
    repair_mode_counts: Dict[str, int] = {}
    pair_op_counts: Dict[str, int] = {}
    relational_total = 0
    descriptive_attr_total = 0
    imperfect_matches = 0
    word_number_distance = 0
    overlapping_pair_examples = 0
    for ex in examples:
        meta = ex["metadata"]
        op = str(meta["op"])
        op_counts[op] = op_counts.get(op, 0) + 1
        size = str(meta["size"])
        size_counts[size] = size_counts.get(size, 0) + 1
        style = str(meta.get("style", "legacy"))
        style_counts[style] = style_counts.get(style, 0) + 1
        mode = str(meta.get("entity_mode", "value"))
        entity_mode_counts[mode] = entity_mode_counts.get(mode, 0) + 1
        if mode == "pair":
            pair_op_counts[op] = pair_op_counts.get(op, 0) + 1
        rm = meta.get("repair_mode")
        if rm:
            repair_mode_counts[str(rm)] = repair_mode_counts.get(str(rm), 0) + 1
        if meta.get("imperfect_match"):
            imperfect_matches += 1
        if meta.get("word_number_distance"):
            word_number_distance += 1
        if mode == "pair" and ex["kind"] == "translate":
            cats = {str(c.get("name")) for c in meta.get("header_spec", {}).get("categories", [])}
            if ("animal" in cats and "pet" in cats) or (
                "color" in cats and "haircolor" in cats
            ):
                overlapping_pair_examples += 1
        if ex["kind"] == "translate" and op in _RELATIONAL_OPS:
            relational_total += 1
            if meta.get("descriptive_attribute_to_attribute"):
                descriptive_attr_total += 1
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
        "style_counts": dict(sorted(style_counts.items())),
        "entity_mode_counts": dict(sorted(entity_mode_counts.items())),
        "pair_mode_op_counts": dict(sorted(pair_op_counts.items())),
        "repair_mode_counts": dict(sorted(repair_mode_counts.items())),
        "imperfect_match_examples": int(imperfect_matches),
        "word_number_distance_examples": int(word_number_distance),
        "overlapping_pair_examples": int(overlapping_pair_examples),
        "relational_clues": int(relational_total),
        "descriptive_attribute_to_attribute_clues": int(descriptive_attr_total),
        "descriptive_attribute_to_attribute_ratio": (
            descriptive_attr_total / max(1, relational_total)
        ),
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
