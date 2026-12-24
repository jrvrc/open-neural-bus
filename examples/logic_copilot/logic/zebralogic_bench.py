"""Load / deterministically split ``allenai/ZebraLogicBench`` (``grid_mode``).

The benchmark's 1,000 public ``grid_mode`` test puzzles are parsed into the
same canonical :class:`zebra_dataset.Puzzle` representation used by the local
deterministic generator.  Clues are parsed by a deterministic template parser
covering all public clue phrasings, and each puzzle is solved/validated with
the existing ONB Z3 compiler (``unique_sat``).

Split discipline (strictly unseen, no cherry-picking):
* 4 puzzles from each of the 25 grid sizes ``2x2 .. 6x6`` = 100 puzzles;
* selection = sorted puzzle ids per size, deterministically shuffled with
  ``random.Random(seed + size_index)``, first 4 kept;
* any puzzle overlapping the 5 v1-v4 dev puzzles is excluded (programmatic
  clue/entity/prompt fingerprint check) before selection;
* leakage against all 5,000 synthetic training/validation examples is
  asserted for clue strings, full entity sets, and prompts before any GPU run.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import translation, zebra_dataset
from .compiler import solve_ast
from .policy import init_db

SCHEMA = "onb.zebralogic100_split.v1"
SOURCE_DATASET = "allenai/ZebraLogicBench"
SOURCE_CONFIG = "grid_mode"
SPLIT_SEED = 20261224
PER_SIZE = 4
ALL_SIZES: Tuple[Tuple[int, int], ...] = tuple(
    (n_pos, n_cat) for n_pos in range(2, 7) for n_cat in range(2, 7)
)
_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
}
_MONTH_ALIASES = {
    "jan": ["jan", "january"],
    "feb": ["feb", "february"],
    "mar": ["mar", "march"],
    "apr": ["apr", "april"],
    "may": ["may"],
    "jun": ["jun", "june"],
    "jul": ["jul", "july"],
    "aug": ["aug", "august"],
    "sep": ["sep", "sept", "september"],
    "sept": ["sep", "sept", "september"],
    "oct": ["oct", "october"],
    "nov": ["nov", "november"],
    "dec": ["dec", "december"],
}
_NATIONALITY_ALIASES = {
    "brit": ["brit", "british"],
    "swede": ["swede", "swedish"],
    "dane": ["dane", "danish"],
    "german": ["german"],
    "norwegian": ["norwegian"],
    "chinese": ["chinese"],
}
_SPECIAL_ALIASES = {
    "pet": ["pets"],
    "painting": ["painting", "paints"],
    "cruise": ["cruise", "cruises"],
}
_CATEGORY_CUES = {
    "HairColor": ["hair"],
    "BookGenre": ["books", "book genre"],
    "MusicGenre": ["music"],
    "PhoneModel": ["phone", "uses a", "uses an"],
    "Cigar": ["smokes", "smoker", "partial to", "cigar"],
    "HouseStyle": ["house", "home", "villa", "style"],
    "Vacation": ["vacation", "break", "trip", "retreat", "tour", "cruise"],
    "Smoothie": ["smoothie"],
    "Drink": ["drink", "drinks", "drinker"],
    "Food": ["lunch", "eats", "eating", "eater", "food"],
    "Flower": ["flower", "bouquet", "boquet", "vase", "arrangement"],
    "Children": ["child", "mother of"],
    "Mother": ["mother"],
    "Birthday": ["birthday"],
    "Education": ["degree", "diploma", "school", "attended", "education"],
    "Occupation": ["occupation", "job"],
    "Nationality": ["nationality"],
    "FavoriteSport": ["sports", "sport"],
    "Hobby": ["hobby", "hobbyist", "enjoys"],
    "Height": ["height", "tall", "short"],
    "Color": ["color"],
    "Pet": ["pet", "aquarium"],
    "Animal": ["animal", "keeps", "keeper", "enthusiast", "lover", "owner"],
    "Name": ["name"],
}


def _norm_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _hash(text: Any) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _key(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).casefold())


def _parse_header(row: Mapping[str, Any]) -> Tuple[int, List[Dict[str, Any]], List[str]]:
    sol_header = list(row["solution"]["header"])
    n_pos = int(str(row["size"]).split("*")[0])
    lines = [
        line
        for line in str(row["puzzle"]).split("\n## Clues:")[0].splitlines()
        if line.strip().startswith("- ") and ":" in line
    ]
    if len(lines) != len(sol_header) - 1:
        raise ValueError(
            f"{row['id']}: category lines {len(lines)} != solution header {len(sol_header) - 1}"
        )
    categories: List[Dict[str, Any]] = []
    for name, line in zip(sol_header[1:], lines):
        vals = re.findall(r"`([^`]+)`", line.split(":", 1)[1])
        if len(vals) != n_pos:
            raise ValueError(
                f"{row['id']}: category {name!r} has {len(vals)} values, expected {n_pos}"
            )
        categories.append({"name": str(name), "values": vals})
    clues = re.findall(r"^\d+\.\s+(.*)$", str(row["puzzle"]), flags=re.M)
    if not clues:
        raise ValueError(f"{row['id']}: no numbered clues parsed")
    return n_pos, categories, clues


def _build_alias_table(categories: Sequence[Mapping[str, Any]]) -> Dict[str, List[Tuple[str, str]]]:
    table: Dict[str, List[Tuple[str, str]]] = {}

    def add(k: str, cat: str, val: str) -> None:
        if not k:
            return
        bucket = table.setdefault(k, [])
        if (cat, val) not in bucket:
            bucket.append((cat, val))

    for cat in categories:
        cname = str(cat["name"])
        for v in cat["values"]:
            variants = {str(v)}
            vl = str(v).casefold().strip()
            if cname == "Birthday":
                variants.update(_MONTH_ALIASES.get(vl, []))
            if cname == "Nationality":
                variants.update(_NATIONALITY_ALIASES.get(vl, []))
            if vl in _SPECIAL_ALIASES:
                variants.update(_SPECIAL_ALIASES[vl])
            for base in list(variants):
                b = str(base).strip()
                if b.endswith("ies"):
                    variants.add(b[:-3] + "y")
                elif b.endswith(("ses", "xes", "zes")):
                    variants.add(b[:-2])
                elif b.endswith("s") and not b.endswith("ss"):
                    variants.add(b[:-1])
                else:
                    variants.add(b + "s")
            if cname == "Hobby" and vl == "painting":
                variants.add("paints")
            for variant in variants:
                add(_key(variant), cname, str(v))
    return table


def _parse_entity(
    phrase: str,
    table: Mapping[str, Sequence[Tuple[str, str]]],
) -> Optional[Tuple[str, str]]:
    orig = phrase.strip()
    p = re.sub(r"^\s*the\s+", "", orig, flags=re.I).strip()
    pk = _key(p)
    if not pk:
        return None
    matches: List[Tuple[int, int, str, Tuple[Tuple[str, str], ...]]] = []
    for ak, entries in table.items():
        if ak and ak in pk:
            matches.append((len(ak), -pk.find(ak), ak, tuple(entries)))
    if not matches:
        return None
    matches.sort(reverse=True)
    max_len = matches[0][0]
    candidates: List[Tuple[str, str]] = []
    for length, _negpos, _ak, entries in matches:
        if length < max_len:
            break
        for entry in entries:
            if entry not in candidates:
                candidates.append(entry)
    if len(candidates) == 1:
        return candidates[0]
    cats_in = {c for c, _ in candidates}
    low = orig.casefold()
    if cats_in == {"Animal", "Pet"}:
        if (
            "aquarium" in low
            or re.search(r"\bpet\b", low)
            or "owns a" in low
            or "owns an" in low
            or "has a" in low
            or "has an" in low
        ):
            return next((c, v) for c, v in candidates if c == "Pet")
        return next((c, v) for c, v in candidates if c == "Animal")
    if cats_in == {"Color", "HairColor"}:
        if "hair" in low:
            return next((c, v) for c, v in candidates if c == "HairColor")
        return next((c, v) for c, v in candidates if c == "Color")
    if cats_in == {"Children", "Name"}:
        if "child" in low or "mother of" in low:
            return next((c, v) for c, v in candidates if c == "Children")
        return next((c, v) for c, v in candidates if c == "Name")
    for c, v in candidates:
        for kw in _CATEGORY_CUES.get(c, []):
            if kw in low:
                return (c, v)
    return None


def _split_same_entity(
    clue: str,
    table: Mapping[str, Sequence[Tuple[str, str]]],
) -> List[Tuple[Tuple[str, str], Tuple[str, str]]]:
    solutions: List[Tuple[Tuple[str, str], Tuple[str, str]]] = []
    for match in re.finditer(r"\s+is\s+", clue):
        left = clue[: match.start()]
        right = clue[match.end() :]
        le = _parse_entity(left, table)
        re_ = _parse_entity(right, table)
        if le and re_:
            solutions.append((le, re_))
    return solutions


def _parse_clue(
    clue: str,
    table: Mapping[str, Sequence[Tuple[str, str]]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, ...]]]:
    c = clue.strip().rstrip(".")
    m = re.match(
        r"^(.*?) is (not )?in the (first|second|third|fourth|fifth|sixth) house$",
        c,
        flags=re.I,
    )
    if m:
        entity = _parse_entity(m.group(1), table)
        if entity is None:
            return None, ("unary_entity", m.group(1))
        pos = _ORDINALS[m.group(3).casefold()]
        return {
            "op": "pos_neq" if m.group(2) else "pos_eq",
            "category_a": entity[0],
            "value_a": entity[1],
            "position": pos,  # 1-based canonical position (gold_ast position_base=1)
        }, None
    m = re.match(r"^(.*?) is directly (left|right) of (.*)$", c, flags=re.I)
    if m:
        ae = _parse_entity(m.group(1), table)
        be = _parse_entity(m.group(3), table)
        if not (ae and be):
            return None, ("direct_entity", m.group(1), m.group(3))
        op = "immediately_left_of" if m.group(2).lower() == "left" else "immediately_right_of"
        return {
            "op": op,
            "category_a": ae[0],
            "value_a": ae[1],
            "category_b": be[0],
            "value_b": be[1],
        }, None
    m = re.match(r"^(.*?) is somewhere to the (left|right) of (.*)$", c, flags=re.I)
    if m:
        ae = _parse_entity(m.group(1), table)
        be = _parse_entity(m.group(3), table)
        if not (ae and be):
            return None, ("somewhere_entity", m.group(1), m.group(3))
        op = "left_of" if m.group(2).lower() == "left" else "right_of"
        return {
            "op": op,
            "category_a": ae[0],
            "value_a": ae[1],
            "category_b": be[0],
            "value_b": be[1],
        }, None
    m = re.match(r"^(.*?) and (.*?) are next to each other$", c, flags=re.I)
    if m:
        ae = _parse_entity(m.group(1), table)
        be = _parse_entity(m.group(2), table)
        if not (ae and be):
            return None, ("adjacent_entity", m.group(1), m.group(2))
        return {
            "op": "adjacent",
            "category_a": ae[0],
            "value_a": ae[1],
            "category_b": be[0],
            "value_b": be[1],
        }, None
    m = re.match(
        r"^There (?:is|are) (one|two) houses? between (.*?) and (.*)$",
        c,
        flags=re.I,
    )
    if m:
        ae = _parse_entity(m.group(2), table)
        be = _parse_entity(m.group(3), table)
        if not (ae and be):
            return None, ("between_entity", m.group(2), m.group(3))
        distance = {"one": 1, "two": 2}[m.group(1).lower()] + 1
        return {
            "op": "distance_eq",
            "category_a": ae[0],
            "value_a": ae[1],
            "category_b": be[0],
            "value_b": be[1],
            "distance": distance,
        }, None
    sols = _split_same_entity(c, table)
    if sols:
        (ca, va), (cb, vb) = sols[0]
        return {
            "op": "eq",
            "category_a": ca,
            "value_a": va,
            "category_b": cb,
            "value_b": vb,
        }, None
    return None, ("unmatched", c)


def render_structured_prompt(
    n_pos: int,
    categories: Sequence[Mapping[str, Any]],
    clues: Sequence[str],
) -> str:
    lines = [
        f"ZebraLogic puzzle with {n_pos} positions numbered 1 to {n_pos}.",
        f"There are {len(categories)} categories. Every category uses each of its {n_pos} values exactly once:",
    ]
    for cat in categories:
        lines.append(f"- {cat['name']}: {', '.join(cat['values'])}")
    lines.append("Clues:")
    for i, clue in enumerate(clues, 1):
        lines.append(f"[{i}] {clue}")
    lines.append(
        "Find the unique assignment and return the value for every category at each position."
    )
    return "\n".join(lines)


def parse_zebralogic_row(
    row: Mapping[str, Any],
    *,
    connection: Any = None,
) -> zebra_dataset.Puzzle:
    n_pos, categories, clues = _parse_header(row)
    table = _build_alias_table(categories)
    display_to_canonical = {str(c["name"]): translation._norm_key(str(c["name"])) for c in categories}
    parsed_constraints: List[Dict[str, Any]] = []
    for clue in clues:
        parsed, err = _parse_clue(clue, table)
        if parsed is None:
            raise ValueError(f"{row['id']}: cannot parse clue {clue!r}: {err}")
        canon: Dict[str, Any] = {
            "source_clue": clue,
            "op": parsed["op"],
            "category_a": display_to_canonical[parsed["category_a"]],
            "value_a": parsed["value_a"],
        }
        for key in ("category_b", "value_b"):
            if key in parsed:
                if key == "category_b":
                    canon[key] = display_to_canonical[parsed[key]]
                else:
                    canon[key] = parsed[key]
        for key in ("position", "distance"):
            if key in parsed:
                canon[key] = parsed[key]
        parsed_constraints.append(canon)

    canonical_categories = [
        {
            "name": display_to_canonical[str(cat["name"])],
            "values": list(cat["values"]),
        }
        for cat in categories
    ]
    gold_ast = {
        "num_positions": n_pos,
        "position_base": 1,
        "categories": canonical_categories,
        "constraints": parsed_constraints,
    }
    conn = connection if connection is not None else init_db(":memory:")
    own_conn = connection is None
    try:
        solved = solve_ast(gold_ast, connection=conn)
    finally:
        if own_conn:
            conn.close()
    if solved.get("status") != "unique_sat":
        raise ValueError(
            f"{row['id']}: parsed gold AST not unique_sat: "
            f"{solved.get('status')} {solved.get('diagnostic')}"
        )
    prompt = render_structured_prompt(n_pos, categories, clues)
    header = translation.parse_puzzle_header(prompt)
    # Confirm canonical names rendered by the prompt header match our AST.
    assert {c.name for c in header.categories} == {
        c["name"] for c in canonical_categories
    }
    translation_prompt = translation.build_translation_prompt(header)
    size_label = f"{n_pos}x{len(categories)}"
    return zebra_dataset.Puzzle(
        puzzle_id=str(row["id"]),
        num_positions=n_pos,
        num_categories=len(categories),
        categories=canonical_categories,
        constraints=parsed_constraints,
        prompt=prompt,
        translation_prompt=translation_prompt,
        gold_ast=gold_ast,
        solution_table=solved["solution_table"],
        seed=SPLIT_SEED,
        difficulty="small" if n_pos <= 4 else "large",
    )


def puzzle_to_split_record(
    puzzle: zebra_dataset.Puzzle,
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    record = puzzle.to_dict()
    record.update({
        "original_id": str(row["id"]),
        "source_size": str(row["size"]),
        "source_created_at": str(row.get("created_at", "")),
        "category_display_names": [str(c["name"]) for c in puzzle.categories],
        "source_prompt_hash": _hash(row["puzzle"]),
        "entity_mode": translation.parse_puzzle_header(puzzle.prompt).entity_mode(),
    })
    return record


def load_zebralogicbench_grid_rows(parquet_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    path = str(parquet_path) if parquet_path else None
    if path is None:
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                SOURCE_DATASET,
                "grid_mode/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
        except Exception:
            path = str(
                Path.home()
                / ".cache/huggingface/hub/datasets--allenai--ZebraLogicBench"
                / "snapshots/2f94a445d7079f20146f5443e2606049de8543e0"
                / "grid_mode/test-00000-of-00001.parquet"
            )
    return pq.read_table(path).to_pylist()


def _dev_reference() -> Dict[str, Any]:
    dev = zebra_dataset.generate_eval_dataset(
        sizes=zebra_dataset.DEFAULT_SIZES, per_size=1, validate=False
    )
    clue_hashes = set()
    entity_sets = set()
    prompt_hashes = set()
    for p in dev.puzzles:
        for c in p.constraints:
            clue_hashes.add(_hash(c["source_clue"]))
        entity_sets.add(frozenset(str(v) for cat in p.categories for v in cat["values"]))
        prompt_hashes.add(_hash(p.prompt))
    return {
        "puzzle_ids": [p.puzzle_id for p in dev.puzzles],
        "clue_hashes": clue_hashes,
        "entity_sets": entity_sets,
        "prompt_hashes": prompt_hashes,
    }


def select_unseen_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    per_size: int = PER_SIZE,
    seed: int = SPLIT_SEED,
) -> List[Mapping[str, Any]]:
    dev = _dev_reference()
    by_size: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        # Exclude any row whose clue/prompt/entity-set fingerprint matches the
        # 5 v1-v4 dev puzzles (programmatic; normally zero for this corpus).
        clues = re.findall(r"^\d+\.\s+(.*)$", str(row["puzzle"]), flags=re.M)
        n_pos, categories, _ = _parse_header(row)
        clue_hit = any(_hash(c) in dev["clue_hashes"] for c in clues)
        entity_set = frozenset(
            str(v) for cat in categories for v in cat["values"]
        )
        entity_hit = entity_set in dev["entity_sets"]
        prompt_hit = _hash(row["puzzle"]) in dev["prompt_hashes"]
        if clue_hit or entity_hit or prompt_hit:
            continue
        by_size[str(row["size"])].append(row)

    selected: List[Mapping[str, Any]] = []
    for si, (n_pos, n_cat) in enumerate(ALL_SIZES):
        size_key = f"{n_pos}*{n_cat}"
        candidates = sorted(by_size.get(size_key, []), key=lambda r: str(r["id"]))
        if len(candidates) < per_size:
            raise ValueError(f"size {size_key}: only {len(candidates)} unseen rows")
        rng = random.Random(int(seed) + si)
        rng.shuffle(candidates)
        selected.extend(candidates[:per_size])
    return selected


def validate_split_against_synthetic(
    puzzles: Sequence[zebra_dataset.Puzzle],
) -> Dict[str, Any]:
    from . import synth_dataset

    synth = synth_dataset.generate_synthetic_dataset(validate=False)
    synth_examples = list(synth.examples)
    synth_clue_hashes = set()
    synth_entity_sets = set()
    synth_prompt_hashes = set()
    synth_values = set()
    for ex in synth_examples:
        meta = ex.get("metadata") or {}
        clue = str(meta.get("clue_text", ""))
        if clue:
            synth_clue_hashes.add(_hash(clue))
        vals = [str(v) for v in meta.get("entity_values", [])]
        synth_values.update(_norm_text(v) for v in vals)
        if vals:
            synth_entity_sets.add(frozenset(vals))
        synth_prompt_hashes.add(_hash(ex.get("prompt", "")))
    synth_pools = {
        _norm_text(v)
        for pool in synth_dataset._CATEGORY_POOLS.values()
        for v in pool
    }

    real_clue_hashes = set()
    real_entity_sets = set()
    real_prompt_hashes = set()
    real_values = set()
    for p in puzzles:
        for c in p.constraints:
            real_clue_hashes.add(_hash(c["source_clue"]))
        vals = [str(v) for cat in p.categories for v in cat["values"]]
        real_values.update(_norm_text(v) for v in vals)
        real_entity_sets.add(frozenset(vals))
        real_prompt_hashes.add(_hash(p.prompt))

    clue_overlap = sorted(real_clue_hashes & synth_clue_hashes)
    entity_overlap = sorted(
        "|".join(sorted(s)) for s in (real_entity_sets & synth_entity_sets)
    )
    prompt_overlap = sorted(real_prompt_hashes & synth_prompt_hashes)
    value_overlap = sorted(real_values & synth_values)
    pool_overlap = sorted(real_values & synth_pools)
    dev = _dev_reference()
    dev_clue_overlap = sorted(real_clue_hashes & dev["clue_hashes"])
    dev_entity_overlap = sorted(
        "|".join(sorted(s)) for s in (real_entity_sets & dev["entity_sets"])
    )
    dev_prompt_overlap = sorted(real_prompt_hashes & dev["prompt_hashes"])
    report = {
        "ok": not (
            clue_overlap
            or entity_overlap
            or prompt_overlap
            or dev_clue_overlap
            or dev_entity_overlap
            or dev_prompt_overlap
        ),
        "synthetic_examples": len(synth_examples),
        "real_puzzles": len(puzzles),
        "clue_string_overlap_count": len(clue_overlap),
        "entity_set_overlap_count": len(entity_overlap),
        "prompt_overlap_count": len(prompt_overlap),
        "value_overlap_count": len(value_overlap),
        "value_overlap_examples": value_overlap[:20],
        "pool_overlap_count": len(pool_overlap),
        "pool_overlap_examples": pool_overlap[:20],
        "dev_puzzle_ids_excluded": dev["puzzle_ids"],
        "dev_clue_overlap_count": len(dev_clue_overlap),
        "dev_entity_set_overlap_count": len(dev_entity_overlap),
        "dev_prompt_overlap_count": len(dev_prompt_overlap),
    }
    return report


def build_split(
    *,
    parquet_path: Optional[str | Path] = None,
    seed: int = SPLIT_SEED,
    per_size: int = PER_SIZE,
) -> Dict[str, Any]:
    rows = load_zebralogicbench_grid_rows(parquet_path)
    selected = select_unseen_split(rows, per_size=per_size, seed=seed)
    connection = init_db(":memory:")
    try:
        puzzles = [
            parse_zebralogic_row(row, connection=connection) for row in selected
        ]
    finally:
        connection.close()
    leakage = validate_split_against_synthetic(puzzles)
    if not leakage["ok"]:
        raise ValueError(f"split failed zero-leakage assertions: {leakage}")
    records = [
        puzzle_to_split_record(p, row) for p, row in zip(puzzles, selected)
    ]
    return {
        "schema": SCHEMA,
        "source_dataset": SOURCE_DATASET,
        "source_config": SOURCE_CONFIG,
        "source_split": "test",
        "seed": int(seed),
        "per_size": int(per_size),
        "selection": (
            "sorted puzzle ids per grid size (2x2..6x6), deterministic "
            "random.Random(seed + size_index).shuffle, first per_size; dev "
            "clue/entity/prompt overlap excluded programmatically"
        ),
        "stats": {
            "total": len(records),
            "by_size": dict(
                sorted(collections.Counter(r["size_label"] for r in records).items())
            ),
            "by_entity_mode": dict(
                sorted(collections.Counter(r["entity_mode"] for r in records).items())
            ),
        },
        "leakage": leakage,
        "puzzles": records,
    }


def load_split_puzzles(path: str | Path) -> Tuple[Dict[str, Any], List[zebra_dataset.Puzzle]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    puzzles: List[zebra_dataset.Puzzle] = []
    for rec in data["puzzles"]:
        puzzles.append(
            zebra_dataset.Puzzle(
                puzzle_id=str(rec["puzzle_id"]),
                num_positions=int(rec["num_positions"]),
                num_categories=int(rec["num_categories"]),
                categories=list(rec["categories"]),
                constraints=list(rec["constraints"]),
                prompt=str(rec["prompt"]),
                translation_prompt=str(rec["translation_prompt"]),
                gold_ast=dict(rec["gold_ast"]),
                solution_table=list(rec["solution_table"]),
                seed=int(rec.get("seed", SPLIT_SEED)),
                difficulty=str(rec.get("difficulty", "medium")),
            )
        )
    return data, puzzles


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--per-size", type=int, default=PER_SIZE)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    split = build_split(
        parquet_path=args.parquet, seed=args.seed, per_size=args.per_size
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    payload = {
        "schema": split["schema"],
        "stats": split["stats"],
        "leakage": split["leakage"],
        "out": str(args.out) if args.out else None,
    }
    if args.summary_only:
        payload["puzzle_ids"] = [p["puzzle_id"] for p in split["puzzles"]]
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
