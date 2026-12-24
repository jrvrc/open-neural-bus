"""Compact, per-puzzle constrained-JSON translation layer for Logic Copilot.

The frozen ~1.5B host previously had to re-emit the entire ``categories`` table
and quote every clue verbatim in ``source_clue``.  That produced long outputs
(1,300+ tokens / truncation on 5x6) and hallucinated ``(category, value)``
pairs.  This module moves all puzzle bookkeeping into deterministic Python:

* :func:`parse_puzzle_header` parses ``num_positions``, categories/values and
  pre-numbered clues directly from the structured puzzle prompt;
* :func:`build_translation_schema` compiles a compact XGrammar-friendly JSON
  schema **per puzzle** with strict ``enum`` constraints over every valid
  ``"Category:value"`` entity pair and over valid clue ids ``cid``;
* :func:`build_translation_prompt` renders a short instruction block with
  ``[1] ...`` pre-numbered clues and explicit operator examples;
* :func:`normalize_compact_ast` deterministically attaches the parsed category
  table, maps ``cid -> source_clue`` and normalizes 1-based house positions to
  0-indexed positions before the canonical AST reaches the Z3 compiler.

The canonical verifier AST (``source_clue`` first, full categories table) is
unchanged; this module only governs the model-facing translation contract.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb.backends.constrained_json import SchemaTemplate

TRANSLATION_SCHEMA_VERSION = "onb.logic_translation.v3_compact_cid_enum_symmetric"
TRANSLATION_SCHEMA_ID = "https://open-neural-bus.dev/schemas/logic_translation.v3.json"
PER_CLUE_SCHEMA_VERSION = "onb.logic_translation.v4_per_clue_micro"
PER_CLUE_SCHEMA_ID = "https://open-neural-bus.dev/schemas/logic_translation.v4.json"

# Operator names chosen to be self-explanatory to a small frozen host.
SAME_ENTITY = "same_entity"
NOT_SAME_ENTITY = "not_same_entity"
ADJACENT = "adjacent"
ANYWHERE_LEFT_OF = "anywhere_left_of"
ANYWHERE_RIGHT_OF = "anywhere_right_of"
IMMEDIATELY_LEFT_OF = "immediately_left_of"
IMMEDIATELY_RIGHT_OF = "immediately_right_of"
DISTANCE_EQ = "distance_eq"
AT_HOUSE_1_BASED = "at_house_1_based"
NOT_AT_HOUSE_1_BASED = "not_at_house_1_based"

TRANSLATION_OPS: Tuple[str, ...] = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
    DISTANCE_EQ,
    AT_HOUSE_1_BASED,
    NOT_AT_HOUSE_1_BASED,
)
BINARY_TRANSLATION_OPS: Tuple[str, ...] = (
    SAME_ENTITY,
    NOT_SAME_ENTITY,
    ADJACENT,
    ANYWHERE_LEFT_OF,
    ANYWHERE_RIGHT_OF,
    IMMEDIATELY_LEFT_OF,
    IMMEDIATELY_RIGHT_OF,
)
DISTANCE_TRANSLATION_OPS: Tuple[str, ...] = (DISTANCE_EQ,)
POSITION_TRANSLATION_OPS: Tuple[str, ...] = (
    AT_HOUSE_1_BASED,
    NOT_AT_HOUSE_1_BASED,
)

TRANSLATION_TO_CANONICAL: Dict[str, str] = {
    SAME_ENTITY: "eq",
    NOT_SAME_ENTITY: "neq",
    ADJACENT: "adjacent",
    ANYWHERE_LEFT_OF: "left_of",
    ANYWHERE_RIGHT_OF: "right_of",
    IMMEDIATELY_LEFT_OF: "immediately_left_of",
    IMMEDIATELY_RIGHT_OF: "immediately_right_of",
    DISTANCE_EQ: "distance_eq",
    AT_HOUSE_1_BASED: "pos_eq",
    NOT_AT_HOUSE_1_BASED: "pos_neq",
}
CANONICAL_TO_TRANSLATION: Dict[str, str] = {
    v: k for k, v in TRANSLATION_TO_CANONICAL.items()
}

# Tolerated legacy/alias operator tokens mapped into the compact vocabulary.
_OP_ALIASES: Dict[str, str] = {
    "eq": SAME_ENTITY,
    "neq": NOT_SAME_ENTITY,
    "left_of": ANYWHERE_LEFT_OF,
    "right_of": ANYWHERE_RIGHT_OF,
    "pos_eq": AT_HOUSE_1_BASED,
    "pos_neq": NOT_AT_HOUSE_1_BASED,
    "at_house": AT_HOUSE_1_BASED,
    **{op: op for op in TRANSLATION_OPS},
}

_POS_HEADER_RE = re.compile(
    r"puzzle\s+with\s+(\d+)\s+positions\s+numbered\s+1\s+to\s+(\d+)",
    re.IGNORECASE,
)
_CAT_LINE_RE = re.compile(r"^\s*-\s*([A-Za-z][A-Za-z0-9_ ]*?)\s*:\s*(.+?)\s*$")
_CLUE_LINE_RE = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)\.)\s+(.*\S)\s*$")


class HeaderParseError(ValueError):
    """Raised when a prompt lacks a deterministically parseable puzzle header."""


class TranslationError(ValueError):
    """Structured compact-translation validation error."""

    def __init__(
        self,
        code: str,
        message: str,
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details or {})

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class CategorySpec:
    name: str          # canonical category name used by compiler/truth table
    display_name: str  # exact label shown in the prompt/header
    values: Tuple[str, ...]


@dataclass(frozen=True)
class PuzzleHeader:
    num_positions: int
    position_base: int
    categories: Tuple[CategorySpec, ...]
    clues: Tuple[str, ...]
    raw_prompt: str = ""
    source: str = "header"

    def category_map(self) -> Dict[str, CategorySpec]:
        return {cat.name: cat for cat in self.categories}

    def entity_pairs(self) -> List[str]:
        """Exact valid ``"Category:value"`` pairs for this header."""
        return [
            f"{cat.display_name}:{value}"
            for cat in self.categories
            for value in cat.values
        ]

    def entity_mode(self) -> str:
        """Use bare entity values when globally unique, else Category:value pairs."""
        all_values = [value for cat in self.categories for value in cat.values]
        keys = [_norm_key(value) for value in all_values]
        if (
            len(keys) == len(set(keys))
            and all(":" not in value and "=" not in value for value in all_values)
        ):
            return "value"
        return "pair"

    def entity_strings(self) -> List[str]:
        """Strict enum strings used by the per-puzzle translation schema."""
        if self.entity_mode() == "value":
            return [value for cat in self.categories for value in cat.values]
        return self.entity_pairs()

    def format_entity(self, canonical_name: str, value: str) -> str:
        if self.entity_mode() == "value":
            return str(value)
        return f"{self.display_for(canonical_name)}:{value}"

    def display_for(self, canonical_name: str) -> str:
        for cat in self.categories:
            if cat.name == canonical_name:
                return cat.display_name
        return canonical_name

    def cid_for_clue(self, clue: str) -> Optional[int]:
        normalized = _norm_text(clue)
        for idx, candidate in enumerate(self.clues, 1):
            if _norm_text(candidate) == normalized:
                return idx
        return None


def _norm_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _norm_key(text: Any) -> str:
    return re.sub(r"[\s\-]+", "_", _norm_text(text))


# ---------------------------------------------------------------------------
# Deterministic clue-entity grounding
# ---------------------------------------------------------------------------
#
# Small frozen hosts frequently hallucinate a ``Name`` value when a clue
# describes an entity via an attribute phrase ("The person who uses a Pixel
# 9 ...", "The person whose birthday is in April ...").  These helpers are
# pure/deterministic and shared by synthetic training data generation, the
# single-clue prompt builder, and the controller's pre-Z3 grounding guard.

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TOKEN_ALIASES: Dict[str, str] = {
    "children": "child",
    "kids": "child",
    "persons": "person",
    # Months (short forms used by the real corpus).
    "jan": "january", "january": "january",
    "feb": "february", "february": "february",
    "mar": "march", "march": "march",
    "apr": "april", "april": "april",
    "may": "may",
    "jun": "june", "june": "june",
    "jul": "july", "july": "july",
    "aug": "august", "august": "august",
    "sep": "september", "sept": "september", "september": "september",
    "oct": "october", "october": "october",
    "nov": "november", "november": "november",
    "dec": "december", "december": "december",
    # Nationality short/long forms.
    "brit": "british", "british": "british",
    "swede": "swedish", "swedish": "swedish",
    "dane": "danish", "danish": "danish",
    "spaniard": "spanish", "spanish": "spaniard",
}

# Generic category cue words used only to disambiguate pair-mode duplicates
# (e.g. Pet:cat vs Animal:cat when both values occur in the same puzzle).
_CATEGORY_HINT_WORDS: Dict[str, Tuple[str, ...]] = {
    "name": ("name", "named"),
    "haircolor": ("hair",),
    "color": ("color", "house"),
    "pet": ("pet", "has", "owns"),
    "animal": ("animal", "keeps", "keeper", "lover", "owner"),
    "mother": ("mother",),
    "children": ("child", "children", "mother", "father", "parent", "named"),
    "child": ("child", "children", "mother", "father", "parent", "named"),
    "birthday": ("birthday", "born"),
    "phonemodel": ("phone", "uses"),
    "carmodel": ("car", "owns", "drives"),
    "favoritesport": ("sport", "plays", "loves"),
    "musicgenre": ("music", "loves"),
    "bookgenre": ("book", "books", "reads", "genre"),
    "occupation": ("job", "works", "occupation"),
    "hobby": ("hobby", "enjoys", "enthusiast"),
    "drink": ("drink", "drinks", "drinker"),
    "food": ("food", "eats", "eating", "eater", "loves"),
    "flower": ("flower", "flowers", "bouquet", "vase", "arrangement"),
    "vacation": (
        "vacation", "vacations", "trip", "trips", "break", "breaks",
        "retreat", "retreats",
    ),
    "education": ("degree", "diploma", "credential", "school", "education"),
    "height": ("height", "tall", "short", "stature", "build"),
    "cigar": ("smokes", "smoker", "cigar", "partial"),
    "housestyle": ("house", "home", "style"),
    "smoothie": ("smoothie", "smoothies"),
    "animal": ("animal", "owner", "enthusiast", "lover", "keeper", "keeps"),
    "pet": ("pet", "owns", "has"),
    "child": ("child", "children", "mother", "father", "parent", "named"),
    "color": ("color", "house", "loves", "lover", "favorite"),
    "haircolor": ("hair",),
    "musicgenre": ("music", "loves", "prefers", "fan"),
    "bookgenre": ("book", "books", "reads", "genre"),
}


def _tokenize_text_all(text: Any) -> List[str]:
    s = str(text or "").casefold().replace("'", "").replace("\u2019", "")
    # Include both split and joined forms for hyphenated tokens: "F-150" ->
    # f, 150, f150; "hip-hop" -> hip, hop, hiphop.
    joined = re.sub(r"(?<=[a-z0-9])[_-](?=[a-z0-9])", "", s)
    tokens = _TOKEN_RE.findall(s)
    tokens.extend(_TOKEN_RE.findall(joined))
    return tokens


def _tokenize_text(text: Any) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for tok in _tokenize_text_all(text):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _canonical_token(token: str) -> str:
    t = str(token or "").casefold()
    if t in _TOKEN_ALIASES:
        t = _TOKEN_ALIASES[t]
    if len(t) > 3:
        if t.endswith("ies") and len(t) > 4:
            t = t[:-3] + "y"
        elif t.endswith(("ches", "shes", "xes", "zes", "sses")) and len(t) > 4:
            t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    return _TOKEN_ALIASES.get(t, t)


def _token_matches(left: str, right: str) -> bool:
    a = _canonical_token(left)
    b = _canonical_token(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if (
        min(len(a), len(b)) >= 4
        and max(len(a), len(b)) - min(len(a), len(b)) <= 2
        and (a.startswith(b) or b.startswith(a))
    ):
        return True
    lcp = 0
    for x, y in zip(a, b):
        if x != y:
            break
        lcp += 1
    return (
        min(len(a), len(b)) >= 5
        and lcp >= 5
        and abs(len(a) - len(b)) <= 3
    )


_CLUE_MATCH_STOPWORDS = {"person", "people"}


def _matchable_clue_tokens(clue_tokens: Sequence[str]) -> List[str]:
    return [
        tok for tok in clue_tokens
        if _canonical_token(tok) not in _CLUE_MATCH_STOPWORDS
    ]


def _value_matches_tokens(value: str, clue_tokens: Sequence[str]) -> bool:
    value_tokens = _tokenize_text(value)
    usable = _matchable_clue_tokens(clue_tokens)
    if not value_tokens or not usable:
        return False
    for vtoken in value_tokens:
        if not any(_token_matches(vtoken, ctok) for ctok in usable):
            return False
    return True


def _entity_value_part(entity: str) -> str:
    text = str(entity or "").strip()
    if ":" in text:
        return text.split(":", 1)[1].strip()
    if "=" in text:
        return text.split("=", 1)[1].strip()
    return text


def is_entity_grounded_in_clue(entity: str, clue: str) -> bool:
    """Pure lexical/token-overlap grounding check (case/plural/stem tolerant)."""
    value = _entity_value_part(entity)
    return _value_matches_tokens(value, _tokenize_text(clue))


def _category_strong_cue_tokens(header: PuzzleHeader, cat: CategorySpec) -> List[str]:
    """Category-name/display cues (stronger than generic verb hints)."""
    if _norm_key(cat.name) == "haircolor" or _norm_key(cat.display_name) == "haircolor":
        return ["hair"]
    words: List[str] = []
    # Split CamelCase display names (HairColor -> Hair Color).
    display_spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", cat.display_name)
    for source in (cat.name, display_spaced):
        words.extend(_tokenize_text(source))
    return words


def _category_cue_tokens(header: PuzzleHeader, cat: CategorySpec) -> List[str]:
    words = list(_category_strong_cue_tokens(header, cat))
    for key in (cat.name, _norm_key(cat.display_name)):
        for word in _CATEGORY_HINT_WORDS.get(key, ()):
            if word not in words:
                words.append(word)
    return words


def _value_match_detail(
    value: str,
    clue_tokens: Sequence[str],
) -> Tuple[List[int], int]:
    """Ordered clue-token indices matching ``value`` tokens + exact-hit count.

    Multi-token values match sequentially (so ``blue master`` anchors its
    ``master`` token after ``blue`` rather than reusing an earlier mention).
    Exact canonical token matches are preferred over fuzzy stem matches.
    """
    value_tokens = _tokenize_text(value)
    usable = _matchable_clue_tokens(clue_tokens)
    if not value_tokens or not usable:
        return [], 0
    clue_canon = [_canonical_token(t) for t in usable]
    out: List[int] = []
    exact_hits = 0
    start = 0
    for vtoken in value_tokens:
        cv = _canonical_token(vtoken)
        exact_idx: Optional[int] = None
        for idx in range(start, len(usable)):
            if clue_canon[idx] == cv:
                exact_idx = idx
                break
        if exact_idx is not None:
            out.append(exact_idx)
            exact_hits += 1
            start = exact_idx + 1
            continue
        found: Optional[int] = None
        for idx in range(start, len(usable)):
            if _token_matches(vtoken, usable[idx]):
                found = idx
                break
        if found is None:
            return [], 0
        out.append(found)
        start = found + 1
    return out, exact_hits


def _value_match_positions(
    value: str,
    clue_tokens: Sequence[str],
) -> List[int]:
    return _value_match_detail(value, clue_tokens)[0]


def _drop_contained_candidates(
    matched: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Drop less-specific candidates subsumed by a longer match.

    Example: clue "very short" matches both ``short`` and ``very short``;
    ``doctorate`` matches both ``doctor`` and ``doctorate``; ``boba tea``
    matches both ``tea`` and ``boba tea``.  Keep only the longest/most specific
    candidate when the shorter match occupies the same clue span.
    """
    keep: List[Mapping[str, Any]] = []
    for i, item in enumerate(matched):
        pos_i = set(int(p) for p in item["positions"])
        if not pos_i:
            continue
        tok_i = _tokenize_text(str(item["value"]))
        key_i = (
            int(item.get("exact_hits", 0)),
            len(tok_i),
            len(_norm_text(str(item["value"]))),
        )
        drop = False
        for j, other in enumerate(matched):
            if i == j:
                continue
            pos_j = set(int(p) for p in other["positions"])
            if not pos_j:
                continue
            if pos_i < pos_j:
                drop = True
                break
            if pos_i == pos_j:
                tok_j = _tokenize_text(str(other["value"]))
                key_j = (
                    int(other.get("exact_hits", 0)),
                    len(tok_j),
                    len(_norm_text(str(other["value"]))),
                )
                if key_j > key_i:
                    drop = True
                    break
        if not drop:
            keep.append(item)
    return keep


def matched_entity_candidates(header: PuzzleHeader, clue: str) -> List[str]:
    """Return valid puzzle entity strings that lexically occur in ``clue``.

    Matching is case-insensitive and tolerant of punctuation, simple English
    plurals/verb inflections, token stems, and a small set of month/nationality
    aliases.  Candidate order follows first mention in the clue (ties keep the
    puzzle entity-table order), matching the canonical ``a``/``b`` operand
    order (first-mentioned entity is ``a``).  Less-specific substring matches
    (``short`` inside ``very short``, ``tea`` inside ``boba tea``) are dropped
    when a longer candidate covers the same clue tokens.
    """
    clue_tokens = _matchable_clue_tokens(_tokenize_text_all(clue))
    if not clue_tokens:
        return []
    mode = header.entity_mode()
    matched: List[Dict[str, Any]] = []
    order = 0
    for cat in header.categories:
        for value in cat.values:
            positions, exact_hits = _value_match_detail(value, clue_tokens)
            if not positions:
                continue
            matched.append({
                "category": cat,
                "value": value,
                "rendered": (
                    f"{cat.display_name}:{value}" if mode == "pair" else value
                ),
                "positions": positions,
                "exact_hits": exact_hits,
                "order": order,
            })
            order += 1
    if mode == "pair" and matched:
        # Disambiguate identical values across categories with category cues
        # present in the clue (e.g. "hair" for HairColor, "pet" vs "owner" for
        # Pet vs Animal).  When multiple categories have cues (e.g. "keeps a
        # pet bird"), prefer the cue closest to the value mention.
        by_value: Dict[str, List[Dict[str, Any]]] = {}
        for item in matched:
            by_value.setdefault(str(item["value"]), []).append(item)
        filtered: List[Dict[str, Any]] = []
        canonical_clue = {_canonical_token(t) for t in clue_tokens}
        for value, items in by_value.items():
            if len(items) <= 1:
                filtered.extend(items)
                continue
            cue_scored: List[Tuple[int, int, Dict[str, Any]]] = []
            for item in items:
                cat = item["category"]
                strong_tokens = _category_strong_cue_tokens(header, cat)
                strong_positions = [
                    idx
                    for idx, ct in enumerate(clue_tokens)
                    if any(_token_matches(ct, word) for word in strong_tokens)
                ]
                cue_tokens = _category_cue_tokens(header, cat)
                hit_positions = [
                    idx
                    for idx, ct in enumerate(clue_tokens)
                    if any(_token_matches(ct, word) for word in cue_tokens)
                ]
                if not hit_positions:
                    continue
                value_positions = [int(p) for p in item["positions"]]
                dist = min(
                    abs(hit - vpos)
                    for hit in hit_positions
                    for vpos in value_positions
                )
                strong_flag = 1 if strong_positions else 0
                cue_scored.append((dist, strong_flag, item))
            if cue_scored:
                best_dist = min(d for d, _, _ in cue_scored)
                pool = [
                    (s, item) for d, s, item in cue_scored if d == best_dist
                ]
                best_strong = max(s for s, _ in pool)
                filtered.extend(
                    item for s, item in pool if s == best_strong
                )
                continue
            # Generic fallbacks for common ZebraLogic duplicate pairs.
            cat_names = {
                _norm_key(str(it["category"].name)) for it in items
            }
            if {"name", "children"} <= cat_names and not (
                {"child", "children", "mother", "father", "parent"} & canonical_clue
            ):
                filtered.extend(
                    it for it in items
                    if _norm_key(str(it["category"].name)) == "name"
                )
            elif {"color", "haircolor"} <= cat_names and "hair" not in canonical_clue:
                filtered.extend(
                    it for it in items
                    if _norm_key(str(it["category"].name)) == "color"
                )
            else:
                filtered.extend(items)
        matched = filtered
    matched = _drop_contained_candidates(matched)
    matched.sort(
        key=lambda item: (
            min(int(p) for p in item["positions"]),
            int(item["order"]),
        )
    )
    out: List[str] = []
    for item in matched:
        rendered = str(item["rendered"])
        if rendered not in out:
            out.append(rendered)
    return out


def build_matched_candidates_line(header: PuzzleHeader, clue: str) -> str:
    """Single shared hint line inserted into train + inference prompts."""
    matched = matched_entity_candidates(header, clue)
    payload = json.dumps(matched, ensure_ascii=False, separators=(",", ":"))
    suffix = (
        " (if empty or incomplete, fall back to the full entity table above)"
    )
    return f"Matched candidates in clue: {payload}{suffix}"


def grounding_issues_for_constraints(
    header: PuzzleHeader,
    constraints: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Flag emitted a/b entities with zero lexical overlap with their clue.

    Only flags when the clue has at least one matched candidate that the
    constraint does not use, so deliberately imperfect aliases (empty hint)
    remain repairable through the full entity table instead of hard-failing.
    """
    by_cid: Dict[int, List[Mapping[str, Any]]] = {}
    for node in constraints:
        try:
            cid = int(node.get("cid", -1))
        except (TypeError, ValueError):
            continue
        if 1 <= cid <= len(header.clues):
            by_cid.setdefault(cid, []).append(node)
    issues: List[Dict[str, Any]] = []
    for cid, nodes in sorted(by_cid.items()):
        clue = header.clues[cid - 1]
        matched = matched_entity_candidates(header, clue)
        if not matched:
            continue
        used = {
            str(node.get(field))
            for node in nodes
            for field in ("a", "b")
            if node.get(field) is not None
        }
        unused = [m for m in matched if m not in used]
        if not unused:
            continue
        for node in nodes:
            for field in ("a", "b"):
                if field not in node:
                    continue
                entity = str(node.get(field, ""))
                if is_entity_grounded_in_clue(entity, clue):
                    continue
                issues.append({
                    "cid": cid,
                    "field": field,
                    "entity": entity,
                    "clue": clue,
                    "matched_candidates": list(matched),
                    "unused_matched_candidates": list(unused),
                })
    return issues


def ungrounded_cids(
    header: PuzzleHeader,
    constraints: Sequence[Mapping[str, Any]],
) -> List[int]:
    return sorted({
        int(issue["cid"])
        for issue in grounding_issues_for_constraints(header, constraints)
    })


def _parse_header_lines(
    prompt: str,
    *,
    fallback_num_positions: Optional[int] = None,
    fallback_categories: Optional[Sequence[Mapping[str, Any]]] = None,
) -> PuzzleHeader:
    text = str(prompt or "")
    lines = text.splitlines()
    num_positions: Optional[int] = None
    m_pos = _POS_HEADER_RE.search(text)
    if m_pos:
        a, b = int(m_pos.group(1)), int(m_pos.group(2))
        if a != b:
            raise HeaderParseError(
                f"inconsistent position range {a}..{b} in puzzle header"
            )
        num_positions = a
    elif fallback_num_positions is not None:
        num_positions = int(fallback_num_positions)

    raw_categories: List[Tuple[str, List[str]]] = []
    clues: List[str] = []
    in_clues = False
    for line in lines:
        stripped = line.strip()
        if _norm_text(stripped).rstrip(":") == "clues":
            in_clues = True
            continue
        if not in_clues:
            m_cat = _CAT_LINE_RE.match(line)
            if m_cat:
                label = m_cat.group(1).strip()
                values = [
                    item.strip()
                    for item in m_cat.group(2).split(",")
                    if item.strip()
                ]
                if values:
                    raw_categories.append((label, values))
            continue
        m_clue = _CLUE_LINE_RE.match(line)
        if m_clue:
            clue_text = m_clue.group(3).strip()
            if clue_text:
                clues.append(clue_text)

    if not raw_categories and fallback_categories:
        for cat in fallback_categories:
            if not isinstance(cat, Mapping):
                continue
            label = str(cat.get("name", "")).strip()
            vals = [str(v).strip() for v in cat.get("values", []) if str(v).strip()]
            if label and vals:
                raw_categories.append((label, vals))

    if num_positions is None and raw_categories:
        lengths = {len(vals) for _, vals in raw_categories}
        if len(lengths) == 1:
            num_positions = next(iter(lengths))

    if not num_positions or num_positions < 2:
        raise HeaderParseError("could not parse num_positions >= 2 from puzzle prompt")
    if not raw_categories:
        raise HeaderParseError("could not parse categories/values from puzzle prompt")
    if not clues:
        raise HeaderParseError("could not parse numbered clues from puzzle prompt")

    categories: List[CategorySpec] = []
    seen_names: set[str] = set()
    seen_values: set[str] = set()
    for label, values in raw_categories:
        canonical = _norm_key(label)
        if canonical in seen_names:
            raise HeaderParseError(f"duplicate category {label!r} in puzzle header")
        if len(values) != num_positions:
            raise HeaderParseError(
                f"category {label!r} has {len(values)} values but num_positions={num_positions}"
            )
        cleaned: List[str] = []
        for value in values:
            if value in cleaned:
                raise HeaderParseError(
                    f"category {label!r} has duplicate value {value!r}"
                )
            cleaned.append(value)
        # Entity pairs use the display label; values stay exact.
        categories.append(
            CategorySpec(name=canonical, display_name=label, values=tuple(cleaned))
        )
        seen_names.add(canonical)
        seen_values.update(_norm_key(v) for v in cleaned)

    return PuzzleHeader(
        num_positions=int(num_positions),
        position_base=1,
        categories=tuple(categories),
        clues=tuple(clues),
        raw_prompt=text,
        source="header",
    )


def parse_puzzle_header(
    prompt: str,
    *,
    fallback_num_positions: Optional[int] = None,
    fallback_categories: Optional[Sequence[Mapping[str, Any]]] = None,
) -> PuzzleHeader:
    """Deterministically parse a structured ZebraLogic prompt header.

    The structured header is expected for evaluation puzzles.  ``fallback_*``
    parameters support callers that already hold the parsed puzzle spec; if
    the prompt truly lacks a structured header and no fallback is supplied,
    :class:`HeaderParseError` is raised (a model-backed header extractor can
    be layered by the caller as a last-resort fallback).
    """
    try:
        return _parse_header_lines(
            prompt,
            fallback_num_positions=fallback_num_positions,
            fallback_categories=fallback_categories,
        )
    except HeaderParseError:
        # Fallback: allow a header that starts with the categories block and
        # numbered clues without the leading position sentence.
        lines = str(prompt or "").splitlines()
        clues: List[str] = []
        cats: List[Dict[str, Any]] = []
        in_clues = False
        for line in lines:
            stripped = line.strip()
            if _norm_text(stripped).rstrip(":") == "clues":
                in_clues = True
                continue
            if not in_clues:
                m_cat = _CAT_LINE_RE.match(line)
                if m_cat:
                    vals = [v.strip() for v in m_cat.group(2).split(",") if v.strip()]
                    if vals:
                        cats.append({"name": m_cat.group(1).strip(), "values": vals})
                continue
            m_clue = _CLUE_LINE_RE.match(line)
            if m_clue:
                clues.append(m_clue.group(3).strip())
        if cats and clues:
            return _parse_header_lines(
                "ZebraLogic puzzle with "
                f"{len(cats[0]['values'])} positions numbered 1 to "
                f"{len(cats[0]['values'])}.\n"
                "Clues:\n" + "\n".join(f"[{i}] {c}" for i, c in enumerate(clues, 1)),
            )
        raise


def number_clues(header: PuzzleHeader) -> List[str]:
    return [f"[{i}] {clue}" for i, clue in enumerate(header.clues, 1)]


def build_translation_prompt(header: PuzzleHeader) -> str:
    """Compact model prompt with ``[cid]`` clue numbering and op examples."""
    lines = [
        f"ZebraLogic puzzle with {header.num_positions} positions numbered 1 to {header.num_positions}.",
        f"There are {len(header.categories)} categories. Every category uses each of its {header.num_positions} values exactly once:",
    ]
    for cat in header.categories:
        lines.append(f"- {cat.display_name}: {', '.join(cat.values)}")
    lines.append("Clues (the number in brackets is cid):")
    lines.extend(number_clues(header))
    mode = header.entity_mode()
    if mode == "value":
        entity_rule = "exact entity value from the categories, e.g. \"red\""
    else:
        entity_rule = "exact \"Category:value\" pair, e.g. \"Color:red\""
    # Format-only examples use placeholder names that are not valid entries in
    # any puzzle enum so the host cannot copy example entities as answers.
    c0 = header.categories[0]
    c1 = header.categories[1] if len(header.categories) > 1 else c0
    if mode == "value":
        ex_a, ex_b = "VALUE_A", "VALUE_B"
    else:
        ex_a = f"{c0.display_name}:VALUE_A"
        ex_b = f"{c1.display_name}:VALUE_B"
    ex_json_a = json.dumps(ex_a)
    ex_json_b = json.dumps(ex_b)
    la = c0.display_name.lower()
    lb = c1.display_name.lower()
    n_example = min(2, max(1, header.num_positions - 1))
    lines.extend([
        "Translate every clue into one compact JSON constraint. Output only {\"constraints\":[...]}.",
        f"Fields: cid (clue number), op, a/b ({entity_rule}), k (1-based house number or distance).",
        "Direction rule: the subject of the clue is always a and the object after 'of'/'from' is b; "
        "do NOT swap a/b. 'X is to the right of Y' means a=X, b=Y with op immediately_right_of or anywhere_right_of.",
        "Operators (left/right are from a to b): same_entity = same position ('with'); "
        "not_same_entity = different positions ('not with'); adjacent = next to (distance 1 either way); "
        "anywhere_left_of = a is somewhere left of b; anywhere_right_of = a is somewhere right of b; "
        "immediately_left_of = a is directly one position left of b (a+1=b); "
        "immediately_right_of = a is directly one position right of b (a=b+1); "
        "distance_eq = exactly k positions apart ('exactly k positions away from'; if a clue says "
        "'k houses between' use k+1); at_house_1_based = a is at house position k (1 to N); "
        "not_at_house_1_based = a is not at house position k.",
        "Example clue wording -> JSON (format only; VALUE_A/VALUE_B are placeholders):",
        f"- \"The VALUE_A {la} is with the VALUE_B {lb}.\" -> "
        f"{{\"cid\":1,\"op\":\"same_entity\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is not with the VALUE_B {lb}.\" -> "
        f"{{\"cid\":2,\"op\":\"not_same_entity\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is next to the VALUE_B {lb}.\" -> "
        f"{{\"cid\":3,\"op\":\"adjacent\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is somewhere to the left of the VALUE_B {lb}.\" -> "
        f"{{\"cid\":4,\"op\":\"anywhere_left_of\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is somewhere to the right of the VALUE_B {lb}.\" -> "
        f"{{\"cid\":5,\"op\":\"anywhere_right_of\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is immediately to the left of the VALUE_B {lb}.\" -> "
        f"{{\"cid\":6,\"op\":\"immediately_left_of\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is immediately to the right of the VALUE_B {lb}.\" -> "
        f"{{\"cid\":7,\"op\":\"immediately_right_of\",\"a\":{ex_json_a},\"b\":{ex_json_b}}}",
        f"- \"The VALUE_A {la} is exactly {n_example} positions away from the VALUE_B {lb}.\" -> "
        f"{{\"cid\":8,\"op\":\"distance_eq\",\"a\":{ex_json_a},\"b\":{ex_json_b},\"k\":{n_example}}}",
        f"- \"The VALUE_A {la} is in position 1.\" -> "
        f"{{\"cid\":9,\"op\":\"at_house_1_based\",\"a\":{ex_json_a},\"k\":1}}",
        f"- \"The VALUE_A {la} is not in position 1.\" -> "
        f"{{\"cid\":10,\"op\":\"not_at_house_1_based\",\"a\":{ex_json_a},\"k\":1}}",
        "Phrasing rules: 'somewhere to the left/right' -> anywhere_left_of/anywhere_right_of (NOT immediately_*); "
        "'immediately to the left/right' -> immediately_left_of/immediately_right_of; "
        "'is with' -> same_entity; 'is not with' -> not_same_entity; 'is next to' -> adjacent; "
        "'exactly k positions away from' -> distance_eq with k=that number. "
        "Emit exactly one constraint for every clue with its matching cid, in cid order 1..N, compact single-line JSON only.",
    ])
    return "\n".join(lines)


def _entity_pairs_enum(header: PuzzleHeader) -> List[str]:
    return header.entity_strings()


def _op_variant(
    header: PuzzleHeader,
    op: str,
    cids: Sequence[int],
    entities: Sequence[str],
) -> Dict[str, Any]:
    props: Dict[str, Any] = {
        "cid": {"type": "integer", "enum": list(cids)},
        "op": {"const": op},
        "a": {"type": "string", "enum": list(entities)},
    }
    required = ["cid", "op", "a"]
    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        props["b"] = {"type": "string", "enum": list(entities)}
        required.append("b")
    if op in POSITION_TRANSLATION_OPS:
        props["k"] = {
            "type": "integer",
            "enum": list(range(1, header.num_positions + 1)),
        }
        required.append("k")
    elif op in DISTANCE_TRANSLATION_OPS:
        props["k"] = {
            "type": "integer",
            "enum": list(range(1, max(2, header.num_positions))),
        }
        required.append("k")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": props,
    }


def build_translation_schema_template() -> SchemaTemplate:
    """Static ``onb.schema.v2`` skeleton for compact per-puzzle translation."""
    skeleton = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": TRANSLATION_SCHEMA_ID,
        "title": "ONB Logic Copilot Compact Translation AST v3",
        "description": (
            "Compact per-puzzle clue-id constraint AST (exact clue coverage). "
            "Python attaches the parsed categories table and maps cid -> source_clue."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["constraints"],
        "properties": {
            "constraints": {
                "type": "array",
                "minItems": {"$onb_slot": "expected"},
                "maxItems": {"$onb_slot": "expected"},
                "items": {"$ref": "#/$defs/constraint"},
            }
        },
        "$defs": {
            "constraint": {"anyOf": {"$onb_slot": "variants"}},
        },
    }
    return SchemaTemplate(
        skeleton,
        slots=("expected", "variants"),
        name="logic_compact_translation_v3",
    )


def build_translation_schema(
    header: PuzzleHeader,
    *,
    cids: Optional[Sequence[int]] = None,
    max_clauses: int = 128,
    excluded_ops_by_cid: Optional[Mapping[int, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Compile the compact per-puzzle Constrained JSON schema.

    Strict enums mask out hallucinated entity spellings and out-of-range
    clue ids / houses during XGrammar decoding.  The constraints array has an
    exact item count equal to the number of expected clue ids, which forces
    full clue coverage instead of allowing the host to stop early.  Repair
    callers may also exclude previously repeated operators per cid so a retry
    explores a distinct candidate.
    """
    all_cids = list(range(1, len(header.clues) + 1))
    if cids is None:
        used_cids = all_cids
    else:
        used_cids = sorted({int(c) for c in cids if 1 <= int(c) <= len(header.clues)})
        if not used_cids:
            raise ValueError("repair schema requires at least one valid cid")
    if len(used_cids) > int(max_clauses):
        raise ValueError(
            f"expected {len(used_cids)} constraints exceeds max_clauses={max_clauses}"
        )
    entities = _entity_pairs_enum(header)
    excluded_map: Dict[int, set[str]] = {}
    if excluded_ops_by_cid:
        for raw_cid, ops in excluded_ops_by_cid.items():
            excluded_map[int(raw_cid)] = {str(op) for op in ops}
    variants: List[Dict[str, Any]] = []
    for op in TRANSLATION_OPS:
        op_cids = [
            cid for cid in used_cids
            if op not in excluded_map.get(cid, set())
        ]
        # Never exclude every operator for a target cid; if a caller supplied
        # an overbroad exclusion fall back to that operator.
        if not op_cids:
            continue
        variants.append(_op_variant(header, op, op_cids, entities))
    for cid in used_cids:
        if not any(
            cid in variant["properties"]["cid"]["enum"] for variant in variants
        ):
            variants.append(_op_variant(header, TRANSLATION_OPS[0], [cid], entities))
    expected = len(used_cids)
    return build_translation_schema_template().bind({
        "expected": expected,
        "variants": variants,
    })


def build_repair_schema(
    header: PuzzleHeader,
    target_cids: Sequence[int],
    *,
    max_clauses: int = 128,
    excluded_ops_by_cid: Optional[Mapping[int, Sequence[str]]] = None,
) -> Dict[str, Any]:
    return build_translation_schema(
        header,
        cids=target_cids,
        max_clauses=max_clauses,
        excluded_ops_by_cid=excluded_ops_by_cid,
    )


def translation_schema_summary(header: PuzzleHeader) -> Dict[str, Any]:
    return {
        "schema": TRANSLATION_SCHEMA_VERSION,
        "fields": ["cid", "op", "a", "b", "k"],
        "operators": list(TRANSLATION_OPS),
        "num_positions": header.num_positions,
        "num_categories": len(header.categories),
        "num_entities": sum(len(c.values) for c in header.categories),
        "num_clues": len(header.clues),
        "entity_mode": header.entity_mode(),
        "entity_enum": header.entity_strings(),
        "cid_enum": list(range(1, len(header.clues) + 1)),
        "source_clue_in_schema": False,
        "categories_in_schema": False,
        "exact_clue_count": True,
        "coverage_guard": ["missing_cids", "duplicate_cids"],
        "position_normalization": "at_house_1_based k -> canonical pos_eq position k-1 (0-indexed)",
    }


def is_canonical_ast(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    if not {"num_positions", "categories", "constraints"}.issubset(obj.keys()):
        return False
    constraints = obj.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        return False
    return any(
        isinstance(c, Mapping) and "source_clue" in c for c in constraints
    )


def is_compact_translation(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    if is_canonical_ast(obj):
        return False
    if "constraints" not in obj:
        return False
    constraints = obj.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        return False
    return any(isinstance(c, Mapping) and "cid" in c for c in constraints)


def _category_lookup(header: PuzzleHeader) -> Dict[str, CategorySpec]:
    lookup: Dict[str, CategorySpec] = {}
    for cat in header.categories:
        for candidate in (cat.name, cat.display_name):
            lookup[_norm_text(candidate)] = cat
            lookup[_norm_key(candidate)] = cat
    return lookup


def _value_lookup(cat: CategorySpec) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for value in cat.values:
        lookup[value] = value
        lookup[_norm_text(value)] = value
        lookup[_norm_key(value)] = value
    return lookup


def resolve_entity(
    raw_entity: Any,
    header: PuzzleHeader,
    *,
    path: str = "",
) -> Tuple[str, str, str]:
    """Resolve a compact entity reference to ``(category, value, display_pair)``.

    Accepts ``"Category:value"`` (case/whitespace/underscore tolerant) and an
    unambiguous value-only reference.  Returns canonical category/value plus
    the display pair rendered for diagnostics/repair prompts.
    """
    if not isinstance(raw_entity, str) or not raw_entity.strip():
        raise TranslationError(
            "invalid_entity",
            f"{path} must be a non-empty entity string",
            {"path": path, "entity": raw_entity},
        )
    text = raw_entity.strip()
    cat_lookup = _category_lookup(header)
    raw_cat = ""
    raw_val = text
    if ":" in text:
        raw_cat, raw_val = text.split(":", 1)
        raw_cat = raw_cat.strip()
        raw_val = raw_val.strip()
    elif "=" in text:
        raw_cat, raw_val = text.split("=", 1)
        raw_cat = raw_cat.strip()
        raw_val = raw_val.strip()

    if raw_cat:
        cat = cat_lookup.get(_norm_text(raw_cat)) or cat_lookup.get(_norm_key(raw_cat))
        if cat is None:
            raise TranslationError(
                "unknown_symbol",
                f"unknown category {raw_cat!r} in {path}",
                {"path": path, "category": raw_cat, "value": raw_val},
            )
        values = _value_lookup(cat)
        value = values.get(raw_val) or values.get(_norm_text(raw_val)) or values.get(_norm_key(raw_val))
        if value is None:
            raise TranslationError(
                "unknown_symbol",
                f"unknown value {raw_val!r} for category {cat.display_name!r} in {path}",
                {"path": path, "category": cat.display_name, "value": raw_val},
            )
        return cat.name, value, header.format_entity(cat.name, value)

    # Value-only fallback: accept only an unambiguous match across categories.
    val_norm = _norm_key(raw_val)
    matches: List[Tuple[CategorySpec, str]] = []
    for cat in header.categories:
        for value in cat.values:
            if value == raw_val or _norm_text(value) == _norm_text(raw_val) or _norm_key(value) == val_norm:
                matches.append((cat, value))
    unique = {(cat.name, value): (cat, value) for cat, value in matches}
    if len(unique) == 1:
        cat, value = next(iter(unique.values()))
        return cat.name, value, header.format_entity(cat.name, value)
    raise TranslationError(
        "unknown_symbol" if not unique else "ambiguous_symbol",
        f"could not resolve entity {raw_entity!r} in {path}",
        {"path": path, "entity": raw_entity, "matches": len(unique)},
    )


def normalize_compact_constraint(
    node: Any,
    header: PuzzleHeader,
    *,
    index: int,
    allowed_cids: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(canonical_constraint, compact_constraint)`` for one node."""
    path = f"constraints[{index}]"
    if not isinstance(node, Mapping):
        raise TranslationError("invalid_constraint", f"{path} must be an object", {"path": path})
    allowed_keys = {"cid", "op", "a", "b", "k"}
    extra = sorted(set(node.keys()) - allowed_keys)
    if extra:
        raise TranslationError(
            "unknown_field",
            f"{path} has unknown field(s): {extra}",
            {"path": path, "unknown_fields": extra},
        )
    if "cid" not in node:
        raise TranslationError("missing_field", f"{path}.cid is required", {"path": path})
    cid_raw = node.get("cid")
    if isinstance(cid_raw, bool):
        raise TranslationError("invalid_cid", f"{path}.cid must be an integer", {"path": path})
    try:
        cid = int(cid_raw)
    except (TypeError, ValueError):
        raise TranslationError(
            "invalid_cid", f"{path}.cid must be an integer", {"path": path, "cid": cid_raw}
        )
    if not (1 <= cid <= len(header.clues)):
        raise TranslationError(
            "cid_out_of_range",
            f"{path}.cid={cid} outside 1..{len(header.clues)}",
            {"path": path, "cid": cid, "num_clues": len(header.clues)},
        )
    if allowed_cids is not None and cid not in set(int(c) for c in allowed_cids):
        raise TranslationError(
            "cid_not_targeted",
            f"{path}.cid={cid} is not in repair target set",
            {"path": path, "cid": cid, "target_cids": sorted(int(c) for c in allowed_cids)},
        )
    op_raw = node.get("op")
    if not isinstance(op_raw, str):
        raise TranslationError("invalid_operator", f"{path}.op must be a string", {"path": path})
    op = _OP_ALIASES.get(op_raw.strip())
    if op is None:
        # Tolerate case/space variants of the self-explanatory names.
        op = _OP_ALIASES.get(_norm_key(op_raw))
    if op is None:
        raise TranslationError(
            "invalid_operator",
            f"{path}.op={op_raw!r} is not a supported translation operator",
            {"path": path, "op": op_raw, "supported": list(TRANSLATION_OPS)},
        )
    canonical_op = TRANSLATION_TO_CANONICAL[op]

    if "a" not in node:
        raise TranslationError("missing_field", f"{path}.a is required", {"path": path})
    cat_a, val_a, pair_a = resolve_entity(node.get("a"), header, path=f"{path}.a")
    canonical: Dict[str, Any] = {
        "source_clue": header.clues[cid - 1],
        "op": canonical_op,
        "category_a": cat_a,
        "value_a": val_a,
    }
    compact: Dict[str, Any] = {
        "cid": cid,
        "op": op,
        "a": pair_a,
    }

    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        if "b" not in node:
            raise TranslationError("missing_field", f"{path}.b is required", {"path": path})
        cat_b, val_b, pair_b = resolve_entity(node.get("b"), header, path=f"{path}.b")
        canonical["category_b"] = cat_b
        canonical["value_b"] = val_b
        compact["b"] = pair_b
    if op in POSITION_TRANSLATION_OPS:
        if "k" not in node:
            raise TranslationError("missing_field", f"{path}.k is required", {"path": path})
        k_raw = node.get("k")
        if isinstance(k_raw, bool) or not isinstance(k_raw, int):
            raise TranslationError("invalid_position", f"{path}.k must be an integer", {"path": path, "k": k_raw})
        if not (1 <= int(k_raw) <= header.num_positions):
            raise TranslationError(
                "position_out_of_range",
                f"{path}.k={k_raw} outside 1..{header.num_positions}",
                {"path": path, "k": k_raw, "num_positions": header.num_positions},
            )
        canonical["position"] = int(k_raw) - 1  # normalize 1-based -> 0-based
        compact["k"] = int(k_raw)
    if op in DISTANCE_TRANSLATION_OPS:
        if "k" not in node:
            raise TranslationError("missing_field", f"{path}.k is required", {"path": path})
        k_raw = node.get("k")
        if isinstance(k_raw, bool) or not isinstance(k_raw, int):
            raise TranslationError("invalid_distance", f"{path}.k must be an integer", {"path": path, "k": k_raw})
        if not (1 <= int(k_raw) <= header.num_positions - 1):
            raise TranslationError(
                "distance_out_of_range",
                f"{path}.k={k_raw} outside 1..{header.num_positions - 1}",
                {"path": path, "k": k_raw, "num_positions": header.num_positions},
            )
        canonical["distance"] = int(k_raw)
        compact["k"] = int(k_raw)
    # Reject stray b/k fields for operators that do not take them.
    if op in POSITION_TRANSLATION_OPS:
        if "b" in node:
            raise TranslationError("unknown_field", f"{path} operator {op!r} does not take b", {"path": path})
    elif op in BINARY_TRANSLATION_OPS:
        if "k" in node:
            raise TranslationError("unknown_field", f"{path} operator {op!r} does not take k", {"path": path})
    return canonical, compact


def normalize_compact_ast(
    compact_ast: Mapping[str, Any],
    header: PuzzleHeader,
    *,
    allowed_cids: Optional[Sequence[int]] = None,
    allow_multi_per_cid: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convert a compact translation document into a canonical verifier AST.

    Returns ``(canonical_ast, metadata)`` where metadata records the normalized
    compact constraints, present/missing clue ids and dropped exact duplicates.

    ``allow_multi_per_cid`` is used by per-clue micro-translation: Python
    attaches the same deterministic ``cid`` to 1-2 atomic constraints emitted
    for a single compound clue, so multiple constraints per cid are legitimate
    coverage (recorded as ``multi_constraint_cids``) rather than duplicates.
    """
    if not isinstance(compact_ast, Mapping):
        raise TranslationError("invalid_ast", "compact translation must be a JSON object")
    extra_top = sorted(set(compact_ast.keys()) - {"constraints"})
    if extra_top:
        raise TranslationError(
            "unknown_field",
            f"compact translation has unknown top-level field(s): {extra_top}",
            {"unknown_fields": extra_top},
        )
    constraints = compact_ast.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise TranslationError("missing_constraints", "constraints must be a non-empty list", {})
    if len(constraints) > 128:
        raise TranslationError("too_many_constraints", "constraints exceed 128", {"count": len(constraints)})

    canonical_nodes: List[Dict[str, Any]] = []
    compact_nodes: List[Dict[str, Any]] = []
    seen_exact: set[str] = set()
    duplicates = 0
    for idx, node in enumerate(constraints):
        canonical, compact = normalize_compact_constraint(
            node, header, index=idx, allowed_cids=allowed_cids
        )
        marker = json.dumps(compact, sort_keys=True, separators=(",", ":"))
        if marker in seen_exact:
            duplicates += 1
            continue
        seen_exact.add(marker)
        canonical_nodes.append(canonical)
        compact_nodes.append(compact)

    present_cids = sorted({int(c["cid"]) for c in compact_nodes})
    counts: Dict[int, int] = {}
    for node in compact_nodes:
        cid = int(node["cid"])
        counts[cid] = counts.get(cid, 0) + 1
    repeated_cids = sorted(cid for cid, n in counts.items() if n > 1)
    all_cids = list(range(1, len(header.clues) + 1))
    missing_cids = [cid for cid in all_cids if cid not in set(present_cids)]
    if allow_multi_per_cid:
        duplicate_cids: List[int] = []
        multi_constraint_cids = repeated_cids
    else:
        duplicate_cids = repeated_cids
        multi_constraint_cids = []
    coverage_complete = not missing_cids and not duplicate_cids
    ast = {
        "num_positions": header.num_positions,
        "position_base": 0,
        "categories": [
            {"name": cat.name, "values": list(cat.values)}
            for cat in header.categories
        ],
        "constraints": canonical_nodes,
    }
    metadata = {
        "translation_schema": (
            PER_CLUE_SCHEMA_VERSION if allow_multi_per_cid else TRANSLATION_SCHEMA_VERSION
        ),
        "compact_constraints": compact_nodes,
        "present_cids": present_cids,
        "missing_cids": missing_cids,
        "duplicate_cids": duplicate_cids,
        "multi_constraint_cids": multi_constraint_cids,
        "coverage_complete": coverage_complete,
        "dropped_duplicate_constraints": duplicates,
        "num_constraints": len(canonical_nodes),
        "per_clue_assembly": bool(allow_multi_per_cid),
        "clue_id_map": {cid: header.clues[cid - 1] for cid in present_cids},
    }
    return ast, metadata


def build_repair_prompt(
    header: PuzzleHeader,
    target_cids: Sequence[int],
    parsed_by_cid: Mapping[int, Mapping[str, Any]],
    *,
    failed_attempts: Sequence[Mapping[str, Any]] = (),
    banned_ops_by_cid: Optional[Mapping[int, Sequence[str]]] = None,
) -> str:
    """Targeted repair prompt containing only the selected cid clues.

    ``failed_attempts`` lists earlier repair patches that did not resolve the
    puzzle (or were duplicate no-ops); they are rendered verbatim with an
    explicit "DO NOT repeat" instruction to break greedy repair amnesia.
    """
    target_sorted = sorted({int(c) for c in target_cids})
    lines = [
        f"ZebraLogic constraint repair for {header.num_positions} positions numbered 1 to {header.num_positions}.",
        "Fix ONLY these clue ids so each JSON constraint matches its clue:",
    ]
    for cid in target_sorted:
        clue = header.clues[cid - 1]
        parsed = parsed_by_cid.get(cid)
        parsed_text = (
            json.dumps(parsed, sort_keys=True, separators=(",", ":"))
            if parsed is not None else "(missing)"
        )
        lines.append(f"[{cid}] {clue}")
        lines.append(f"  parsed: {parsed_text}")
    if banned_ops_by_cid:
        banned_lines = []
        for cid in target_sorted:
            ops = sorted({str(op) for op in banned_ops_by_cid.get(cid, [])})
            if ops:
                banned_lines.append(f"cid {cid}: {', '.join(ops)}")
        if banned_lines:
            lines.append(
                "Banned operators for this repair (already failed; choose a DIFFERENT operator): "
                + "; ".join(banned_lines)
            )
    if failed_attempts:
        lines.append("Previously tried and failed (DO NOT repeat):")
        for attempt in failed_attempts:
            hop = attempt.get("hop", "?")
            patch_constraints = attempt.get("patch_constraints") or []
            if patch_constraints:
                payload = json.dumps(
                    {"constraints": list(patch_constraints)},
                    sort_keys=False,
                    separators=(",", ":"),
                )
                lines.append(f"- hop {hop}: {payload}")
            else:
                reason = attempt.get("reason") or attempt.get("status") or "failed"
                lines.append(f"- hop {hop}: {reason}")
    lines.extend([
        "Output only {\"constraints\":[...]} with exactly one corrected compact constraint for each listed cid; "
        "change the failed fields rather than repeating the same patch.",
        "Direction rule: subject is a and object after 'of'/'from' is b; do NOT swap a/b. "
        "'X is to the right of Y' keeps a=X, b=Y and uses immediately_right_of/anywhere_right_of.",
        "Operators (left/right from a to b): same_entity = same position ('with'); "
        "not_same_entity = different positions ('not with'); adjacent = next to; "
        "anywhere_left_of = a somewhere left of b; anywhere_right_of = a somewhere right of b; "
        "immediately_left_of = a directly left of b; immediately_right_of = a directly right of b; "
        "distance_eq = exactly k positions apart ('exactly k positions away from' -> k=that number); "
        "at_house_1_based = a at house k; not_at_house_1_based = a not at house k.",
        (
            "a/b use exact entity values from the allowed schema; positions are 1 to N."
            if header.entity_mode() == "value"
            else "a/b use \"Category:value\" pairs from the allowed schema; positions are 1 to N."
        ),
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v4 per-clue micro-translation (shared prefix + one-clue suffix)
# ---------------------------------------------------------------------------


def build_shared_clue_prefix(header: PuzzleHeader) -> str:
    """Compact shared prefix: rules + ``num_positions`` + exact entity table.

    The same prefix is prepended to every single-clue suffix (and is reused by
    the synthetic CSP generator so training/inference prompts match exactly).
    """
    lines = [
        f"ZebraLogic: {header.num_positions} positions 1..{header.num_positions}; "
        f"each category uses each of its {header.num_positions} values once.",
        f"Categories ({len(header.categories)}):",
    ]
    for cat in header.categories:
        lines.append(f"- {cat.display_name}: {', '.join(cat.values)}")
    if header.entity_mode() == "value":
        entity_rule = 'exact value, e.g. "VALUE_A"'
    else:
        entity_rule = 'exact "Category:value"'
    lines.extend([
        'Translate ONE clue to JSON {"constraints":[{"op":...,"a":...,"b":...,"k":...}]} (no cid).',
        f"a,b = {entity_rule}; a=subject/first-mentioned entity, b=second-mentioned entity "
        "(after of/from, or the other clause); never swap, even when b is a Name. Positions 1..N.",
        "ops: same_entity=same house (identity: 'X is Y', 'X is the person who ...', 'the person who ... is X' "
        "=> same_entity, never at_house_1_based unless a house number/ordinal is given); "
        "not_same_entity=different houses; adjacent=next to; "
        "anywhere_left_of=left of; anywhere_right_of=right of; immediately_left_of=directly left; "
        "immediately_right_of=directly right; distance_eq k=exactly k apart "
        "('one house between'=>k=2, 'two houses between'=>k=3, i.e. k=m+1); "
        "at_house_1_based k=house k; not_at_house_1_based k=not house k.",
        "phrases: with=same_entity; not with/does not=not_same_entity; neighbors/beside/adjacent=adjacent; "
        "somewhere to the left/right, before=anywhere_left_of, after=anywhere_right_of (never immediately_* "
        "without immediately/directly); immediately/directly=immediately_*; first=1,last=N; "
        "k positions away/apart=distance_eq k.",
        "Descriptive clues: 'the person who uses/owns/keeps/loves/whose ...' names an attribute VALUE, "
        "not a Name. Use the 'Matched candidates in clue' hint (ordered by first mention); if the hint is "
        "empty or incomplete, fall back to the full entity table above. 'is not in the Nth house'/'does not "
        "live in house N' = not_at_house_1_based (k=N), never not_same_entity; 'is not with'/'does not <verb>' "
        "= not_same_entity.",
    ])
    return "\n".join(lines)


def build_single_clue_prompt(header: PuzzleHeader, cid: int) -> str:
    """Shared prefix + exactly one clue suffix ``[cid] <clue>``."""
    cid_int = int(cid)
    if not (1 <= cid_int <= len(header.clues)):
        raise ValueError(f"cid {cid} outside 1..{len(header.clues)}")
    clue = header.clues[cid_int - 1]
    return "\n".join([
        build_shared_clue_prefix(header),
        f"Clue [{cid_int}]: {clue}",
        build_matched_candidates_line(header, clue),
        f"Translate ONLY clue [{cid_int}]. Output only {{\"constraints\":[...]}} (no cid field).",
    ])


def _single_clue_op_variant(
    header: PuzzleHeader,
    op: str,
    entities: Sequence[str],
) -> Dict[str, Any]:
    props: Dict[str, Any] = {
        "op": {"const": op},
        "a": {"type": "string", "enum": list(entities)},
    }
    required = ["op", "a"]
    if op in BINARY_TRANSLATION_OPS or op in DISTANCE_TRANSLATION_OPS:
        props["b"] = {"type": "string", "enum": list(entities)}
        required.append("b")
    if op in POSITION_TRANSLATION_OPS:
        props["k"] = {
            "type": "integer",
            "enum": list(range(1, header.num_positions + 1)),
        }
        required.append("k")
    elif op in DISTANCE_TRANSLATION_OPS:
        props["k"] = {
            "type": "integer",
            "enum": list(range(1, max(2, header.num_positions))),
        }
        required.append("k")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": props,
    }


def build_single_clue_schema_template(
    *,
    max_constraints: int = 2,
) -> SchemaTemplate:
    """Static ``onb.schema.v2`` skeleton for per-clue micro-translation."""
    skeleton = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": PER_CLUE_SCHEMA_ID,
        "title": "ONB Logic Copilot Per-Clue Micro Translation AST v4",
        "description": (
            "Single-clue compact constraint JSON (no cid); Python attaches cid "
            "deterministically for 100% clue coverage by construction."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["constraints"],
        "properties": {
            "constraints": {
                "type": "array",
                "minItems": 1,
                "maxItems": int(max_constraints),
                "items": {"$ref": "#/$defs/constraint"},
            }
        },
        "$defs": {
            "constraint": {"anyOf": {"$onb_slot": "variants"}},
        },
    }
    return SchemaTemplate(
        skeleton,
        slots=("variants",),
        name=f"logic_single_clue_v4_max{int(max_constraints)}",
    )


def build_single_clue_schema(
    header: PuzzleHeader,
    *,
    excluded_ops: Optional[Sequence[str]] = None,
    max_constraints: int = 2,
) -> Dict[str, Any]:
    """Compile the single-clue dynamic XGrammar schema once per puzzle.

    ``cid`` is attached deterministically in Python after decoding, so the
    schema only exposes ``op`` / ``a`` / ``b`` / ``k`` with the puzzle's strict
    entity enum.  ``minItems=1 maxItems=max_constraints`` permits 1-2 atomic
    constraints for compound clues while keeping outputs ~20-35 tokens.
    """
    entities = _entity_pairs_enum(header)
    excluded = {str(op) for op in (excluded_ops or ())}
    ops = [op for op in TRANSLATION_OPS if op not in excluded]
    if not ops:
        ops = list(TRANSLATION_OPS)
    variants = [_single_clue_op_variant(header, op, entities) for op in ops]
    return build_single_clue_schema_template(
        max_constraints=max_constraints
    ).bind({"variants": variants})


def build_single_clue_repair_prompt(
    header: PuzzleHeader,
    cid: int,
    previous_constraints: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
    *,
    failed_attempts: Sequence[Mapping[str, Any]] = (),
    banned_ops: Sequence[str] = (),
) -> str:
    """Per-clue repair prompt with anti-amnesia failed-patch history."""
    cid_int = int(cid)
    if not (1 <= cid_int <= len(header.clues)):
        raise ValueError(f"cid {cid} outside 1..{len(header.clues)}")
    if isinstance(previous_constraints, Mapping):
        prev_list: List[Mapping[str, Any]] = [previous_constraints]
    else:
        prev_list = list(previous_constraints or [])
    prev_payload = {
        "constraints": [
            {
                k: v for k, v in dict(node).items()
                if k in ("op", "a", "b", "k")
            }
            for node in prev_list
        ]
    }
    clue = header.clues[cid_int - 1]
    grounding_issues = grounding_issues_for_constraints(
        header,
        [dict(n, cid=cid_int) for n in prev_payload["constraints"]],
    )
    lines = [
        build_shared_clue_prefix(header),
        f"Repair clue [{cid_int}]: {clue}",
        build_matched_candidates_line(header, clue),
        "Current parsed constraint(s): "
        + json.dumps(prev_payload, sort_keys=True, separators=(",", ":")),
    ]
    if grounding_issues:
        bad_entities = sorted({
            f"{issue['field']}={issue['entity']!r}" for issue in grounding_issues
        })
        lines.append(
            "Grounding warning: "
            + ", ".join(bad_entities)
            + " has no lexical overlap with the clue; re-extract the entity from the "
            "matched candidates (or full entity table) instead of another clue."
        )
    banned = [str(op) for op in banned_ops if str(op)]
    if banned:
        lines.append(
            "Banned operators for this clue (already failed; choose a DIFFERENT operator): "
            + ", ".join(sorted(set(banned)))
        )
    if failed_attempts:
        lines.append("Previously tried and failed for this clue (DO NOT repeat):")
        for attempt in failed_attempts:
            hop = attempt.get("hop", "?")
            patch = attempt.get("patch_constraints") or []
            if patch:
                payload = {"constraints": [
                    {k: v for k, v in dict(node).items() if k in ("op", "a", "b", "k")}
                    for node in patch
                ]}
                lines.append(
                    f"- hop {hop}: "
                    + json.dumps(payload, sort_keys=False, separators=(",", ":"))
                )
            else:
                lines.append(
                    f"- hop {hop}: "
                    + str(attempt.get("reason") or attempt.get("status") or "failed")
                )
    lines.extend([
        f"Output ONLY corrected JSON {{\"constraints\":[...]}} for clue [{cid_int}] "
        "(no cid field). Change failed fields (op/a/b/k) rather than repeating the same patch.",
    ])
    return "\n".join(lines)


def normalize_single_clue_constraints(
    obj: Mapping[str, Any],
    header: PuzzleHeader,
    *,
    cid: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate one micro-translated clue and attach ``cid`` deterministically."""
    cid_int = int(cid)
    if not (1 <= cid_int <= len(header.clues)):
        raise TranslationError(
            "cid_out_of_range",
            f"cid={cid_int} outside 1..{len(header.clues)}",
            {"cid": cid_int, "num_clues": len(header.clues)},
        )
    if not isinstance(obj, Mapping):
        raise TranslationError("invalid_ast", "single-clue translation must be a JSON object")
    extra_top = sorted(set(obj.keys()) - {"constraints"})
    if extra_top:
        raise TranslationError(
            "unknown_field",
            f"single-clue translation has unknown top-level field(s): {extra_top}",
            {"unknown_fields": extra_top},
        )
    constraints = obj.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise TranslationError(
            "missing_constraints",
            "single-clue constraints must be a non-empty list",
            {"cid": cid_int},
        )
    if len(constraints) > 2:
        raise TranslationError(
            "too_many_constraints",
            "single-clue constraints must contain 1-2 atomic constraints",
            {"cid": cid_int, "count": len(constraints)},
        )
    compact_nodes: List[Dict[str, Any]] = []
    seen: set[str] = set()
    dropped = 0
    for idx, node in enumerate(constraints):
        if not isinstance(node, Mapping):
            raise TranslationError(
                "invalid_constraint", f"constraints[{idx}] must be an object",
                {"cid": cid_int, "index": idx},
            )
        extra = sorted(set(node.keys()) - {"op", "a", "b", "k"})
        if extra:
            raise TranslationError(
                "unknown_field",
                f"constraints[{idx}] has unknown field(s): {extra}",
                {"cid": cid_int, "index": idx, "unknown_fields": extra},
            )
        with_cid = {**dict(node), "cid": cid_int}
        _canonical, compact = normalize_compact_constraint(
            with_cid, header, index=idx, allowed_cids=[cid_int]
        )
        marker = json.dumps(compact, sort_keys=True, separators=(",", ":"))
        if marker in seen:
            dropped += 1
            continue
        seen.add(marker)
        compact_nodes.append(compact)
    if not compact_nodes:
        raise TranslationError(
            "missing_constraints",
            "single-clue constraints contained only exact duplicates",
            {"cid": cid_int},
        )
    return compact_nodes, {
        "cid": cid_int,
        "num_constraints": len(compact_nodes),
        "dropped_duplicate_constraints": dropped,
    }


def assemble_per_clue_constraints(
    header: PuzzleHeader,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    """Deterministically assemble per-clue outputs into a compact AST list.

    Every cid ``1..N`` is attached in Python, giving 100% clue coverage by
    construction (no missing or duplicate cids when all clues translate).
    """
    expected = set(range(1, len(header.clues) + 1))
    present = {int(c) for c in constraints_by_cid if 1 <= int(c) <= len(header.clues)}
    missing = sorted(expected - present)
    if missing:
        raise TranslationError(
            "missing_cids",
            f"per-clue assembly missing cid(s): {missing}",
            {"missing_cids": missing},
        )
    assembled: List[Dict[str, Any]] = []
    for cid in range(1, len(header.clues) + 1):
        nodes = list(constraints_by_cid.get(cid, ()))
        if not nodes:
            raise TranslationError(
                "missing_constraints",
                f"per-clue assembly has no constraint for cid {cid}",
                {"cid": cid},
            )
        for node in nodes:
            item = dict(node)
            item["cid"] = cid
            assembled.append(item)
    assembled.sort(key=lambda c: int(c.get("cid", 0)))
    return assembled


def per_clue_schema_summary(header: PuzzleHeader) -> Dict[str, Any]:
    return {
        "schema": PER_CLUE_SCHEMA_VERSION,
        "mode": "shared_prefix_single_clue",
        "fields": ["op", "a", "b", "k"],
        "cid_attached_in_python": True,
        "operators": list(TRANSLATION_OPS),
        "num_positions": header.num_positions,
        "num_categories": len(header.categories),
        "num_entities": sum(len(c.values) for c in header.categories),
        "num_clues": len(header.clues),
        "entity_mode": header.entity_mode(),
        "entity_enum": header.entity_strings(),
        "min_constraints": 1,
        "max_constraints": 2,
        "coverage_by_construction": True,
    }


__all__ = [
    "is_entity_grounded_in_clue",
    "matched_entity_candidates",
    "build_matched_candidates_line",
    "grounding_issues_for_constraints",
    "ungrounded_cids",
    "TRANSLATION_OPS",
    "BINARY_TRANSLATION_OPS",
    "DISTANCE_TRANSLATION_OPS",
    "POSITION_TRANSLATION_OPS",
    "TRANSLATION_TO_CANONICAL",
    "CANONICAL_TO_TRANSLATION",
    "TRANSLATION_SCHEMA_VERSION",
    "TRANSLATION_SCHEMA_ID",
    "PER_CLUE_SCHEMA_VERSION",
    "PER_CLUE_SCHEMA_ID",
    "HeaderParseError",
    "TranslationError",
    "CategorySpec",
    "PuzzleHeader",
    "parse_puzzle_header",
    "number_clues",
    "build_translation_prompt",
    "build_translation_schema_template",
    "build_translation_schema",
    "build_repair_schema",
    "translation_schema_summary",
    "is_canonical_ast",
    "is_compact_translation",
    "resolve_entity",
    "normalize_compact_constraint",
    "normalize_compact_ast",
    "build_repair_prompt",
    "build_shared_clue_prefix",
    "build_single_clue_prompt",
    "build_single_clue_schema_template",
    "build_single_clue_schema",
    "build_single_clue_repair_prompt",
    "normalize_single_clue_constraints",
    "assemble_per_clue_constraints",
    "per_clue_schema_summary",
]
