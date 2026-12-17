"""Deterministic CAD prompt parameter extraction.

This module only parses bounded intent and numbers.  It never emits CAD code or
SQL; the kernel consumes the returned parameter mapping and performs the audited
geometry build.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Optional

from .cad_kernel import DEFAULT_PARAMS


class ParamParseError(ValueError):
    def __init__(self, code: str, message: str, **details: Any) -> None:
        self.code = code
        self.message = message
        self.details = details
        super().__init__(f"{code}: {message}")


FAMILY_ALIASES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("l_bracket", re.compile(r"\bL[\s_-]*bracket\b", re.I)),
    ("mounting_plate", re.compile(r"\bmounting[\s_-]*plate\b", re.I)),
    ("u_channel", re.compile(r"\bU[\s_-]*channel\b", re.I)),
    ("flange_collar", re.compile(r"\bflange(?:[\s_-]*collar)?\b", re.I)),
    ("enclosure_box", re.compile(r"\benclosure(?:[\s_-]*box)?\b", re.I)),
    ("spacer_bushing", re.compile(r"\b(?:spacer(?:[\s_-]*bushing)?|bushing)\b", re.I)),
)

GENERIC_KEYS: dict[str, tuple[str, ...]] = {
    "l_bracket": ("length", "width", "height"),
    "mounting_plate": ("length", "width"),
    "u_channel": ("length", "width", "height"),
    "flange_collar": ("outer_d", "inner_d"),
    "enclosure_box": ("inner_l", "inner_w", "inner_h"),
    "spacer_bushing": ("outer_d", "inner_d", "length"),
}

_UNIT = r"mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|in(?:ch(?:es)?)?|\"|\u201d"
_DIM_RE = re.compile(
    rf"(?<![\w.])(?P<number>\d+(?:\.\d+)?|\d+/\d+)\s*(?P<unit>{_UNIT})(?![\w])",
    re.I,
)
_FASTENER_RE = re.compile(r"\bM\s*([3-8])\b", re.I)
_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_COUNT_WORD_RE = "|".join(_COUNT_WORDS)
_HOLE_COUNT_RE = re.compile(
    rf"\b(\d+|{_COUNT_WORD_RE})\s*(?:x\s*)?(?:M\s*[3-8]\s+)?(?:holes?|bolts?)\b",
    re.I,
)
_PATTERN_RE = re.compile(
    r"\b(\d+)\s*[x\u00d7]\s*(\d+)\s*(?:holes?|bolts?|pattern)\b", re.I
)
_CHAIN_RE = re.compile(
    rf"(?<![\w.])(\d+(?:\.\d+)?)\s*({_UNIT})\s*[x\u00d7]\s*"
    rf"(\d+(?:\.\d+)?)\s*({_UNIT})"
    rf"(?:\s*[x\u00d7]\s*(\d+(?:\.\d+)?)\s*({_UNIT}))?",
    re.I,
)


@dataclass(frozen=True)
class DimensionToken:
    number: Fraction
    value_mm: float
    unit: str
    start: int
    end: int
    context: str


@dataclass
class ParsedRequest:
    text: str
    family: str
    params: dict[str, Any]
    dimensions_mm: dict[str, float]
    units: tuple[str, ...] = ()
    fastener_size: Optional[str] = None
    hole_count: Optional[int] = None
    dimensions: tuple[DimensionToken, ...] = field(default_factory=tuple)


def to_mm(number: float | Fraction, unit: str) -> float:
    """Convert a supported unit token to millimetres."""
    u = unit.strip().lower()
    if u.startswith("millim") or u == "mm":
        factor = 1.0
    elif u.startswith("centim") or u == "cm":
        factor = 10.0
    elif u in ("in", "inch", "inches", '"', "\u201d"):
        factor = 25.4
    else:
        raise ParamParseError("UNKNOWN_UNIT", f"unsupported unit: {unit!r}")
    return float(Fraction(number) * Fraction(factor).limit_denominator(1_000_000))


def detect_family(text: str) -> Optional[str]:
    matches: list[tuple[int, str]] = []
    for family, pattern in FAMILY_ALIASES:
        m = pattern.search(text)
        if m:
            matches.append((m.start(), family))
    if not matches:
        return None
    return min(matches)[1]


def extract_dimensions(text: str) -> tuple[DimensionToken, ...]:
    """Return every unit-bearing number with its local text context."""
    out: list[DimensionToken] = []
    for match in _DIM_RE.finditer(text):
        raw = match.group("number")
        try:
            number = Fraction(raw)
        except (ValueError, ZeroDivisionError) as exc:
            raise ParamParseError(
                "INVALID_NUMBER", f"cannot parse dimension {raw!r}", match=match.group(0)
            ) from exc
        unit = match.group("unit").strip().lower()
        start, end = match.start(), match.end()
        context = text[max(0, start - 24):min(len(text), end + 24)].lower()
        out.append(DimensionToken(number, to_mm(number, unit), unit, start, end, context))
    return tuple(out)


def extract_fastener(text: str) -> Optional[str]:
    match = _FASTENER_RE.search(text)
    return f"M{match.group(1)}" if match else None


def extract_hole_count(text: str) -> Optional[int]:
    match = _HOLE_COUNT_RE.search(text)
    if not match:
        return None
    raw = match.group(1).lower()
    return _COUNT_WORDS.get(raw) if raw in _COUNT_WORDS else int(raw)


def extract_hole_pattern(text: str) -> Optional[str]:
    match = _PATTERN_RE.search(text)
    return f"{int(match.group(1))}x{int(match.group(2))}" if match else None


def extract_dimension_chain(text: str) -> tuple[tuple[float, ...], int, int] | None:
    """Extract an explicit ``A x B [x C]`` dimension chain with units."""
    match = _CHAIN_RE.search(text)
    if not match:
        return None
    values = [
        to_mm(Fraction(match.group(1)), match.group(2)),
        to_mm(Fraction(match.group(3)), match.group(4)),
    ]
    if match.group(5) is not None:
        values.append(to_mm(Fraction(match.group(5)), match.group(6)))
    return tuple(values), match.start(), match.end()


_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bolt_circle_d", re.compile(r"bolt[\s_-]*circle|\bbcd\b", re.I)),
    ("outer_d", re.compile(r"outer[\s_-]*(?:d|dia|diameter)|\bod\b", re.I)),
    ("inner_d", re.compile(r"inner[\s_-]*(?:d|dia|diameter)|\bid\b", re.I)),
    ("inner_l", re.compile(r"inner[\s_-]*(?:length|l)\b", re.I)),
    ("inner_w", re.compile(r"inner[\s_-]*(?:width|w)\b", re.I)),
    ("inner_h", re.compile(r"inner[\s_-]*(?:height|h)\b", re.I)),
    ("lid_clearance", re.compile(r"lid[\s_-]*clearance", re.I)),
    ("fillet_r", re.compile(r"fillet", re.I)),
    ("chamfer", re.compile(r"chamfer", re.I)),
    ("thickness", re.compile(r"thickness|\bthick\b", re.I)),
    ("wall", re.compile(r"wall", re.I)),
    ("length", re.compile(r"length|\blong\b", re.I)),
    ("width", re.compile(r"width|\bwide\b", re.I)),
    ("height", re.compile(r"height|\btall\b", re.I)),
    ("diameter", re.compile(r"diameter|\bdia\b", re.I)),
)


def _label_for_dimension(family: str, before: str, after: str) -> Optional[str]:
    """Pick the nearest engineering label, preferring a suffix label."""
    after_hits: list[tuple[int, int, str]] = []
    before_hits: list[tuple[int, int, str]] = []
    for priority, (label, pattern) in enumerate(_LABEL_PATTERNS):
        for match in pattern.finditer(after):
            after_hits.append((match.start(), priority, label))
        for match in pattern.finditer(before):
            before_hits.append((len(before) - match.end() + 1, priority, label))

    if after_hits:
        label = min(after_hits)[2]
    elif family == "mounting_plate" and re.search(r"\bplate\b", after):
        label = "thickness"
    elif before_hits:
        label = min(before_hits)[2]
    else:
        # An unlabelled dimension remains generic, so it can't steal a nearby label.
        return None
    if label == "wall":
        return "wall_thickness" if family in ("u_channel", "enclosure_box") else "thickness"
    if label == "diameter":
        return "outer_d"
    return label


def _defaults_for_family(
    family: str, catalog: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    if catalog and family in catalog:
        entry = catalog[family]
        if isinstance(entry, Mapping) and "defaults" in entry:
            entry = entry["defaults"]
        if isinstance(entry, Mapping):
            return dict(entry)
    if family not in DEFAULT_PARAMS:
        raise ParamParseError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")
    return dict(DEFAULT_PARAMS[family])


def parse_request(
    text: str,
    catalog: Optional[Mapping[str, Any]] = None,
) -> ParsedRequest:
    """Parse a CAD prompt into a bounded family + parameter mapping.

    Unknown families raise ``ParamParseError``; unrecognised dimensions are left
    at the audited catalog defaults rather than guessed.
    """
    if not isinstance(text, str) or not text.strip():
        raise ParamParseError("EMPTY_PROMPT", "CAD prompt is empty")
    family = detect_family(text)
    if family is None:
        raise ParamParseError("UNKNOWN_FAMILY", "no supported CAD part family was detected")

    params = _defaults_for_family(family, catalog)
    dims = extract_dimensions(text)
    fastener = extract_fastener(text)
    hole_count = extract_hole_count(text)
    pattern = extract_hole_pattern(text) if family == "mounting_plate" else None

    chain = extract_dimension_chain(text)
    dimensions_mm: dict[str, float] = {}
    chain_span = None
    if chain is not None:
        values, chain_start, chain_end = chain
        chain_span = (chain_start, chain_end)
        for label, value in zip(GENERIC_KEYS[family], values):
            if label in params:
                params[label] = value
                dimensions_mm[label] = value

    generic: list[DimensionToken] = []
    for token in dims:
        if chain_span and chain_span[0] <= token.start < chain_span[1]:
            continue
        before = text[max(0, token.start - 24):token.start].lower()
        after = text[token.end:min(len(text), token.end + 24)].lower()
        label = _label_for_dimension(family, before, after)
        if label is None:
            generic.append(token)
            continue
        if label in params:
            params[label] = token.value_mm
            dimensions_mm[label] = token.value_mm

    used_generic: set[str] = set()
    for label, token in zip(GENERIC_KEYS[family], generic):
        if label in params and label not in used_generic:
            params[label] = token.value_mm
            dimensions_mm[label] = token.value_mm
            used_generic.add(label)

    if fastener:
        params["fastener_size"] = fastener
    if hole_count is not None:
        if family == "l_bracket":
            params["hole_count"] = hole_count
        elif family == "flange_collar":
            params["bolt_count"] = hole_count
        elif family == "mounting_plate" and pattern is None:
            cols = max(1, math.ceil(math.sqrt(hole_count)))
            rows = max(1, math.ceil(hole_count / cols))
            params["hole_pattern"] = f"{cols}x{rows}"
    if pattern is not None:
        params["hole_pattern"] = pattern

    return ParsedRequest(
        text=text,
        family=family,
        params=params,
        dimensions_mm=dimensions_mm,
        units=tuple(dict.fromkeys(t.unit for t in dims)),
        fastener_size=fastener,
        hole_count=hole_count,
        dimensions=dims,
    )


def parse_parameters(
    text: str,
    catalog: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Convenience wrapper returning only the merged parameter mapping."""
    return parse_request(text, catalog=catalog).params


def parse_delta_parameters(
    text: str,
    family: str,
    base_params: Optional[Mapping[str, Any]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Merge dimension/fastener edits in ``text`` onto a copy of ``base_params``.

    Used by multi-turn sessions where follow-up turns often omit the part family
    (for example ``"Now make the wall 4mm and switch to M6 holes"``).  Only
    labels present in the family's parameter map are changed; unspecified
    parameters remain untouched.
    """
    if not isinstance(text, str):
        raise ParamParseError("EMPTY_PROMPT", "CAD prompt is empty")
    params = _defaults_for_family(family, catalog)
    if base_params is not None:
        params.update(dict(base_params))

    dims = extract_dimensions(text)
    fastener = extract_fastener(text)
    hole_count = extract_hole_count(text)
    pattern = extract_hole_pattern(text) if family == "mounting_plate" else None

    chain = extract_dimension_chain(text)
    chain_span = None
    if chain is not None:
        values, chain_start, chain_end = chain
        chain_span = (chain_start, chain_end)
        for label, value in zip(GENERIC_KEYS[family], values):
            if label in params:
                params[label] = value

    for token in dims:
        if chain_span and chain_span[0] <= token.start < chain_span[1]:
            continue
        before = text[max(0, token.start - 24):token.start].lower()
        after = text[token.end:min(len(text), token.end + 24)].lower()
        label = _label_for_dimension(family, before, after)
        if label in params:
            params[label] = token.value_mm

    if fastener:
        params["fastener_size"] = fastener
    if hole_count is not None:
        if family == "l_bracket":
            params["hole_count"] = hole_count
        elif family == "flange_collar":
            params["bolt_count"] = hole_count
        elif family == "mounting_plate" and pattern is None:
            cols = max(1, math.ceil(math.sqrt(hole_count)))
            rows = max(1, math.ceil(hole_count / cols))
            params["hole_pattern"] = f"{cols}x{rows}"
    if pattern is not None:
        params["hole_pattern"] = pattern
    return params
