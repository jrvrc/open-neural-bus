"""Pure-symbolic engineering calculator kernel for the ONB DevOps bundle.

The kernel is deterministic and offline: Pint performs unit conversions and
SymPy performs symbolic equation solving.  Every operation returns a formatted
result with units (or raises :class:`CalcError` for unknown units, dimensional
mismatches, missing definitions, or unsolvable equations).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import sympy as sp

try:
    import pint
except ImportError as exc:  # pragma: no cover - optional dependency guard
    raise ImportError("pint is required for the DevOps calc kernel; install `.[devops]`") from exc


class CalcError(ValueError):
    """Raised on unit mismatch, unknown fastener, or malformed calculation."""


# ISO metric coarse-thread tensile stress areas (mm^2), M3 through M12.
# Values are standard nominal stress areas A_s = (pi/4) * ((d2 + d3) / 2)^2.
FASTENER_METRIC: dict[str, dict[str, float]] = {
    "M3": {"pitch_mm": 0.5, "stress_area_mm2": 5.03, "nominal_d_mm": 3.0},
    "M4": {"pitch_mm": 0.7, "stress_area_mm2": 8.78, "nominal_d_mm": 4.0},
    "M5": {"pitch_mm": 0.8, "stress_area_mm2": 14.2, "nominal_d_mm": 5.0},
    "M6": {"pitch_mm": 1.0, "stress_area_mm2": 20.1, "nominal_d_mm": 6.0},
    "M7": {"pitch_mm": 1.0, "stress_area_mm2": 28.8, "nominal_d_mm": 7.0},
    "M8": {"pitch_mm": 1.25, "stress_area_mm2": 36.6, "nominal_d_mm": 8.0},
    "M9": {"pitch_mm": 1.25, "stress_area_mm2": 43.8, "nominal_d_mm": 9.0},
    "M10": {"pitch_mm": 1.5, "stress_area_mm2": 58.0, "nominal_d_mm": 10.0},
    "M11": {"pitch_mm": 1.5, "stress_area_mm2": 70.0, "nominal_d_mm": 11.0},
    "M12": {"pitch_mm": 1.75, "stress_area_mm2": 84.3, "nominal_d_mm": 12.0},
}

# Canonical display/unit target aliases -> Pint unit expression.
UNIT_ALIASES: dict[str, str] = {
    "psi": "psi",
    "pound_per_square_inch": "psi",
    "lbf/in2": "psi",
    "bar": "bar",
    "mbar": "mbar",
    "mpa": "MPa",
    "megapascal": "MPa",
    "kpa": "kPa",
    "pa": "Pa",
    "n/mm2": "MPa",
    "in": "inch",
    "inch": "inch",
    "inches": "inch",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "m": "meter",
    "nm": "newton * meter",
    "n·m": "newton * meter",
    "n.m": "newton * meter",
    "n m": "newton * meter",
    "newton meter": "newton * meter",
    "newton-meter": "newton * meter",
    "newton_meter": "newton * meter",
    "ft·lb": "foot * pound_force",
    "ft.lb": "foot * pound_force",
    "ft-lb": "foot * pound_force",
    "ft lb": "foot * pound_force",
    "ft_lb": "foot * pound_force",
    "foot-pound": "foot * pound_force",
    "lb-ft": "foot * pound_force",
    "lbf-ft": "foot * pound_force",
    "degc": "degC",
    "°c": "degC",
    "℃": "degC",
    "celsius": "degC",
    "degf": "degF",
    "°f": "degF",
    "℉": "degF",
    "fahrenheit": "degF",
    "k": "kelvin",
    "kelvin": "kelvin",
}

DISPLAY_UNITS: dict[str, str] = {
    "psi": "psi",
    "bar": "bar",
    "mbar": "mbar",
    "MPa": "MPa",
    "kPa": "kPa",
    "Pa": "Pa",
    "inch": "in",
    "mm": "mm",
    "cm": "cm",
    "meter": "m",
    "newton * meter": "N·m",
    "foot * pound_force": "ft·lb",
    "degC": "degC",
    "degF": "degF",
    "kelvin": "K",
    "MPa_display": "MPa",
}

_UREG = pint.UnitRegistry()
_UREG.formatter.default_format = "~P"  # compact pretty formatting

_UNIT_KEYS = sorted(UNIT_ALIASES, key=len, reverse=True)
_UNIT_PATTERN = "(?:" + "|".join(re.escape(k) for k in _UNIT_KEYS) + ")"

_CONVERT_RE = re.compile(
    rf"(?<![\w.])(-?\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s+(?:to|into|in)\s+({_UNIT_PATTERN})(?![\w])",
    re.I,
)

_STRESS_RES = (
    re.compile(
        r"(?:tensile\s+)?stress\s+(?:for|of|on)\s+(?:an?\s+)?(M\s*\d+(?:\.\d+)?)\s+bolt\s+"
        r"(?:under|with|at|from)\s+(-?\d+(?:\.\d+)?)\s*N\b",
        re.I,
    ),
    re.compile(
        r"(?:an?\s+)?(M\s*\d+(?:\.\d+)?)\s+bolt\s+(?:tensile\s+)?stress\s+"
        r"(?:under|with|at|from)\s+(-?\d+(?:\.\d+)?)\s*N\b",
        re.I,
    ),
    re.compile(
        r"stress\s+(?:in|on)\s+(?:an?\s+)?(M\s*\d+(?:\.\d+)?)\s+bolt\s+"
        r"(?:loaded\s+)?(?:by|under|with|at)\s+(-?\d+(?:\.\d+)?)\s*N\b",
        re.I,
    ),
)

_TORQUE_RES = (
    re.compile(
        r"(?:bolt\s+)?torque\s+(?:for|of|on)\s+(?:an?\s+)?(M\s*\d+(?:\.\d+)?)\s+bolt\s+"
        r"(?:under|with|at|from)\s+(-?\d+(?:\.\d+)?)\s*N\b",
        re.I,
    ),
    re.compile(
        r"(?:an?\s+)?(M\s*\d+(?:\.\d+)?)\s+bolt\s+torque\s+"
        r"(?:under|with|at|from)\s+(-?\d+(?:\.\d+)?)\s*N\b",
        re.I,
    ),
)

_SOLVE_RE = re.compile(
    r"(?:solve|find\s+the\s+solution\s+(?:for|of)|determine)\b([^.;\n]+)",
    re.I,
)


@dataclass(frozen=True)
class CalcResult:
    """One dimensionless/structured deterministic calculation result."""

    kind: str
    value: Any
    unit: str
    formatted: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = self.value.item() if hasattr(self.value, "item") else self.value
        if isinstance(value, (list, tuple)):
            value = [str(v) for v in value]
        return {
            "kind": self.kind,
            "value": value,
            "unit": self.unit,
            "formatted": self.formatted,
            "details": dict(self.details),
        }

    def __str__(self) -> str:
        return self.formatted


@dataclass(frozen=True)
class CalcResponse:
    """Result bundle for a natural-language calculation prompt."""

    results: tuple[CalcResult, ...]

    @property
    def formatted(self) -> str:
        return "; ".join(r.formatted for r in self.results)

    @property
    def text(self) -> str:
        return self.formatted

    def __str__(self) -> str:
        return self.formatted

    def __iter__(self):
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index):
        return self.results[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "formatted": self.formatted,
        }


def _normalize_unit(unit: str) -> tuple[str, str]:
    raw = str(unit).strip()
    key = raw.casefold().replace(" ", " ").strip()
    pint_unit = UNIT_ALIASES.get(key)
    if pint_unit is None:
        raise CalcError(f"unknown or unsupported unit: {unit!r}")
    return pint_unit, DISPLAY_UNITS.get(pint_unit, raw)


def _fmt(value: float, places: int = 3) -> str:
    if not math.isfinite(value):
        raise CalcError(f"non-finite result: {value!r}")
    rounded = round(float(value), places)
    if abs(rounded) < 10 ** (-places):
        rounded = 0.0
    text = f"{rounded:.{places}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _fmt_fixed(value: float, places: int = 2) -> str:
    if not math.isfinite(value):
        raise CalcError(f"non-finite result: {value!r}")
    return f"{float(value):.{places}f}"


def convert_units(value: float, from_unit: str, to_unit: str) -> CalcResult:
    """Convert ``value`` from one engineering unit to another using Pint."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise CalcError(f"invalid numeric value: {value!r}")
    src_expr, _ = _normalize_unit(from_unit)
    dst_expr, dst_display = _normalize_unit(to_unit)
    try:
        q = _UREG.Quantity(float(value), src_expr).to(dst_expr)
    except pint.DimensionalityError as exc:
        raise CalcError(f"unit mismatch: cannot convert {from_unit!r} to {to_unit!r}") from exc
    except (pint.UndefinedUnitError, ValueError) as exc:
        raise CalcError(f"invalid unit conversion {from_unit!r} -> {to_unit!r}: {exc}") from exc
    try:
        converted = float(q.to(dst_expr).magnitude)
    except Exception as exc:  # pragma: no cover - defensive pint wrapper
        raise CalcError(f"unit mismatch: cannot convert {from_unit!r} to {to_unit!r}") from exc
    formatted = f"{_fmt(converted, 3)} {dst_display}"
    return CalcResult(
        kind="unit_conversion",
        value=converted,
        unit=dst_display,
        formatted=formatted,
        details={"input": float(value), "from_unit": str(from_unit), "to_unit": str(to_unit)},
    )


# Short alias used by tests and scripts.
convert = convert_units


def _normalize_fastener(fastener: str) -> str:
    raw = re.sub(r"\s+", "", str(fastener)).upper()
    if raw not in FASTENER_METRIC:
        supported = ", ".join(FASTENER_METRIC)
        raise CalcError(f"unknown metric fastener {fastener!r}; supported: {supported}")
    return raw


def tensile_stress(force_n: float, fastener: str = "M6") -> CalcResult:
    """Tensile stress ``sigma = F / A_s`` in MPa for an ISO metric bolt."""
    try:
        force = float(force_n)
    except (TypeError, ValueError) as exc:
        raise CalcError(f"invalid force: {force_n!r}") from exc
    if not math.isfinite(force):
        raise CalcError(f"invalid force: {force_n!r}")
    key = _normalize_fastener(fastener)
    row = FASTENER_METRIC[key]
    area = float(row["stress_area_mm2"])
    stress_mpa = force / area  # N / mm^2 == MPa
    formatted = f"{_fmt_fixed(stress_mpa, 2)} MPa"
    return CalcResult(
        kind="tensile_stress",
        value=stress_mpa,
        unit="MPa",
        formatted=formatted,
        details={
            "force_N": force,
            "fastener": key,
            "stress_area_mm2": area,
            "pitch_mm": row["pitch_mm"],
        },
    )


def bolt_torque(
    force_n: float,
    fastener: str = "M6",
    *,
    k_factor: float = 0.2,
    diameter_mm: Optional[float] = None,
) -> CalcResult:
    """Fastener torque ``T = K * D * F`` (N·m), with D in metres."""
    try:
        force = float(force_n)
        k = float(k_factor)
    except (TypeError, ValueError) as exc:
        raise CalcError("invalid torque inputs") from exc
    if not (math.isfinite(force) and math.isfinite(k)):
        raise CalcError("invalid torque inputs")
    key = _normalize_fastener(fastener)
    row = FASTENER_METRIC[key]
    d_mm = float(row["nominal_d_mm"] if diameter_mm is None else diameter_mm)
    if d_mm <= 0:
        raise CalcError(f"invalid fastener diameter: {d_mm!r}")
    torque_nm = k * (d_mm / 1000.0) * force
    formatted = f"{_fmt_fixed(torque_nm, 2)} N·m"
    return CalcResult(
        kind="bolt_torque",
        value=torque_nm,
        unit="N·m",
        formatted=formatted,
        details={
            "force_N": force,
            "fastener": key,
            "K": k,
            "D_mm": d_mm,
            "D_m": d_mm / 1000.0,
        },
    )


# Intuitive aliases matching the T = K * D * F wording.
torque_from_force = bolt_torque
fastener_torque = bolt_torque


def solve_equation(equation: str, variable: Optional[str] = None) -> CalcResult:
    """Solve a symbolic equation with SymPy and return formatted roots."""
    raw = str(equation or "").strip()
    if not raw:
        raise CalcError("missing equation")
    raw = raw.replace("−", "-").replace("×", "*").replace("²", "**2")
    if "=" not in raw:
        raise CalcError(f"equation lacks '=': {equation!r}")
    lhs_s, rhs_s = raw.split("=", 1)
    lhs_s, rhs_s = lhs_s.strip(), rhs_s.strip()
    if not lhs_s or not rhs_s:
        raise CalcError(f"incomplete equation: {equation!r}")
    # Support implicit multiplication such as ``2x`` / ``3(x+1)``.
    for text_name in ("lhs", "rhs"):
        pass
    lhs_s = re.sub(r"(?<=\d)\s*([A-Za-z])", r"*\1", lhs_s)
    rhs_s = re.sub(r"(?<=\d)\s*([A-Za-z])", r"*\1", rhs_s)
    lhs_s = re.sub(r"\)\s*(?=[A-Za-z0-9(])", ")*", lhs_s)
    rhs_s = re.sub(r"\)\s*(?=[A-Za-z0-9(])", ")*", rhs_s)
    names = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lhs_s + " " + rhs_s)
    if variable is None:
        candidates = sorted({n for n in names if n not in {"pi", "e", "I"}})
        if not candidates:
            raise CalcError(f"no variable found in equation: {equation!r}")
        variable = candidates[0]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
        raise CalcError(f"invalid variable name: {variable!r}")
    try:
        local = {"pi": sp.pi, "e": sp.E, "I": sp.I}
        lhs = sp.sympify(lhs_s, locals=local)
        rhs = sp.sympify(rhs_s, locals=local)
        sym = sp.Symbol(variable)
        solutions = sp.solve(sp.Eq(lhs, rhs), sym)
    except CalcError:
        raise
    except Exception as exc:
        raise CalcError(f"cannot parse or solve equation {equation!r}: {exc}") from exc
    if not solutions:
        raise CalcError(f"equation has no solution: {equation!r}")
    cleaned = []
    for sol in solutions:
        try:
            val = float(sol.evalf())
            cleaned.append(val)
        except Exception:
            cleaned.append(str(sol))
    if all(isinstance(v, float) for v in cleaned):
        if len(cleaned) == 1:
            formatted = f"{variable} = {_fmt(cleaned[0], 4)}"
        else:
            formatted = f"{variable} = " + ", ".join(_fmt(v, 4) for v in cleaned)
        value: Any = cleaned[0] if len(cleaned) == 1 else tuple(cleaned)
    else:
        formatted = f"{variable} = " + ", ".join(str(v) for v in cleaned)
        value = tuple(str(v) for v in cleaned)
        if len(value) == 1:
            value = value[0]
    return CalcResult(
        kind="symbolic_solve",
        value=value,
        unit="",
        formatted=formatted,
        details={"equation": equation, "variable": variable},
    )


# Alias matching the phrase "basic symbolic algebra / equation solving via sympy.solve()".
symbolic_solve = solve_equation


def execute(prompt: str) -> CalcResponse:
    """Parse and run every supported calculation mentioned in ``prompt``.

    Raises :class:`CalcError` if a calculation-like request is present but cannot
    be resolved (for example an M20 fastener or a mismatched unit pair).
    """
    text = str(prompt or "")
    if not text.strip():
        raise CalcError("empty calculation prompt")
    results: list[CalcResult] = []

    for match in _CONVERT_RE.finditer(text):
        results.append(convert_units(
            float(match.group(1)), match.group(2), match.group(3)
        ))

    for pattern in _STRESS_RES:
        for match in pattern.finditer(text):
            results.append(tensile_stress(float(match.group(2)), match.group(1)))

    for pattern in _TORQUE_RES:
        for match in pattern.finditer(text):
            results.append(bolt_torque(float(match.group(2)), match.group(1)))

    # Symbolic equations: only when an actual '=' is present.
    if "=" in text:
        for match in _SOLVE_RE.finditer(text):
            fragment = match.group(1).strip(" :,")
            # Stop at a conjunction when two operations share one prompt.
            fragment = re.split(r"\s+and\s+(?=calculate|compute|convert|determine|find|solve)\b", fragment, maxsplit=1, flags=re.I)[0]
            if "=" not in fragment:
                continue
            fragment = re.sub(
                r"^(?:the\s+)?(?:equation|expression)\s+", "", fragment, flags=re.I
            )
            var_match = re.search(r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\b", fragment)
            variable = var_match.group(1) if var_match else None
            if variable is None:
                lead = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+from\s+(.+)$", fragment)
                if lead:
                    variable, fragment = lead.group(1), lead.group(2)
            eq_text = re.split(r"\bfor\s+[A-Za-z_][A-Za-z0-9_]*\b", fragment, maxsplit=1)[0].strip(" :,")
            results.append(solve_equation(eq_text, variable))

    if not results:
        # Distinguish a missing definition from non-calculational prose.
        if re.search(r"\b(convert|stress|torque|solve|equation)\b", text, re.I):
            raise CalcError("missing or unsupported calculation definition")
        raise CalcError("no supported calculation found in prompt")

    # Deduplicate identical results by (kind, value, unit, details signature).
    seen: set[tuple[Any, ...]] = set()
    unique: list[CalcResult] = []
    for res in results:
        key = (res.kind, round(float(res.value), 9) if isinstance(res.value, (int, float)) else str(res.value), res.unit)
        if key in seen:
            continue
        seen.add(key)
        unique.append(res)
    return CalcResponse(results=tuple(unique))


# Alias used by the federation demo/controller.
run_prompt = execute
