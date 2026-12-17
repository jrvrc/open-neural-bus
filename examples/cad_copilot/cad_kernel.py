"""Headless, audited parametric CAD builders for the Phase 1 CAD copilot.

The database catalog is the source of truth for part defaults, fastener
standards, and engineering rules.  Geometry is built with build123d and every
result passes a B-rep validation gate before it can be exported.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

FAMILIES = (
    "l_bracket",
    "mounting_plate",
    "u_channel",
    "flange_collar",
    "enclosure_box",
    "spacer_bushing",
)

DEFAULT_RULES: dict[str, float] = {
    "min_wall_mm": 2.0,
    "min_edge_factor": 1.5,
    "max_part_mm": 300.0,
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "l_bracket": {
        "width": 30.0,
        "height": 40.0,
        "length": 60.0,
        "thickness": 4.0,
        "hole_count": 4,
        "fastener_size": "M4",
        "fillet_r": 1.0,
    },
    "mounting_plate": {
        "length": 80.0,
        "width": 60.0,
        "thickness": 4.0,
        "hole_pattern": "2x2",
        "fastener_size": "M4",
    },
    "u_channel": {
        "width": 40.0,
        "height": 30.0,
        "length": 80.0,
        "wall_thickness": 3.0,
    },
    "flange_collar": {
        "outer_d": 80.0,
        "inner_d": 30.0,
        "height": 12.0,
        "bolt_circle_d": 55.0,
        "bolt_count": 4,
        "fastener_size": "M4",
    },
    "enclosure_box": {
        "inner_l": 60.0,
        "inner_w": 40.0,
        "inner_h": 30.0,
        "wall_thickness": 3.0,
        "lid_clearance": 0.5,
    },
    "spacer_bushing": {
        "outer_d": 16.0,
        "inner_d": 8.0,
        "length": 12.0,
        "chamfer": 0.5,
    },
}

FALLBACK_FASTENERS: dict[str, dict[str, float]] = {
    "M3": {
        "nominal_d_mm": 3.0,
        "clearance_hole_d_mm": 3.4,
        "head_clearance_d_mm": 6.0,
        "head_height_mm": 3.0,
    },
    "M4": {
        "nominal_d_mm": 4.0,
        "clearance_hole_d_mm": 4.5,
        "head_clearance_d_mm": 8.0,
        "head_height_mm": 4.0,
    },
    "M5": {
        "nominal_d_mm": 5.0,
        "clearance_hole_d_mm": 5.5,
        "head_clearance_d_mm": 10.0,
        "head_height_mm": 5.0,
    },
    "M6": {
        "nominal_d_mm": 6.0,
        "clearance_hole_d_mm": 6.6,
        "head_clearance_d_mm": 12.0,
        "head_height_mm": 6.0,
    },
    "M8": {
        "nominal_d_mm": 8.0,
        "clearance_hole_d_mm": 9.0,
        "head_clearance_d_mm": 16.0,
        "head_height_mm": 8.0,
    },
}


class CadValidationError(ValueError):
    """Raised when a CAD request or generated solid fails an audit gate."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        self.code = code
        self.message = message
        self.details = details
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class HoleSpec:
    x_mm: float
    y_mm: float
    diameter_mm: float
    edge_distance_mm: float
    label: str = ""


@dataclass
class BuiltPart:
    family: str
    params: dict[str, Any]
    shape: Any
    envelope_mm: tuple[float, float, float]
    wall_mm: float
    holes: tuple[HoleSpec, ...]
    fastener: Optional[dict[str, Any]]
    checks: dict[str, Any] = field(default_factory=dict)
    exports: dict[str, Path] = field(default_factory=dict)

    def export(self, directory: str | Path, stem: Optional[str] = None) -> dict[str, Path]:
        return export_part(self, directory, stem=stem)


def _require_build123d() -> Any:
    try:
        import build123d
    except ImportError as exc:  # pragma: no cover - exercised only without the CAD extra
        raise ImportError(
            "build123d is required for CAD generation; install it with "
            "`uv pip install build123d` or `pip install build123d`."
        ) from exc
    return build123d


def init_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Create or open the catalog and apply the idempotent Phase 1 schema."""
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


def load_rules(conn: sqlite3.Connection) -> dict[str, float]:
    rows = conn.execute("SELECT rule_key, value FROM design_rules ORDER BY rule_key").fetchall()
    return {str(row["rule_key"]): float(row["value"]) for row in rows}


def set_design_rule(conn: sqlite3.Connection, rule_key: str, value: float) -> float:
    """Mutate one rule in place; the next build reads the new value with no retraining."""
    value = float(value)
    if value <= 0:
        raise CadValidationError("INVALID_RULE", "rule value must be positive", rule=rule_key)
    cur = conn.execute("UPDATE design_rules SET value = ? WHERE rule_key = ?", (value, rule_key))
    if cur.rowcount != 1:
        raise KeyError(f"unknown design rule: {rule_key}")
    conn.commit()
    return value


def get_fastener(conn: sqlite3.Connection, fastener_size: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT fastener_size, nominal_d_mm, clearance_hole_d_mm, "
        "head_clearance_d_mm, head_height_mm FROM fastener_standards "
        "WHERE fastener_size = ?",
        (fastener_size.upper(),),
    ).fetchone()
    if row is None:
        raise CadValidationError(
            "UNKNOWN_FASTENER", f"fastener standard not found: {fastener_size}",
            fastener_size=fastener_size,
        )
    return dict(row)


def get_catalog(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT family, display_name, defaults_json, param_spec_json, audited, version "
        "FROM cad_parts ORDER BY family"
    ).fetchall()
    return {
        str(row["family"]): {
            "display_name": row["display_name"],
            "defaults": json.loads(row["defaults_json"]),
            "param_spec": json.loads(row["param_spec_json"]),
            "audited": bool(row["audited"]),
            "version": row["version"],
        }
        for row in rows
    }


def default_params(family: str) -> dict[str, Any]:
    if family not in DEFAULT_PARAMS:
        raise CadValidationError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")
    return dict(DEFAULT_PARAMS[family])


def nominal_envelope(family: str, params: Mapping[str, Any]) -> tuple[float, float, float]:
    """Nominal bounding box in millimetres for the requested family."""
    if family == "l_bracket":
        return (float(params["length"]), float(params["width"]), float(params["height"]))
    if family == "mounting_plate":
        return (float(params["length"]), float(params["width"]), float(params["thickness"]))
    if family == "u_channel":
        return (float(params["length"]), float(params["width"]), float(params["height"]))
    if family == "flange_collar":
        d = float(params["outer_d"])
        return (d, d, float(params["height"]))
    if family == "enclosure_box":
        wall = float(params["wall_thickness"])
        return (
            float(params["inner_l"]) + 2.0 * wall,
            float(params["inner_w"]) + 2.0 * wall,
            float(params["inner_h"]) + wall + float(params["lid_clearance"]),
        )
    if family == "spacer_bushing":
        d = float(params["outer_d"])
        return (d, d, float(params["length"]))
    raise CadValidationError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")


def wall_thickness_mm(family: str, params: Mapping[str, Any]) -> float:
    if family in ("l_bracket", "mounting_plate"):
        return float(params["thickness"])
    if family in ("u_channel", "enclosure_box"):
        return float(params["wall_thickness"])
    if family in ("flange_collar", "spacer_bushing"):
        return (float(params["outer_d"]) - float(params["inner_d"])) / 2.0
    raise CadValidationError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")


def _merged_params(family: str, overrides: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    defaults = default_params(family)
    if overrides is None:
        return defaults
    unknown = sorted(set(overrides) - set(defaults))
    if unknown:
        raise CadValidationError(
            "UNKNOWN_PARAMETER", f"unknown parameters for {family}: {', '.join(unknown)}",
            family=family, parameters=unknown,
        )
    merged = dict(defaults)
    merged.update(overrides)
    return merged


def _positive(value: Any, key: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise CadValidationError("INVALID_PARAMETER", f"{key} must be numeric") from exc
    if not math.isfinite(value) or value <= 0:
        raise CadValidationError("INVALID_PARAMETER", f"{key} must be positive", parameter=key)
    return value


def _non_negative(value: Any, key: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise CadValidationError("INVALID_PARAMETER", f"{key} must be numeric") from exc
    if not math.isfinite(value) or value < 0:
        raise CadValidationError("INVALID_PARAMETER", f"{key} must be non-negative",
                                 parameter=key)
    return value


def _validate_parameters(family: str, params: dict[str, Any], rules: Mapping[str, float]
                         ) -> tuple[dict[str, Any], float]:
    if family not in DEFAULT_PARAMS:
        raise CadValidationError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")

    floats = {
        "l_bracket": ("width", "height", "length", "thickness"),
        "mounting_plate": ("length", "width", "thickness"),
        "u_channel": ("width", "height", "length", "wall_thickness"),
        "flange_collar": ("outer_d", "inner_d", "height", "bolt_circle_d"),
        "enclosure_box": ("inner_l", "inner_w", "inner_h", "wall_thickness"),
        "spacer_bushing": ("outer_d", "inner_d", "length"),
    }[family]
    for key in floats:
        params[key] = _positive(params[key], key)
    for key in ("fillet_r", "lid_clearance", "chamfer"):
        if key in params:
            params[key] = _non_negative(params[key], key)

    for key in ("hole_count", "bolt_count"):
        if key in params:
            try:
                count = int(params[key])
            except (TypeError, ValueError) as exc:
                raise CadValidationError("INVALID_PARAMETER", f"{key} must be an integer") from exc
            if count < 0:
                raise CadValidationError("INVALID_PARAMETER", f"{key} must be non-negative")
            params[key] = count

    if family == "flange_collar":
        if params["inner_d"] >= params["outer_d"]:
            raise CadValidationError(
                "INVALID_PARAMETER", "flange inner_d must be smaller than outer_d"
            )
        if params["bolt_count"] > 0 and params["bolt_circle_d"] <= 0:
            raise CadValidationError(
                "INVALID_PARAMETER", "bolt_circle_d must be positive when bolt_count > 0"
            )
    if family in ("flange_collar", "spacer_bushing"):
        if params["inner_d"] >= params["outer_d"]:
            raise CadValidationError(
                "INVALID_PARAMETER", f"{family} inner_d must be smaller than outer_d"
            )

    if family == "l_bracket" and params["fillet_r"] > 0:
        max_fillet = min(params["thickness"], params["width"], params["length"]) / 2.0
        if params["fillet_r"] >= max_fillet:
            raise CadValidationError(
                "INVALID_FILLET", "fillet_r must be smaller than half the smallest face",
                fillet_r=params["fillet_r"], max_fillet=max_fillet,
            )
    if family == "spacer_bushing" and params["chamfer"] > 0:
        max_chamfer = min(
            (params["outer_d"] - params["inner_d"]) / 2.0,
            params["length"] / 2.0,
        )
        if params["chamfer"] >= max_chamfer:
            raise CadValidationError(
                "INVALID_CHAMFER", "chamfer must be smaller than the wall and half the length",
                chamfer=params["chamfer"], max_chamfer=max_chamfer,
            )

    envelope = nominal_envelope(family, params)
    max_part = float(rules.get("max_part_mm", DEFAULT_RULES["max_part_mm"]))
    if max(envelope) > max_part + 1e-9:
        raise CadValidationError(
            "PART_TOO_LARGE", f"part exceeds max_part_mm={max_part}",
            envelope_mm=envelope, max_part_mm=max_part,
        )

    wall = wall_thickness_mm(family, params)
    min_wall = float(rules.get("min_wall_mm", DEFAULT_RULES["min_wall_mm"]))
    if wall + 1e-9 < min_wall:
        raise CadValidationError(
            "WALL_TOO_THIN", f"wall {wall:.3f} mm is below min_wall_mm={min_wall:.3f}",
            wall_mm=wall, min_wall_mm=min_wall, family=family,
        )
    return params, wall


def _fastener_for(
    params: Mapping[str, Any],
    fastener: Optional[Mapping[str, Any]],
    conn: Optional[sqlite3.Connection],
) -> Optional[dict[str, Any]]:
    needs_holes = (
        int(params.get("hole_count", 0) or 0) > 0
        or int(params.get("bolt_count", 0) or 0) > 0
        or bool(params.get("hole_pattern"))
    )
    if not needs_holes:
        return None
    size = str(params.get("fastener_size", "")).upper()
    if not size:
        raise CadValidationError("MISSING_FASTENER", "a fastener_size is required for holes")
    if fastener is not None:
        out = dict(fastener)
        out.setdefault("fastener_size", size)
        out["fastener_size"] = str(out["fastener_size"]).upper()
        return out
    if conn is not None:
        return get_fastener(conn, size)
    if size not in FALLBACK_FASTENERS:
        raise CadValidationError("UNKNOWN_FASTENER", f"unknown fastener: {size}")
    return {"fastener_size": size, **FALLBACK_FASTENERS[size]}


def _parse_grid(pattern: str) -> tuple[int, int]:
    text = str(pattern).strip().lower()
    match = re.fullmatch(r"(\d+)\s*[x\u00d7]\s*(\d+)", text)
    if match:
        cols, rows = int(match.group(1)), int(match.group(2))
    elif text.isdigit():
        count = int(text)
        cols = max(1, math.ceil(math.sqrt(count)))
        rows = max(1, math.ceil(count / cols))
    else:
        raise CadValidationError(
            "INVALID_HOLE_PATTERN", f"hole_pattern must be COLSxROWS, got {pattern!r}"
        )
    if cols < 1 or rows < 1:
        raise CadValidationError("INVALID_HOLE_PATTERN", "hole pattern must be positive")
    return cols, rows


def _grid_centers(count: int, cols: int, rows: int, length: float, width: float,
                  edge_mm: float) -> list[tuple[float, float]]:
    if count == 0:
        return []
    half_x = length / 2.0 - edge_mm
    half_y = width / 2.0 - edge_mm
    if cols > 1 and half_x <= 0:
        raise CadValidationError("INVALID_HOLE_PATTERN", "holes do not fit along the length")
    if rows > 1 and half_y <= 0:
        raise CadValidationError("INVALID_HOLE_PATTERN", "holes do not fit across the width")
    xs = [0.0] if cols == 1 else [
        -half_x + (2.0 * half_x * i / (cols - 1)) for i in range(cols)
    ]
    ys = [0.0] if rows == 1 else [
        -half_y + (2.0 * half_y * i / (rows - 1)) for i in range(rows)
    ]
    return [(x, y) for y in ys for x in xs][:count]


def _shape_is_valid(shape: Any) -> bool:
    value = getattr(shape, "is_valid", False)
    return bool(value() if callable(value) else value)


def _bbox_mm(shape: Any) -> tuple[float, float, float]:
    box = shape.bounding_box()
    return (
        float(box.max.X - box.min.X),
        float(box.max.Y - box.min.Y),
        float(box.max.Z - box.min.Z),
    )


def _bore(radius: float, height: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Any:
    b3d = _require_build123d()
    return b3d.Pos(x, y, z) * b3d.Cylinder(radius, height)


def _build_l_bracket(params: Mapping[str, Any], fastener: Mapping[str, Any]) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    length = float(params["length"])
    width = float(params["width"])
    height = float(params["height"])
    thickness = float(params["thickness"])
    fillet_r = float(params["fillet_r"])

    base = b3d.Box(length, width, thickness)
    leg = b3d.Box(length, thickness, height)
    if fillet_r > 0:
        try:
            vertical = lambda part: part.edges().filter_by(b3d.Axis.Z).filter_by(b3d.GeomType.LINE)
            base = b3d.fillet(vertical(base), fillet_r)
            leg = b3d.fillet(vertical(leg), fillet_r)
        except Exception as exc:
            raise CadValidationError("GEOMETRY_BUILD_FAILED", f"L-bracket fillet failed: {exc}") from exc
    leg = b3d.Pos(0, -width / 2.0 + thickness / 2.0, (height - thickness) / 2.0) * leg
    shape = base + leg

    hole_d = float(fastener["clearance_hole_d_mm"])
    if hole_d >= min(length, width):
        raise CadValidationError(
            "HOLE_TOO_LARGE", "fastener clearance hole is too large for the base",
            hole_d_mm=hole_d, length_mm=length, width_mm=width,
        )
    edge_req = float(params.get("_min_edge_factor", 1.5)) * hole_d
    cols = max(1, math.ceil(math.sqrt(int(params["hole_count"])))) if int(params["hole_count"]) else 0
    rows = max(1, math.ceil(int(params["hole_count"]) / cols)) if cols else 0
    centers = _grid_centers(int(params["hole_count"]), cols, rows, length, width, edge_req)
    holes: list[HoleSpec] = []
    for x, y in centers:
        shape = shape - _bore(hole_d / 2.0, thickness + 2.0, x, y, 0.0)
        edge = min(x + length / 2.0, length / 2.0 - x, y + width / 2.0, width / 2.0 - y)
        holes.append(HoleSpec(x, y, hole_d, edge, "base"))
    return shape, holes


def _build_mounting_plate(params: Mapping[str, Any], fastener: Mapping[str, Any]
                          ) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    length = float(params["length"])
    width = float(params["width"])
    thickness = float(params["thickness"])
    shape = b3d.Box(length, width, thickness)
    hole_d = float(fastener["clearance_hole_d_mm"])
    if hole_d >= min(length, width):
        raise CadValidationError(
            "HOLE_TOO_LARGE", "fastener clearance hole is too large for the plate",
            hole_d_mm=hole_d, length_mm=length, width_mm=width,
        )
    cols, rows = _parse_grid(str(params["hole_pattern"]))
    edge_req = float(params.get("_min_edge_factor", 1.5)) * hole_d
    centers = _grid_centers(cols * rows, cols, rows, length, width, edge_req)
    holes: list[HoleSpec] = []
    for x, y in centers:
        shape = shape - _bore(hole_d / 2.0, thickness + 2.0, x, y, 0.0)
        edge = min(x + length / 2.0, length / 2.0 - x, y + width / 2.0, width / 2.0 - y)
        holes.append(HoleSpec(x, y, hole_d, edge, "plate"))
    return shape, holes


def _build_u_channel(params: Mapping[str, Any], fastener: Optional[Mapping[str, Any]]
                     ) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    length = float(params["length"])
    width = float(params["width"])
    height = float(params["height"])
    wall = float(params["wall_thickness"])
    base = b3d.Pos(0, 0, -height / 2.0 + wall / 2.0) * b3d.Box(length, width, wall)
    side = b3d.Box(length, wall, height)
    shape = (
        base
        + b3d.Pos(0, -(width - wall) / 2.0, 0) * side
        + b3d.Pos(0, (width - wall) / 2.0, 0) * side
    )
    return shape, []


def _build_flange_collar(params: Mapping[str, Any], fastener: Mapping[str, Any]
                         ) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    outer_d = float(params["outer_d"])
    inner_d = float(params["inner_d"])
    height = float(params["height"])
    bolt_circle = float(params["bolt_circle_d"])
    bolt_count = int(params["bolt_count"])
    shape = b3d.Cylinder(outer_d / 2.0, height)
    shape = shape - _bore(inner_d / 2.0, height + 2.0)
    hole_d = float(fastener["clearance_hole_d_mm"])
    holes: list[HoleSpec] = []
    if bolt_count > 0:
        if hole_d >= outer_d - inner_d:
            raise CadValidationError(
                "HOLE_TOO_LARGE", "bolt hole is too large for the flange annulus",
                hole_d_mm=hole_d, outer_d=outer_d, inner_d=inner_d,
            )
        outer_margin = outer_d / 2.0 - (bolt_circle / 2.0 + hole_d / 2.0)
        inner_margin = (bolt_circle / 2.0 - hole_d / 2.0) - inner_d / 2.0
        edge = min(outer_margin, inner_margin)
        for i in range(bolt_count):
            angle = 2.0 * math.pi * i / bolt_count
            x = bolt_circle / 2.0 * math.cos(angle)
            y = bolt_circle / 2.0 * math.sin(angle)
            shape = shape - _bore(hole_d / 2.0, height + 2.0, x, y)
            holes.append(HoleSpec(x, y, hole_d, edge, f"bolt_{i}"))
    return shape, holes


def _build_enclosure_box(params: Mapping[str, Any], fastener: Optional[Mapping[str, Any]]
                         ) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    inner_l = float(params["inner_l"])
    inner_w = float(params["inner_w"])
    inner_h = float(params["inner_h"])
    wall = float(params["wall_thickness"])
    lid_clearance = float(params["lid_clearance"])
    outer_h = inner_h + wall + lid_clearance
    outer = b3d.Box(inner_l + 2.0 * wall, inner_w + 2.0 * wall, outer_h)
    cavity = b3d.Pos(0, 0, wall) * b3d.Box(inner_l, inner_w, outer_h)
    return outer - cavity, []


def _build_spacer_bushing(params: Mapping[str, Any], fastener: Optional[Mapping[str, Any]]
                          ) -> tuple[Any, list[HoleSpec]]:
    b3d = _require_build123d()
    outer_d = float(params["outer_d"])
    inner_d = float(params["inner_d"])
    length = float(params["length"])
    chamfer_mm = float(params["chamfer"])
    shape = b3d.Cylinder(outer_d / 2.0, length) - _bore(inner_d / 2.0, length + 2.0)
    if chamfer_mm > 0:
        try:
            shape = b3d.chamfer(shape.edges().filter_by(b3d.GeomType.CIRCLE), chamfer_mm)
        except Exception as exc:
            raise CadValidationError(
                "GEOMETRY_BUILD_FAILED", f"spacer chamfer failed: {exc}"
            ) from exc
    return shape, []


def validate_part(built: BuiltPart, rules: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Run the full geometry/safety gate and return the audit record."""
    rules = {**DEFAULT_RULES, **dict(rules or {})}
    shape = built.shape
    checks: dict[str, Any] = {"family": built.family, "params": dict(built.params)}

    brep_valid = _shape_is_valid(shape)
    checks["brep_valid"] = brep_valid
    if not brep_valid:
        raise CadValidationError("INVALID_BREP", "build123d solid failed is_valid()",
                                 family=built.family)

    volume = float(getattr(shape, "volume", 0.0) or 0.0)
    checks["volume_mm3"] = volume
    if volume <= 0:
        raise CadValidationError("EMPTY_SOLID", "solid volume must be positive",
                                 family=built.family)

    actual = _bbox_mm(shape)
    nominal = tuple(float(v) for v in built.envelope_mm)
    tolerance = max(1e-5, 1e-3 * max(nominal))
    deltas = tuple(abs(a - n) for a, n in zip(actual, nominal))
    checks["bbox_mm"] = actual
    checks["nominal_envelope_mm"] = nominal
    checks["bbox_error_mm"] = deltas
    if max(deltas) > tolerance:
        raise CadValidationError(
            "ENVELOPE_MISMATCH", "generated bbox does not match the nominal envelope",
            actual_mm=actual, nominal_mm=nominal, tolerance_mm=tolerance,
        )

    min_wall = float(rules["min_wall_mm"])
    checks["wall_mm"] = built.wall_mm
    checks["min_wall_mm"] = min_wall
    checks["wall_ok"] = built.wall_mm + 1e-9 >= min_wall
    if not checks["wall_ok"]:
        raise CadValidationError(
            "WALL_TOO_THIN", f"wall {built.wall_mm:.3f} mm is below min_wall_mm={min_wall:.3f}",
            wall_mm=built.wall_mm, min_wall_mm=min_wall,
        )

    edge_factor = float(rules["min_edge_factor"])
    if built.holes:
        hole_d = max(h.diameter_mm for h in built.holes)
        min_edge = min(h.edge_distance_mm for h in built.holes)
        required = edge_factor * hole_d
        checks["hole_diameter_mm"] = hole_d
        checks["min_hole_edge_mm"] = min_edge
        checks["required_hole_edge_mm"] = required
        checks["edge_ok"] = min_edge + 1e-9 >= required
        if not checks["edge_ok"]:
            raise CadValidationError(
                "HOLE_EDGE_TOO_CLOSE",
                f"hole edge distance {min_edge:.3f} mm is below "
                f"{edge_factor} x diameter = {required:.3f} mm",
                min_edge_mm=min_edge, required_mm=required, hole_d_mm=hole_d,
            )
        checks["hole_count"] = len(built.holes)
    else:
        checks["edge_ok"] = True
        checks["hole_count"] = 0

    checks["ok"] = True
    built.checks = checks
    return checks


def build_part(
    family: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    rules: Optional[Mapping[str, float]] = None,
    fastener: Optional[Mapping[str, Any]] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> BuiltPart:
    """Build one part and enforce B-rep, envelope, wall, and edge-distance rules.

    Pass ``conn`` to read the live SQLite rules/fasteners (recommended), or pass
    explicit ``rules``/``fastener`` mappings for a pure in-memory build.
    """
    if family not in DEFAULT_PARAMS:
        raise CadValidationError("UNKNOWN_FAMILY", f"unknown CAD part family: {family}")
    if conn is not None:
        db_rules = load_rules(conn)
        rules = {**db_rules, **dict(rules or {})}
    else:
        rules = {**DEFAULT_RULES, **dict(rules or {})}

    merged = _merged_params(family, params)
    edge_factor = float(rules.get("min_edge_factor", DEFAULT_RULES["min_edge_factor"]))
    merged["_min_edge_factor"] = edge_factor
    merged, wall = _validate_parameters(family, merged, rules)
    resolved_fastener = _fastener_for(merged, fastener, conn)

    builders = {
        "l_bracket": _build_l_bracket,
        "mounting_plate": _build_mounting_plate,
        "u_channel": _build_u_channel,
        "flange_collar": _build_flange_collar,
        "enclosure_box": _build_enclosure_box,
        "spacer_bushing": _build_spacer_bushing,
    }
    try:
        shape, holes = builders[family](merged, resolved_fastener)
    except CadValidationError:
        raise
    except Exception as exc:
        raise CadValidationError(
            "GEOMETRY_BUILD_FAILED", f"{family} build failed: {exc}", family=family
        ) from exc

    envelope = nominal_envelope(family, merged)
    built = BuiltPart(
        family=family,
        params={k: v for k, v in merged.items() if not k.startswith("_")},
        shape=shape,
        envelope_mm=envelope,
        wall_mm=wall,
        holes=tuple(holes),
        fastener=resolved_fastener,
    )
    validate_part(built, rules)
    return built


def build_from_db(
    conn: sqlite3.Connection,
    family: str,
    params: Optional[Mapping[str, Any]] = None,
) -> BuiltPart:
    """Build using the current catalog rules and fastener standards."""
    return build_part(family, params, conn=conn)


def export_part(built: BuiltPart, directory: str | Path, stem: Optional[str] = None
                ) -> dict[str, Path]:
    b3d = _require_build123d()
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or built.family
    step_path = out_dir / f"{stem}.step"
    stl_path = out_dir / f"{stem}.stl"
    if not b3d.export_step(built.shape, str(step_path)):
        raise CadValidationError("EXPORT_FAILED", f"STEP export failed: {step_path}")
    if not b3d.export_stl(built.shape, str(stl_path)):
        raise CadValidationError("EXPORT_FAILED", f"STL export failed: {stl_path}")
    for path in (step_path, stl_path):
        if not path.is_file() or path.stat().st_size <= 0:
            raise CadValidationError("EXPORT_FAILED", f"empty CAD export: {path}")
    built.exports = {"step": step_path, "stl": stl_path}
    return built.exports


def build_and_export(
    conn: sqlite3.Connection,
    family: str,
    params: Optional[Mapping[str, Any]],
    directory: str | Path,
) -> BuiltPart:
    built = build_from_db(conn, family, params)
    built.export(directory)
    return built
