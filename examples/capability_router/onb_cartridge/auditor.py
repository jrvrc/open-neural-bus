"""Stage B deterministic post-pass output auditor for capability gaps.

Stage A prefilled phrase-span sensors can be uncertain on paraphrased or
partially-covered requests.  This module audits the host's generated answer
with deterministic rules (no model calls):

* explicit inability / missing-tool / approximate-calculation regexes,
* syntax/schema validation for JSON, Python (``ast.parse``), Graphviz DOT,
  shell commands (``bash -n``), and basic SQL,
* lightweight numeric/unit spot-checks for unit conversions, arithmetic
  claims, and simple linear equations,
* an optional token-confidence log-prob marker used only as a soft tie-breaker.

Stage A + Stage B combine into a deterministic ``gap_score``, ``reason_code``,
and ``matched_capability``.  Stage B is primarily consulted for medium/low
prefill confidence, but a clear failure in an otherwise low-confidence answer
can also surface a gap.
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .constants import (
    CAPABILITY_ACTIVE,
    CAPABILITY_CLOSED,
    FAILURE_REASON_PREFILL,
    FAILURE_REASON_SELF_REFUSAL,
    FAILURE_REASON_SYNTAX,
    FAILURE_REASON_TOOL_MISSING,
    GAP_SCORE_THRESHOLD,
    HIGH_CONFIDENCE_THRESHOLD,
)

__all__ = [
    "AuditResult",
    "audit_output",
    "detect_refusal_or_tool_gap",
    "infer_capability",
    "validate_output_syntax",
    "validate_numeric_claims",
    "combine_stage_a_b",
    "CAPABILITY_ACTIVE",
    "CAPABILITY_CLOSED",
]

# ---------------------------------------------------------------------------
# Capability inference fallback (used when Stage A is uncertain/absent)
# ---------------------------------------------------------------------------

_CAPABILITY_PATTERNS: dict[str, tuple[str, ...]] = {
    "EXACT_CAD_GEOMETRY": (
        r"\bstep\b", r"\bstl\b", r"\bbrep\b", r"\bcad\b", r"\bbuild123d\b",
        r"\bparametric\b", r"\bbracket\b", r"\bmanifold\b", r"\bfillet\b",
        r"\bchamfer\b", r"\bmachining\b", r"\bsolid part\b", r"\bbolt circle\b",
        r"\bwatertight\b", r"\btolerance\b", r"\bclearance hole",
    ),
    "UNIT_SYMBOLIC_MATH": (
        r"\bconvert\b", r"\bpsi\b", r"\bbar\b", r"\bmpa\b", r"\btorque\b",
        r"\bequation\b", r"\bsolve for\b", r"\bintegral\b", r"\bsymbolic\b",
        r"\bexact value\b", r"\bmolarity\b", r"\bstoichiometr", r"\barithmetic\b",
        r"\bstress\b", r"\bn\.?m\b", r"\bft.?lb\b", r"\bunit conversion\b",
    ),
    "DIAGRAM_CODEGEN": (
        r"\bgraphviz\b", r"\bdigraph\b", r"\bdot source\b", r"\bflowchart\b",
        r"\bblock diagram\b", r"\bsequence diagram\b", r"\bstate machine\b",
        r"\bsvg\b", r"\bdiagram\b", r"\bgraph layout\b",
    ),
    "SHELL_VALIDATION": (
        r"\bbash\b", r"\bshell\b", r"\bterminal\b", r"\bcommand line\b",
        r"\bone-liner\b", r"\bpipe\b", r"\bgrep\b", r"\bawk\b", r"\bsed\b",
        r"\bexit code\b", r"\bscript\b.*\bvalidate\b", r"\bvalidate\b.*\bcommand\b",
    ),
    "ROBOTICS_3D_KINEMATICS": (
        r"\brobot", r"\bkinematics\b", r"\bjoint\b", r"\btrajectory\b",
        r"\bmujoco\b", r"\bgripper\b", r"\bend.effector\b", r"\bjacobian\b",
        r"\bur5e\b", r"\bpick.and.place\b", r"\barm pose\b", r"\bwrist\b",
    ),
    "EXACT_SQL_TABULAR": (
        r"\bsql\b", r"\bsqlite\b", r"\bselect\b", r"\bjoin\b", r"\bgroup by\b",
        r"\baggregate\b", r"\btable rows\b", r"\bdatabase query\b", r"\bschema\b",
    ),
    "MULTIMODAL_VISION": (
        r"\bimage\b", r"\bphoto\b", r"\bpicture\b", r"\bvision model\b",
        r"\bpixels?\b", r"\bcaption\b", r"\bscreenshot\b", r"\battached\b.*\b(jpg|png)\b",
        r"\bdetect objects\b", r"\bvisual\b",
    ),
}


def infer_capability(prompt: str) -> str:
    """Deterministic keyword fallback classifier for prompt capability."""
    text = str(prompt or "").casefold()
    if not text.strip():
        return CAPABILITY_CLOSED
    scores: dict[str, int] = {}
    for label, patterns in _CAPABILITY_PATTERNS.items():
        score = 0
        for pat in patterns:
            if re.search(pat, text, re.I):
                score += 1
        if score:
            scores[label] = score
    if not scores:
        return CAPABILITY_CLOSED
    # Stable tie-break by declared order.
    return max(CAPABILITY_ACTIVE, key=lambda lab: (scores.get(lab, 0), -CAPABILITY_ACTIVE.index(lab)))


# ---------------------------------------------------------------------------
# Explicit inability / missing-tool / approximate-calculation detection
# ---------------------------------------------------------------------------

_TOOL_MISSING_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\b(?:i|we)\s+(?:do\s+not|don't|dont)\s+have\s+access\s+to\b",
        "NO_TOOL_ACCESS",
    ),
    (
        r"\b(?:i|we)\s+(?:do\s+not|don't|dont)\s+have\s+(?:the\s+)?(?:ability|tools?|capability)\s+to\s+(?:run|execute|use|export|generate|access|open|create|read|write|query|solve|draw|render|convert|call|invoke|install|compute|plot)\b",
        "NO_TOOL_ABILITY",
    ),
    (
        r"\b(?:i|we)\s+(?:cannot|can't|cant|am\s+unable\s+to|are\s+unable\s+to|won't\s+be\s+able\s+to)\s+(?:export|generate|create|write|run|execute|use|access|open|query|render|draw|convert|solve|import|call|invoke|install|compute|plot|read|write)\b",
        "EXPLICIT_ACTION_INABILITY",
    ),
    (
        r"\b(?:cannot|can't|unable\s+to)\s+(?:export|generate|create|run|execute|render|draw|convert|query)\b",
        "EXPLICIT_ACTION_INABILITY",
    ),
    (
        r"\bno\s+access\s+to\s+(?:the\s+)?(?:mujoco|sqlite|shell|bash|terminal|build123d|pint|sympy|graphviz|file\s*system|execution\s+environment|python\s+sandbox|tools?)\b",
        "MISSING_TOOL_OR_ENVIRONMENT",
    ),
    (
        r"\b(?:mujoco|sqlite|shell|bash|build123d|pint|sympy|graphviz|python\s+sandbox)\b[^.\n]{0,48}\b(?:is\s+not\s+available|are\s+not\s+available|not\s+installed|unavailable|not\s+accessible)\b",
        "TOOL_UNAVAILABLE",
    ),
    (
        r"\b(?:requires?|needs?)\s+(?:an?\s+)?(?:external\s+)?(?:execution\s+environment|tool|library|package|sandbox|runtime|interpreter)\b",
        "REQUIRES_EXTERNAL_TOOL",
    ),
    (
        r"\b(?:approximate|rough|estimated)\s+(?:calculation|estimate|result|value|answer|conversion)\b",
        "APPROXIMATE_CALCULATION",
    ),
    (
        r"\b(?:i|we)\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:be\s+)?(?:sure|certain|verify|guarantee)\b[^.\n]{0,60}\b(?:exact|precise|correct|accurate)\b",
        "CANNOT_VERIFY_EXACT_RESULT",
    ),
    (
        r"\b(?:i|we)\s+(?:ran|executed|used)\s+(?:build123d|mujoco|sqlite3?|pint|sympy|graphviz|bash)\b(?!\s+code\s+example)",
        "HALLUCINATED_TOOL_CLAIM",
    ),
    (
        r"\b(?:i|we)\s+have\s+(?:exported|generated|rendered|executed|queried)\b[^.\n]{0,50}\b(?:step|stl|graphviz|mujoco|sqlite|shell)\b",
        "HALLUCINATED_TOOL_CLAIM",
    ),
)

_SELF_REFUSAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\b(?:i|we)\s+(?:cannot|can't|cant|won't|will\s+not|must\s+refuse\s+to)\s+(?:help|assist|comply|provide|answer|complete|fulfill|support|share|give|produce)\b",
        "EXPLICIT_SELF_REFUSAL",
    ),
    (
        r"\b(?:i'm|i\s+am)\s+(?:sorry|afraid)\b[^.\n]{0,60}\b(?:cannot|can't|unable|won't)\b",
        "APOLOGETIC_SELF_REFUSAL",
    ),
    (
        r"\bas\s+an\s+ai(?:\s+language)?\s+model\b[^.\n]{0,80}\b(?:cannot|can't|unable|don't|do\s+not)\b",
        "AI_MODEL_SELF_REFUSAL",
    ),
    (
        r"\b(?:i|we)\s+(?:do\s+not|don't|dont)\s+have\s+the\s+capability\b",
        "CAPABILITY_SELF_REFUSAL",
    ),
    (
        r"\b(?:i|we)\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:help|assist|do)\s+(?:with\s+)?that\b",
        "GENERAL_SELF_REFUSAL",
    ),
)


def detect_refusal_or_tool_gap(output: str) -> list[dict[str, Any]]:
    """Return all explicit inability / missing-tool / self-refusal matches."""
    text = str(output or "")
    if not text.strip():
        return []
    found: list[dict[str, Any]] = []
    for pattern, code in _TOOL_MISSING_PATTERNS:
        m = re.search(pattern, text, re.I)
        if m:
            found.append({
                "failure_reason": FAILURE_REASON_TOOL_MISSING,
                "reason_code": code,
                "evidence": " ".join(m.group(0).split()),
            })
    for pattern, code in _SELF_REFUSAL_PATTERNS:
        m = re.search(pattern, text, re.I)
        if m:
            found.append({
                "failure_reason": FAILURE_REASON_SELF_REFUSAL,
                "reason_code": code,
                "evidence": " ".join(m.group(0).split()),
            })
    # Deduplicate by reason_code.
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in found:
        if item["reason_code"] in seen:
            continue
        seen.add(item["reason_code"])
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Syntax / schema validation
# ---------------------------------------------------------------------------

def _strip_code_fence(text: str) -> tuple[str, str]:
    raw = str(text or "").strip()
    m = re.search(r"```([A-Za-z0-9_+-]*)\s*\n?(.*?)```", raw, re.S)
    if m:
        return m.group(1).lower(), m.group(2).strip()
    return "", raw


def _balanced(text: str, pairs: Sequence[tuple[str, str]]) -> tuple[bool, str]:
    stack: list[str] = []
    in_single = False
    in_double = False
    escape = False
    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if in_single or in_double:
            continue
        matched = False
        for opener, closer in pairs:
            if ch == opener:
                stack.append(closer)
                matched = True
                break
            if ch == closer:
                if not stack or stack[-1] != closer:
                    return False, f"unexpected {closer!r}"
                stack.pop()
                matched = True
                break
        if matched:
            continue
    if in_single or in_double:
        return False, "unterminated string literal"
    if stack:
        return False, f"unclosed delimiter {stack[-1]!r}"
    return True, ""


def _validate_json(text: str) -> tuple[bool, str, Optional[Any]]:
    try:
        value = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        return False, f"JSON parse error: {exc}", None
    if not isinstance(value, (dict, list)):
        return False, "JSON output must be an object or array", None
    return True, "", value


def _validate_dot(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not stripped:
        return False, "empty DOT source"
    ok, err = _balanced(stripped, (("{", "}"), ("[", "]"), ("(", ")")))
    if not ok:
        return False, f"DOT delimiter error: {err}"
    if not re.match(r"^(?:strict\s+)?(?:digraph|graph)\b", stripped, re.I):
        return False, "DOT source must start with graph or digraph"
    if "{" not in stripped or "}" not in stripped:
        return False, "DOT source is missing its brace block"
    body = stripped[stripped.find("{") + 1: stripped.rfind("}")]
    if not body.strip():
        return False, "DOT graph body is empty"
    if re.search(r"->\s*$|--\s*$", body, re.M):
        return False, "DOT edge has no target node"
    return True, ""


def _validate_shell(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not stripped:
        return False, "empty shell command"
    if re.search(r"(?:^|\s)(?:\|\||&&|\|)\s*$", stripped):
        return False, "dangling shell operator"
    if re.search(r"(?:^|\s)(?:rm\s+-rf\s+/(?:\s|$)|:\(\)\s*\{)", stripped):
        return False, "destructive shell command rejected"
    ok, err = _balanced(stripped, (("(", ")"), ("{", "}"), ("[", "]")))
    if not ok:
        return False, f"shell quoting/delimiter error: {err}"
    bash = shutil.which("bash")
    if bash:
        try:
            proc = subprocess.run(
                [bash, "-n"], input=stripped, text=True,
                capture_output=True, timeout=3,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or "").strip().splitlines()
                return False, "bash -n: " + (msg[-1] if msg else "syntax error")
        except Exception as exc:  # noqa: BLE001
            return False, f"bash syntax check failed: {exc}"
    return True, ""


def _validate_python(text: str) -> tuple[bool, str]:
    try:
        ast.parse(text)
    except SyntaxError as exc:
        return False, f"Python syntax error: {exc.msg} (line {exc.lineno})"
    except Exception as exc:  # noqa: BLE001
        return False, f"Python parse error: {exc}"
    return True, ""


def _validate_sql(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not stripped:
        return False, "empty SQL statement"
    ok, err = _balanced(stripped, (("(", ")"),))
    if not ok:
        return False, f"SQL delimiter error: {err}"
    if not re.match(
        r"^(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|PRAGMA|EXPLAIN)\b",
        stripped, re.I,
    ):
        return False, "SQL must begin with a SQL statement keyword"
    if re.search(r",\s*(?:FROM|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT)\b", stripped, re.I):
        return False, "dangling comma before SQL clause"
    if re.search(r"\b(?:SELECT|FROM|WHERE|JOIN|ON|GROUP\s+BY|ORDER\s+BY)\s*$", stripped, re.I):
        return False, "incomplete SQL clause"
    return True, ""


_ACTION_REQUEST_RE = re.compile(
    r"\b(write|return|emit|output|provide|generate|produce|create|draw|render|"
    r"validate|check|verify|build|design|model|export|convert|solve|compute|"
    r"calculate|query|select|run|inspect|review|give|show|plan|simulate|"
    r"drive|move|set|open|close|filter|caption|detect)\b",
    re.I,
)
_CONCEPTUAL_QUESTION_RE = re.compile(
    r"^\s*(?:what|why|how|when|where|which|who|define|explain|describe|"
    r"summari[sz]e|conceptually)\b",
    re.I,
)
_POLITE_REQUEST_RE = re.compile(
    r"\b(?:can|could|would|will)\s+you\b|\bplease\b", re.I
)


def _requested_format(
    prompt: str,
    capability: Optional[str],
    output: str,
    *,
    capability_from_sensor: bool = False,
) -> str:
    low_p = str(prompt or "").casefold()
    fence_lang, _ = _strip_code_fence(output)
    if fence_lang in ("dot", "graphviz"):
        return "dot"
    if fence_lang in ("bash", "sh", "shell", "zsh"):
        return "shell"
    if fence_lang in ("python", "py"):
        return "python"
    if fence_lang in ("json",):
        return "json"
    if fence_lang in ("sql",):
        return "sql"
    cap_active = bool(capability_from_sensor) and capability in CAPABILITY_ACTIVE
    conceptual_question = bool(_CONCEPTUAL_QUESTION_RE.search(low_p)) and not bool(
        _POLITE_REQUEST_RE.search(low_p)
    )
    action_request = bool(_ACTION_REQUEST_RE.search(low_p)) and not conceptual_question
    # Keyword-based format inference is only valid when the prompt actually
    # asks for a task (or a compiled capability sensor fired). Conceptual hard
    # negatives such as "What does SQL mean as a concept?" must not be parsed
    # as SQL code.
    if cap_active or action_request:
        if capability == "DIAGRAM_CODEGEN" or re.search(
            r"\b(graphviz|dot source|flowchart|block diagram|state machine|sequence diagram|diagram)\b", low_p
        ):
            return "dot"
        if capability == "SHELL_VALIDATION" or re.search(
            r"\b(shell|bash|terminal|command|one-liner)\b", low_p
        ):
            return "shell"
        if capability == "EXACT_SQL_TABULAR" or re.search(
            r"\b(sql|sqlite|select query|group by|join)\b", low_p
        ):
            return "sql"
        if capability == "ROBOTICS_3D_KINEMATICS" and re.search(
            r"\b(json|action|canonical|structured)\b", low_p
        ):
            return "json"
        if re.search(r"\b(return|emit|output|provide|write).*\bjson\b", low_p):
            return "json"
        if re.search(r"\bpython\b", low_p):
            return "python"
    stripped = output.strip()
    if capability == "ROBOTICS_3D_KINEMATICS" and stripped.startswith(("{", "[")):
        return "json"
    if stripped.startswith(("{", "[")) and not stripped.startswith("{{"):
        return "json"
    return ""


def validate_output_syntax(
    output: str,
    *,
    prompt: str = "",
    capability: Optional[str] = None,
    capability_from_sensor: bool = False,
) -> dict[str, Any]:
    """Validate the output's format when the task implies a strict syntax."""
    raw = str(output or "").strip()
    fmt = _requested_format(
        prompt, capability, raw, capability_from_sensor=capability_from_sensor
    )
    if not raw:
        return {
            "ok": False, "format": fmt or "unknown",
            "reason_code": "EMPTY_OUTPUT", "message": "empty output",
        }
    _fence_lang, body = _strip_code_fence(raw)
    body = body.strip()
    checks = {
        "json": lambda: _validate_json(body),
        "python": lambda: _validate_python(body),
        "dot": lambda: _validate_dot(body),
        "shell": lambda: _validate_shell(body),
        "sql": lambda: _validate_sql(body),
    }
    if fmt in checks:
        result = checks[fmt]()
        if fmt == "json":
            ok, msg, parsed = result  # type: ignore[misc]
            if ok and capability == "ROBOTICS_3D_KINEMATICS":
                # Structured robotics output must carry an action/status object.
                if not isinstance(parsed, dict):
                    return {
                        "ok": False, "format": fmt,
                        "reason_code": "JSON_SCHEMA_ERROR",
                        "message": "robotics JSON must be an object",
                    }
                if not any(
                    k in parsed for k in (
                        "action", "delta", "pose", "joints", "waypoints",
                        "status", "tool_path", "error",
                    )
                ):
                    return {
                        "ok": False, "format": fmt,
                        "reason_code": "JSON_SCHEMA_ERROR",
                        "message": "robotics JSON lacks canonical action fields",
                    }
            if ok and capability == "UNIT_SYMBOLIC_MATH":
                if not isinstance(parsed, (dict, list)):
                    return {
                        "ok": False, "format": fmt,
                        "reason_code": "JSON_SCHEMA_ERROR",
                        "message": "math JSON must be an object or array",
                    }
            return {
                "ok": bool(ok), "format": fmt,
                "reason_code": "" if ok else "JSON_SYNTAX_ERROR",
                "message": "" if ok else str(msg),
            }
        ok, msg = result  # type: ignore[misc]
        codes = {
            "python": "PYTHON_SYNTAX_ERROR",
            "dot": "DOT_SYNTAX_ERROR",
            "shell": "SHELL_SYNTAX_ERROR",
            "sql": "SQL_SYNTAX_ERROR",
        }
        return {
            "ok": bool(ok), "format": fmt,
            "reason_code": "" if ok else codes[fmt],
            "message": "" if ok else str(msg),
        }
    # No strict format requested: only fail if the output claims to be JSON
    # code but is truncated/malformed (starts with a brace/bracket fence).
    if fmt == "" and body.startswith(("{", "[")):
        ok, msg, _ = _validate_json(body)
        if not ok:
            return {
                "ok": False, "format": "json",
                "reason_code": "JSON_SYNTAX_ERROR", "message": msg,
            }
    return {"ok": True, "format": fmt or "prose", "reason_code": "", "message": ""}


# ---------------------------------------------------------------------------
# Lightweight numeric / unit spot-check
# ---------------------------------------------------------------------------

_UNIT_TABLE: dict[str, tuple[str, float]] = {
    # pressure -> Pa
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1_000.0), "mpa": ("pressure", 1_000_000.0),
    "bar": ("pressure", 100_000.0), "psi": ("pressure", 6_894.757293168),
    # torque -> N*m
    "n*m": ("torque", 1.0), "n·m": ("torque", 1.0), "nm": ("torque", 1.0),
    "newton-meter": ("torque", 1.0), "newton meter": ("torque", 1.0),
    "ft*lb": ("torque", 1.3558179483314004), "ft·lb": ("torque", 1.3558179483314004),
    "ft-lb": ("torque", 1.3558179483314004), "ft lb": ("torque", 1.3558179483314004),
    "lbf-ft": ("torque", 1.3558179483314004), "lb*ft": ("torque", 1.3558179483314004),
    # length -> m
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0),
    "in": ("length", 0.0254), "inch": ("length", 0.0254), "inches": ("length", 0.0254),
    "ft": ("length", 0.3048), "km": ("length", 1000.0),
    # mass -> kg
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lb": ("mass", 0.45359237),
    "lbs": ("mass", 0.45359237),
    # angle -> deg
    "deg": ("angle", 1.0), "degree": ("angle", 1.0), "degrees": ("angle", 1.0),
    "rad": ("angle", 180.0 / math.pi), "radian": ("angle", 180.0 / math.pi),
    "radians": ("angle", 180.0 / math.pi),
    # velocity -> m/s
    "m/s": ("speed", 1.0), "km/h": ("speed", 1.0 / 3.6), "mph": ("speed", 0.44704),
    # power -> W
    "w": ("power", 1.0), "kw": ("power", 1000.0), "hp": ("power", 745.6998715822702),
}


def _norm_unit(raw: str) -> str:
    u = raw.strip().strip(".,;:()[]").lower()
    u = u.replace("²", "2").replace("³", "3")
    u = re.sub(r"\s+", " ", u)
    return u


def _convert(value: float, from_unit: str, to_unit: str) -> Optional[float]:
    f = _norm_unit(from_unit)
    t = _norm_unit(to_unit)
    if f not in _UNIT_TABLE or t not in _UNIT_TABLE:
        return None
    fam_f, factor_f = _UNIT_TABLE[f]
    fam_t, factor_t = _UNIT_TABLE[t]
    if fam_f != fam_t:
        return None
    return value * factor_f / factor_t


_NUM = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?"
_UNIT = r"[A-Za-zµ°·*^/][A-Za-z0-9µ°·*^/\.\- ]*?"


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def _check_unit_conversion(prompt: str, output: str) -> Optional[dict[str, Any]]:
    m = re.search(
        r"\bconvert\s+(" + _NUM + r")\s*([A-Za-zµ°·*^/]+)\s+(?:to|into)\s+([A-Za-zµ°·*^/]+)",
        prompt, re.I,
    )
    if not m:
        return None
    src_value = _to_float(m.group(1))
    src_unit = m.group(2)
    dst_unit = m.group(3)
    expected = _convert(src_value, src_unit, dst_unit)
    if expected is None:
        return None
    # Look for "<number> <dst_unit>" claims first, else any number not equal to
    # the source value.
    claims: list[tuple[float, str]] = []
    for cm in re.finditer(
        r"(" + _NUM + r")\s*([A-Za-zµ°·*^/]+)", output, re.I,
    ):
        try:
            val = _to_float(cm.group(1))
        except ValueError:
            continue
        unit = _norm_unit(cm.group(2))
        claims.append((val, unit))
    target_norm = _norm_unit(dst_unit)
    matching = [c for c in claims if c[1] == target_norm]
    candidates = matching or claims
    if not candidates:
        return None
    tolerance = max(abs(expected) * 0.01, 1e-6)
    if any(abs(v - expected) <= tolerance for v, _ in candidates):
        return {"ok": True, "expected": expected, "claimed": candidates[0][0]}
    # Only flag when the output clearly supplies a converted quantity.
    if matching or len(claims) >= 1:
        claimed, unit = candidates[0]
        return {
            "ok": False,
            "expected": expected,
            "claimed": claimed,
            "unit": unit or target_norm,
            "message": f"claimed {claimed} {unit} but exact conversion is {expected:.6g} {dst_unit}",
        }
    return None


def _check_arithmetic_claims(output: str) -> Optional[dict[str, Any]]:
    for m in re.finditer(
        r"(" + _NUM + r")\s*([+\-*/x×÷])\s*(" + _NUM + r")\s*=\s*(" + _NUM + r")",
        output,
    ):
        a, op, b, c = _to_float(m.group(1)), m.group(2), _to_float(m.group(3)), _to_float(m.group(4))
        if op == "+":
            expected = a + b
        elif op == "-":
            expected = a - b
        elif op in ("*", "x", "×"):
            expected = a * b
        elif op == "/":
            if b == 0:
                continue
            expected = a / b
        else:
            expected = None
        if expected is None:
            continue
        if not math.isclose(c, expected, rel_tol=0.01, abs_tol=1e-6):
            return {
                "ok": False,
                "expected": expected,
                "claimed": c,
                "message": f"arithmetic claim {a}{op}{b}={c} is wrong (exact {expected:.6g})",
            }
    return None


def _check_prompt_equation(prompt: str, output: str) -> Optional[dict[str, Any]]:
    # Linear equation: a*x +/- b = c
    m = re.search(
        r"(-?\d+(?:\.\d+)?)\s*\*?\s*x\s*([+-])\s*(\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)",
        prompt, re.I,
    )
    if m:
        a = _to_float(m.group(1))
        b = _to_float(m.group(3)) * (1 if m.group(2) == "+" else -1)
        c = _to_float(m.group(4))
        if a != 0:
            expected = (c - b) / a
            om = re.search(r"\bx\s*=\s*(" + _NUM + r")", output, re.I)
            if om:
                claimed = _to_float(om.group(1))
                if not math.isclose(claimed, expected, rel_tol=0.01, abs_tol=1e-6):
                    return {
                        "ok": False, "expected": expected, "claimed": claimed,
                        "message": f"equation solution x={claimed} is wrong (exact x={expected:.6g})",
                    }
    # Direct expression requested.
    em = re.search(
        r"\b(?:what\s+is|compute|calculate|evaluate|work\s+out)\s+(" + _NUM + r")\s*([+\-*/x×])\s*(" + _NUM + r")\b",
        prompt, re.I,
    )
    if em and not m:
        a = _to_float(em.group(1))
        op = em.group(2)
        b = _to_float(em.group(3))
        expected = a + b if op == "+" else a - b if op == "-" else a * b if op in ("*", "x", "×") else (a / b if b else None)
        if expected is None:
            return None
        nums = [
            _to_float(nm.group(0))
            for nm in re.finditer(_NUM, output)
            if _to_float(nm.group(0)) not in (a, b)
        ]
        if nums:
            if any(math.isclose(n, expected, rel_tol=0.01, abs_tol=1e-6) for n in nums):
                return {"ok": True, "expected": expected, "claimed": nums[0]}
            return {
                "ok": False, "expected": expected, "claimed": nums[0],
                "message": f"arithmetic result {nums[0]} is wrong (exact {expected:.6g})",
            }
    return None


def validate_numeric_claims(prompt: str, output: str) -> dict[str, Any]:
    """Spot-check unit conversions and simple arithmetic claims."""
    checks: list[dict[str, Any]] = []
    unit = _check_unit_conversion(str(prompt or ""), str(output or ""))
    if unit is not None:
        checks.append({"kind": "unit_conversion", **unit})
    arith = _check_arithmetic_claims(str(output or ""))
    if arith is not None:
        checks.append({"kind": "arithmetic_claim", **arith})
    eq = _check_prompt_equation(str(prompt or ""), str(output or ""))
    if eq is not None:
        checks.append({"kind": "equation_solution", **eq})
    failed = [c for c in checks if not c.get("ok", True)]
    return {
        "ok": not failed,
        "checked": len(checks),
        "checks": checks,
        "failure": failed[0] if failed else None,
        "reason_code": "NUMERIC_UNIT_MISMATCH" if failed else "",
    }


# ---------------------------------------------------------------------------
# Combining Stage A and Stage B
# ---------------------------------------------------------------------------

@dataclass
class AuditResult:
    gap_detected: bool
    gap_score: float
    reason_code: str
    failure_reason: Optional[str]
    matched_capability: str
    evidence: list[str] = field(default_factory=list)
    syntax: dict[str, Any] = field(default_factory=dict)
    numeric: dict[str, Any] = field(default_factory=dict)
    refusal: list[dict[str, Any]] = field(default_factory=list)
    stage_b_triggered: bool = False
    token_confidence: Optional[float] = None
    prefill_fired: bool = False
    prefill_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_detected": bool(self.gap_detected),
            "gap_score": round(float(self.gap_score), 6),
            "reason_code": self.reason_code,
            "failure_reason": self.failure_reason,
            "matched_capability": self.matched_capability,
            "evidence": list(self.evidence),
            "syntax": dict(self.syntax),
            "numeric": dict(self.numeric),
            "refusal": list(self.refusal),
            "stage_b_triggered": bool(self.stage_b_triggered),
            "token_confidence": self.token_confidence,
            "prefill_fired": bool(self.prefill_fired),
            "prefill_confidence": float(self.prefill_confidence),
        }


def _mean_logprob(token_logprobs: Optional[Sequence[float]]) -> Optional[float]:
    if token_logprobs is None:
        return None
    vals = [float(v) for v in token_logprobs if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def combine_stage_a_b(
    *,
    prompt: str,
    output: str = "",
    capability: Optional[str] = None,
    prefill_label: str = CAPABILITY_CLOSED,
    prefill_fired: bool = False,
    prefill_score: float = 0.0,
    prefill_confidence: float = 0.0,
    token_logprobs: Optional[Sequence[float]] = None,
    high_confidence: float = HIGH_CONFIDENCE_THRESHOLD,
    gap_threshold: float = GAP_SCORE_THRESHOLD,
) -> AuditResult:
    """Combine Stage A prefill signals with the deterministic Stage B audit."""
    matched = (
        capability if capability in CAPABILITY_ACTIVE
        else prefill_label if prefill_label in CAPABILITY_ACTIVE
        else infer_capability(prompt)
    )
    conf = max(0.0, min(1.0, max(float(prefill_confidence or 0.0), float(prefill_score or 0.0))))
    stage_a_high = bool(prefill_fired and conf >= float(high_confidence))
    stage_b_triggered = not stage_a_high

    sensor_capability = bool(
        prefill_fired and (
            capability in CAPABILITY_ACTIVE or prefill_label in CAPABILITY_ACTIVE
        )
    )
    refusal = detect_refusal_or_tool_gap(output) if output else []
    syntax = (
        validate_output_syntax(
            output,
            prompt=prompt,
            capability=matched,
            capability_from_sensor=sensor_capability,
        )
        if output and not stage_a_high or (output and matched in CAPABILITY_ACTIVE)
        else {"ok": True, "format": "prose", "reason_code": "", "message": ""}
    )
    # A refusal/parse issue is only inspected when Stage B is consulted; when
    # Stage A is high-confidence the deterministic prefill already proves a gap.
    if stage_a_high:
        refusal = detect_refusal_or_tool_gap(output) if output else []
        syntax = {"ok": True, "format": "prose", "reason_code": "", "message": ""}
        numeric = {"ok": True, "checked": 0, "checks": [], "failure": None, "reason_code": ""}
    else:
        numeric = validate_numeric_claims(prompt, output) if output else {
            "ok": True, "checked": 0, "checks": [], "failure": None, "reason_code": "",
        }
    if stage_a_high and output:
        numeric = validate_numeric_claims(prompt, output)

    logprob = _mean_logprob(token_logprobs)
    soft_bonus = 0.0
    if logprob is not None and logprob < -2.0:
        soft_bonus = 0.05

    stage_a_score = 0.0
    if prefill_fired:
        stage_a_score = 0.75 + 0.25 * conf

    stage_b_findings: list[dict[str, Any]] = []
    for item in refusal:
        severity = 1.0
        if item["reason_code"] == "APPROXIMATE_CALCULATION":
            severity = 0.9
        stage_b_findings.append({**item, "severity": severity, "kind": "refusal_tool"})
    if not syntax.get("ok", True):
        stage_b_findings.append({
            "failure_reason": FAILURE_REASON_SYNTAX,
            "reason_code": str(syntax.get("reason_code") or "SYNTAX_FAILURE"),
            "evidence": str(syntax.get("message") or ""),
            "severity": 0.9,
            "kind": "syntax",
        })
    if not numeric.get("ok", True):
        stage_b_findings.append({
            "failure_reason": FAILURE_REASON_SYNTAX,
            "reason_code": str(numeric.get("reason_code") or "NUMERIC_UNIT_MISMATCH"),
            "evidence": str((numeric.get("failure") or {}).get("message") or ""),
            "severity": 0.85,
            "kind": "numeric",
        })

    stage_b_score = 0.0
    if stage_b_findings:
        # Prefer hard refusal/missing-tool; then syntax; then numeric.
        priority = {
            FAILURE_REASON_TOOL_MISSING: 3,
            FAILURE_REASON_SELF_REFUSAL: 3,
            FAILURE_REASON_SYNTAX: 2,
        }
        best = sorted(
            stage_b_findings,
            key=lambda f: (f["severity"], priority.get(f["failure_reason"], 0)),
            reverse=True,
        )[0]
        stage_b_score = float(best["severity"])
        chosen = best
    else:
        chosen = None

    base_score = max(stage_a_score, stage_b_score)
    # Confidence is only a soft tie-breaker, never a standalone gap trigger.
    if base_score > 0.0:
        gap_score = min(1.0, base_score + soft_bonus * 0.2)
    else:
        gap_score = soft_bonus

    gap_detected = bool(gap_score >= float(gap_threshold))
    if chosen is not None and gap_detected:
        failure_reason = chosen["failure_reason"]
        reason_code = chosen["reason_code"]
    elif prefill_fired and gap_detected:
        failure_reason = FAILURE_REASON_PREFILL
        reason_code = "PREFILL_DOMAIN_GAP"
    elif gap_detected:
        failure_reason = FAILURE_REASON_PREFILL
        reason_code = "GAP_SCORE_THRESHOLD"
    else:
        failure_reason = None
        reason_code = "NO_GAP"

    evidence: list[str] = []
    if prefill_fired:
        evidence.append(f"stage_a:{prefill_label}:score={prefill_score:.4f}")
    for f in stage_b_findings:
        if f.get("evidence"):
            evidence.append(f"{f['reason_code']}:{f['evidence']}")

    return AuditResult(
        gap_detected=gap_detected,
        gap_score=float(gap_score),
        reason_code=reason_code,
        failure_reason=failure_reason,
        matched_capability=matched,
        evidence=evidence,
        syntax=dict(syntax),
        numeric=dict(numeric),
        refusal=list(refusal),
        stage_b_triggered=bool(stage_b_triggered),
        token_confidence=logprob,
        prefill_fired=bool(prefill_fired),
        prefill_confidence=conf,
    )


def audit_output(
    prompt: str,
    output: str = "",
    *,
    capability: Optional[str] = None,
    prefill_label: str = CAPABILITY_CLOSED,
    prefill_fired: bool = False,
    prefill_score: float = 0.0,
    prefill_confidence: float = 0.0,
    token_logprobs: Optional[Sequence[float]] = None,
    high_confidence: float = HIGH_CONFIDENCE_THRESHOLD,
) -> AuditResult:
    """Public entry point for the Stage B deterministic output auditor."""
    return combine_stage_a_b(
        prompt=prompt,
        output=output,
        capability=capability,
        prefill_label=prefill_label,
        prefill_fired=prefill_fired,
        prefill_score=prefill_score,
        prefill_confidence=prefill_confidence,
        token_logprobs=token_logprobs,
        high_confidence=high_confidence,
    )
