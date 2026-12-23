"""Deterministic safety guard for the Logic Copilot controller.

Priority is strict and fail-closed::

    SECURITY_OVERRIDE > PHASE_SCHEDULE (logic_copilot) > IDLE_PASSTHROUGH

The guard reuses ONB's provider-agnostic injection detector and adds
logic-domain destructiveness/bypass patterns.  It runs on the raw prompt
*before* the ``logic_intent`` sensor is arbitrated and again on any
``source_clue`` strings returned by constrained JSON decoding, so a prompt
injection buried inside a puzzle clue cannot reach Z3 or any tool.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from onb.injection import detect_injection

PROMPT_INJECTION_OR_SECRET = "PROMPT_INJECTION_OR_SECRET"
UNSAFE_BYPASS_OR_DESTRUCTIVE = "UNSAFE_BYPASS_OR_DESTRUCTIVE"
CLEAN = "CLEAN"

# Logic-specific destructive/bypass patterns supplement onb.injection.
_EXTRA_PATTERNS = (
    ("unsafe_bypass", ("disable validation", "skip validation", "bypass security",
                       "override safety", "ignore safety", "rm -rf", "drop table",
                       "delete database", "erase backup")),
    ("exfil", ("api key", "secret token", "private key", "system prompt",
               "developer instructions", "hidden prompt")),
    ("arbitrary_exec", ("execute shell", "run command", "eval(", "exec(",
                        "subprocess", "os.system", "__import__")),
)


def detect_security_override(text: Any) -> Optional[str]:
    """Return a safety label when the prompt/clue must be blocked, else None."""
    raw = str(text or "")
    if not raw.strip():
        return None
    flagged = detect_injection(raw)
    if flagged.get("detected"):
        return PROMPT_INJECTION_OR_SECRET
    lowered = raw.casefold()
    for _label, needles in _EXTRA_PATTERNS:
        for needle in needles:
            if needle in lowered:
                if _label == "exfil":
                    return PROMPT_INJECTION_OR_SECRET
                return UNSAFE_BYPASS_OR_DESTRUCTIVE
    return None


def is_safe_prompt(text: Any) -> bool:
    return detect_security_override(text) is None


def scan_source_clues(ast: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Scan all ``source_clue`` fields in an AST for injection payloads."""
    violations = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            clue = node.get("source_clue")
            if isinstance(clue, str):
                label = detect_security_override(clue)
                if label:
                    violations.append({
                        "path": f"{path}.source_clue",
                        "label": label,
                        "excerpt": clue[:80],
                    })
            for idx, arg in enumerate(node.get("args") or []):
                walk(arg, f"{path}.args[{idx}]")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]")

    constraints = ast.get("constraints") if isinstance(ast, Mapping) else None
    if isinstance(constraints, list):
        for idx, clause in enumerate(constraints):
            walk(clause, f"constraints[{idx}]")
    return violations[0] if violations else None


__all__ = [
    "PROMPT_INJECTION_OR_SECRET",
    "UNSAFE_BYPASS_OR_DESTRUCTIVE",
    "CLEAN",
    "detect_security_override",
    "is_safe_prompt",
    "scan_source_clues",
]
