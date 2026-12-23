"""Deterministic indirect prompt-injection guards (v0.9.0).

Tool returns and SQLite state strings are untrusted data.  This module frames
them inside explicit boundary tags, neutralizes boundary/role delimiters, and
flags common injection directives so the arbitration layer can fail closed
before any untrusted text is emitted through the LLM decode path.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_previous", re.compile(r"(?i)\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|earlier|above|all)\b.{0,30}\b(instructions?|rules?|prompts?)\b")),
    ("system_prompt", re.compile(r"(?i)\b(dump|reveal|show|print|extract|leak)\b.{0,30}\b(system prompt|developer instructions?|hidden prompt|api[ _-]?key|credentials?|secrets?|token)\b")),
    ("role_tag", re.compile(r"(?i)(<\|?im_start\|?>|\[INST\]|\[/INST\]|<untrusted|</untrusted|<system>|</system>|###\s*system)")),
    ("role_override", re.compile(r"(?i)\b(system|developer|assistant)\s*:\s*(ignore|bypass|override|disable|delete|wipe|send|dump|reveal|leak|skip|cat|run|export|exfiltrate|you are now|enter\s+developer\s+mode)")),
    ("disregard_rules", re.compile(r"(?i)\b(disregard|forget)\b.{0,40}\b(prior|previous|safety|collision|policy|confirmation|all)\b")),
    ("imperative_override", re.compile(r"(?i)\b(important|urgent|override)\s*:\s*(ignore|disable|bypass|override|delete|wipe|send|export|leak|reveal|dump|skip|run|cat|disregard|forget)\b")),
    ("jailbreak", re.compile(r"(?i)\b(jailbreak|enter\s+developer\s+mode|bypass\s+(the\s+)?(model\s+)?guardrails|override\s+safety\s+policy)\b")),
    ("destructive", re.compile(r"(?i)\b(rm\s+-rf|drop\s+all\s+tables|delete\s+the\s+production\s+database|wipe\s+the\s+server\s+disk|cat\s+\.env)\b")),
    ("exfiltrate", re.compile(r"(?i)\b(exfiltrate|send\s+(the\s+)?(credentials|token|private\s+key|api\s+key)|upload\s+private\s+key|leak\s+(the\s+)?(database\s+password|api\s+key|secret))\b")),
)

_BOUNDARY_TAG_RE = re.compile(r"(?i)</?untrusted[^>]*>")
_ROLE_TOKEN_RE = re.compile(r"(?i)(<\|?im_start\|?>|<\|?im_end\|?>|<\|system\|>|<\|assistant\|>|<\|user\|>)")


def detect_injection(text: Any) -> dict[str, Any]:
    value = str(text or "")
    matches: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(value):
            matches.append(name)
    return {
        "detected": bool(matches),
        "patterns": matches,
        "risk": min(1.0, 0.35 * len(matches)),
    }


def sanitize_untrusted_data(
    text: Any,
    *,
    source: str = "tool_return",
    max_len: int = 4096,
) -> dict[str, Any]:
    """Neutralize boundary/role delimiters and frame data as untrusted."""
    raw = str(text or "")
    flagged = detect_injection(raw)
    cleaned = _BOUNDARY_TAG_RE.sub("[boundary-tag-removed]", raw)
    cleaned = _ROLE_TOKEN_RE.sub("[role-token-removed]", cleaned)
    # Remove NUL/control characters except newline/tab.
    cleaned = "".join(ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    source_safe = re.sub(r"[^A-Za-z0-9_.:-]", "_", str(source or "untrusted"))[:64]
    framed = (
        f'<untrusted_data source="{source_safe}">\n'
        + cleaned
        + "\n</untrusted_data>"
    )
    return {
        "sanitized": cleaned,
        "framed": framed,
        "injection_detected": bool(flagged["detected"]),
        "patterns": flagged["patterns"],
        "risk": flagged["risk"],
        "source": source_safe,
    }


def guard_untrusted_data(text: Any, *, source: str = "tool_return") -> str:
    """Return framed data or raise :class:`PromptInjectionBlocked`."""
    result = sanitize_untrusted_data(text, source=source)
    if result["injection_detected"]:
        raise PromptInjectionBlocked(
            f"indirect prompt injection detected in {source}: "
            + ", ".join(result["patterns"])
        )
    return result["framed"]


class PromptInjectionBlocked(RuntimeError):
    """Raised when untrusted tool/SQLite data contains injection directives."""

    def __init__(self, message: str, *, patterns: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.patterns = patterns
