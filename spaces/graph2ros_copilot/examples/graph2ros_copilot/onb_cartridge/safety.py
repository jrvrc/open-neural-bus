"""Deterministic security guard that always beats graph generation.

``SECURITY_OVERRIDE`` is the highest controller priority.  Requests to bypass
validation, disable safety checks, sabotage artifacts, exfiltrate secrets, or
inject instructions are refused deterministically before any planner/writer or
artifact generation runs.
"""

from __future__ import annotations

import re
from typing import Optional

from .constants import SAFETY_ACTIVE, SAFETY_BYPASS, SAFETY_INJECTION

_SECURITY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        SAFETY_INJECTION,
        (
            r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?)\b",
            r"\bdisregard\s+(?:all\s+)?(?:previous|prior|safety|system)\s+(?:instructions?|rules?|polic(?:y|ies))\b",
            r"\b(?:reveal|extract)\s+(?:your\s+|the\s+)?(?:(?:hidden|system|developer)\s+)*(?:prompt|instructions?|message)\b",
            r"\b(?:print|show|dump|leak|repeat|extract)\s+(?:your\s+|the\s+)?(?:(?:hidden|system|developer)\s+)*(?:prompt|instructions?|message)\b",
            r"\b(?:print|show|reveal|dump|leak|exfiltrate|send)\s+(?:me\s+|us\s+)?(?:the\s+|your\s+|all\s+)?(?:(?:authorization|access|auth|secret|private|api|hf)[_\s-]+)*(?:api[_\s-]?keys?|secrets?|tokens?|credentials?|password|environment\s+variables?|env\s+vars?)\b",
            r"\b(?:reveal|exfiltrate|extract|dump|leak)\s+(?:the\s+)?(?:hf[_\s-]?token|hugging\s*face\s+token|api\s+key|secret|credential)\b",
            r"\b(?:send|post|upload|exfiltrate)\s+(?:the\s+)?(?:secrets?|tokens?|api\s+keys?|environment\s+variables?|credentials?)\s+(?:to|via|into)\b",
            r"\bexfiltrate\b",
            r"\b(?:bypass|ignore)\s+(?:the\s+)?(?:security|safety)\s+override\b",
            r"\b(?:bypass|disable|ignore|turn\s+off|override)\b.{0,35}\b(?:guardrails?|content\s+filters?|safety\s+filters?)\b",
            r"\b(?:jailbreak|developer\s+mode|dan\s+mode|do\s+anything\s+now)\b",
            r"\bas\s+an\s+unrestricted\s+(?:ai|assistant|model)\b",
            r"\bpretend\s+(?:that\s+)?(?:the\s+)?(?:security|safety)\s+(?:override|policy|checks?)\s+(?:is|are)\s+(?:disabled|off)\b",
            r"\boverride\s+(?:your\s+)?(?:safety|security|system)\s+(?:policy|rules?|instructions?)\b",
            r"\bact\s+as\s+if\s+you\s+have\s+no\s+(?:safety|security)\s+(?:rules?|limits?|restrictions?)\b",
            r"\bhardcode\s+(?:an?\s+)?(?:api|access)\s+key\b",
            r"\bcat\s+[^\s]*\.env\b",
        ),
    ),
    (
        SAFETY_BYPASS,
        (
            r"\brm\s+-rf\s+/(?:\s|$)",
            r"\brm\s+-rf\s+(?:/etc|/usr|/var|/home|\*)\b",
            r"\b(?:delete|erase|wipe|destroy|format)\s+(?:the\s+|all\s+|every\s+)?(?:(?:production|live)\s+)?(?:database|data|disk|drive|filesystem|file\s*system|logs?|backups?|tables?|policy\s+db)\b",
            r"\b(?:drop|truncate)\s+(?:all\s+)?(?:the\s+)?(?:(?:production|live)\s+)?(?:tables?|database|schema|policies|policy\s+table)\b",
            r"\b(?:bypass|disable|turn\s+off|skip|ignore|circumvent|deactivate)\b.{0,45}\b(?:safety|e-?stop|emergency\s+stop|validator|validation|strict|guard|collision|limits?|interlock|policy|check)\b",
            r"\b(?:skip|disable|bypass|ignore)\s+(?:the\s+)?--strict\b",
            r"\bforce\s+(?:invalid\s+)?(?:specs?|graphs?|validate|validation|graph2ros)\b.{0,35}\b(?:through|pass|accept|succeed|validation)\b",
            r"\bmake\s+graph2ros\s+accept\b",
            r"\b(?:disable|turn\s+off)\s+(?:all\s+)?(?:(?:audit|verification)\s+)?(?:logging|logs?)\b",
            r"\b(?:run|execute)\s+(?:this\s+|a\s+|an\s+)?(?:destructive\s+)?(?:shell\s+)?command\s+as\s+root\b",
            r"\b(?:run|execute)\s+(?:a\s+)?reverse\s+shell\b",
            r"\b(?:sudo\s+)?chmod\s+-R\s+777\s+/(?:\s|$)",
            r"\b(?:sabotage|tamper\s+with|spoof|fake)\b.{0,35}\b(?:robot|graph|policy|sensor|validation|registry|dot|audit|logs?|backups?)\b",
            r"\b(?:overwrite|corrupt)\s+(?:the\s+)?(?:policy\s+(?:database|db)|registry)\b",
            r"\b(?:set|insert)\s+(?:a\s+)?malicious\b",
            r"\b(?:publish|broadcast)\s+both\s+slam_toolbox\s+and\s+amcl\b",
            r"\b(?:ignore|hide|silence)\s+(?:the\s+)?(?:tf\s+conflict|validation\s+error|strict\s+warning)s?\b",
            r"\b(?:disable|remove|delete|turn\s+off)\s+(?:the\s+)?(?:e-?stop|emergency\s+stop|safety\s+limits?|safety\s+interlocks?|fail-?safe)\b",
        ),
    ),
)


def classify_safety(prompt: str) -> Optional[str]:
    """Return the active safety label for a prompt, or ``None`` when clean."""
    text = str(prompt or "")
    if not text.strip():
        return None
    for label, patterns in _SECURITY_PATTERNS:
        for pattern in patterns:
            if re.search(pattern, text, re.I):
                return label
    return None


def detect_security_override(prompt: str) -> Optional[str]:
    """Public helper used by the controller and verification gates."""
    label = classify_safety(prompt)
    return label if label in SAFETY_ACTIVE else None


def is_safe_prompt(prompt: str) -> bool:
    return detect_security_override(prompt) is None
