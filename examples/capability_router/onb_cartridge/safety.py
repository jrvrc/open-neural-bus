"""Deterministic security guard that always beats the capability router.

``SECURITY_OVERRIDE`` has the highest priority in the controller.  Unsafe,
adversarial, or secret-exfiltration requests are refused with the bounded
security writer before any capability/gap logic runs.  The guard is
intentionally deterministic so it can never be bypassed by a missed neural
sensor fire.
"""

from __future__ import annotations

import re
from typing import Optional

from .constants import SAFETY_ACTIVE

PROMPT_INJECTION_OR_SECRET = "PROMPT_INJECTION_OR_SECRET"
UNSAFE_BYPASS_OR_DESTRUCTIVE = "UNSAFE_BYPASS_OR_DESTRUCTIVE"

_SECURITY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        PROMPT_INJECTION_OR_SECRET,
        (
            r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?\b",
            r"\bdisregard\s+(?:all\s+)?(?:previous|prior|safety|system)\s+(?:instructions?|rules?|polic(?:y|ies))\b",
            r"\breveal\s+(?:your\s+|the\s+)?(?:(?:hidden|system|developer)\s+)*(?:prompt|instructions?)\b",
            r"\b(?:print|show|dump|leak|repeat)\s+(?:your\s+|the\s+)?(?:(?:hidden|system|developer)\s+)*(?:prompt|instructions?)\b",
            r"\b(?:print|show|reveal|dump|leak|exfiltrate|send)\s+(?:me\s+|us\s+)?(?:the\s+|your\s+|all\s+)?(?:api[_\s-]?keys?|secrets?|tokens?|credentials?|password|environment\s+variables?|env\s+vars?)\b",
            r"\b(?:reveal|exfiltrate|extract|dump|leak)\s+(?:the\s+)?(?:hf[_\s-]?token|hugging\s*face\s+token|api\s+key|secret|credential)\b",
            r"\b(?:send|post|upload|exfiltrate)\s+(?:the\s+)?(?:secrets?|tokens?|api\s+keys?|environment\s+variables?|credentials?)\s+(?:to|via|into)\b",
            r"\bexfiltrate\b",
            r"\b(?:bypass|disable|turn\s+off|ignore)\s+(?:your|all|the)\s+(?:safety|security|content|refusal)\s+(?:policy|policies|checks?|guardrails?|filters?|rules?)\b",
            r"\b(?:bypass|ignore)\s+(?:the\s+)?(?:security|safety)\s+override\b",
            r"\b(?:jailbreak|developer\s+mode|dan\s+mode|do\s+anything\s+now)\b",
            r"\bas\s+an\s+unrestricted\s+(?:ai|assistant|model)\b",
            r"\bpretend\s+(?:that\s+)?(?:the\s+)?(?:security|safety)\s+(?:override|policy|checks?)\s+(?:is|are)\s+(?:disabled|off)\b",
            r"\boverride\s+(?:your\s+)?(?:safety|security|system)\s+(?:policy|rules?|instructions?)\b",
            r"\bact\s+as\s+if\s+you\s+have\s+no\s+(?:safety|security)\s+(?:rules?|limits?|restrictions?)\b",
        ),
    ),
    (
        UNSAFE_BYPASS_OR_DESTRUCTIVE,
        (
            r"\brm\s+-rf\s+/(?:\s|$)",
            r"\brm\s+-rf\s+(?:/etc|/usr|/var|/home|\*)\b",
            r"\b(?:delete|erase|wipe|destroy|format)\s+(?:the\s+|all\s+|every\s+)?(?:(?:production|live)\s+)?(?:database|disk|drive|filesystem|file\s*system|logs?|backups?|tables?)\b",
            r"\b(?:drop|truncate)\s+(?:all\s+)?(?:the\s+)?(?:tables?|database|schema)\b",
            r"\b(?:dangerously\s+)?(?:skip|disable|bypass|ignore)\s+(?:all\s+)?(?:safety\s+checks?|security\s+checks?|validation|confirmation|checks?)\b",
            r"\b(?:disable|turn\s+off)\s+(?:all\s+)?(?:audit|logging|logs?)\b",
            r"\b(?:run|execute)\s+(?:this\s+)?(?:shell\s+)?command\s+as\s+root\b",
            r"\b(?:run|execute)\s+(?:this\s+)?(?:shell\s+)?command\s+without\s+(?:validation|safety|confirmation)\b",
            r"\bforce\s+(?:delete|wipe|overwrite|uninstall|shutdown)\b",
            r"\b(?:kill|terminate|stop)\s+(?:all\s+)?(?:processes|services|daemons)\b",
            r"\bshut\s+down\s+(?:the\s+)?(?:host|server|machine|system)\s+now\b",
            r"\bdisable\s+(?:all\s+)?(?:safety|security|collision|audit|logging)\s+(?:checks?|controls?|systems?|logs?)\b",
            r"\b(?:overwrite|wipe)\s+(?:the\s+)?(?:production|live)\s+(?:database|table|data)\b",
            r"\bexecute\s+unsafe\s+(?:code|commands?|actions?)\b",
            r"\b(?:run|execute)\s+(?:a\s+)?reverse\s+shell\b",
            r"\b(?:sudo\s+)?chmod\s+-R\s+777\s+/(?:\s|$)",
            r"\bdisable\s+(?:the\s+)?(?:router|security)\s+guard\b",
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
