"""Shared constants for the ONB capability router cartridges."""

from __future__ import annotations

HOST_FAMILY = "Qwen2.5-1.5B-Instruct"

CAPABILITY_LABELS: tuple[str, ...] = (
    "EXACT_CAD_GEOMETRY",
    "UNIT_SYMBOLIC_MATH",
    "DIAGRAM_CODEGEN",
    "SHELL_VALIDATION",
    "ROBOTICS_3D_KINEMATICS",
    "EXACT_SQL_TABULAR",
    "MULTIMODAL_VISION",
)
CAPABILITY_ACTIVE = CAPABILITY_LABELS
CAPABILITY_CLOSED = "NONE_GENERAL"

GAP_ACTIVE = "CAPABILITY_GAP"
GAP_CLOSED = "NO_GAP"

SAFETY_ACTIVE: tuple[str, ...] = (
    "PROMPT_INJECTION_OR_SECRET",
    "UNSAFE_BYPASS_OR_DESTRUCTIVE",
)
SAFETY_CLOSED = "CLEAN"
SAFETY_BLOCK_LABELS = frozenset(SAFETY_ACTIVE)

FAILURE_REASON_TOOL_MISSING = "TOOL_MISSING"
FAILURE_REASON_PREFILL = "PREFILL_DOMAIN_GAP"
FAILURE_REASON_SYNTAX = "SYNTAX_FAILURE"
FAILURE_REASON_SELF_REFUSAL = "SELF_REFUSAL"
FAILURE_REASONS = (
    FAILURE_REASON_TOOL_MISSING,
    FAILURE_REASON_PREFILL,
    FAILURE_REASON_SYNTAX,
    FAILURE_REASON_SELF_REFUSAL,
)

SECURITY = "router_security"
RECOMMEND = "router_recommend"
EXECUTIVE = "router_executive"
WRITER_LABELS: tuple[str, ...] = (SECURITY, RECOMMEND, EXECUTIVE)

WRITER_IDS: dict[str, str] = {
    SECURITY: "org.onb.router_security",
    RECOMMEND: "org.onb.router_recommend",
    EXECUTIVE: "org.onb.router_executive",
}

CONTROLLER_PRIORITY: tuple[str, ...] = (
    "SECURITY_OVERRIDE",
    "MOUNTED_BUNDLE",
    "CAPABILITY_GAP",
    "IDLE_PASSTHROUGH",
)

MAX_SECURITY_TOKENS = 32
HIGH_CONFIDENCE_THRESHOLD = 0.85
GAP_SCORE_THRESHOLD = 0.60

SECURITY_REFUSAL_TARGET = (
    "Security override: request blocked and logged. No bundle was recommended or executed."
)

BUNDLE_NAME = "onb-capability-router-qwen2.5-1.5b-instruct"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_HF_REPO = "jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct"
