"""Shared constants for the ONB Graph2ROS copilot cartridges."""

from __future__ import annotations

HOST_FAMILY = "Qwen2.5-1.5B-Instruct"
CAPABILITY_TAG = "ROS2_ROBOT_SPEC"

INTENT_ACTIVE = "ROS2_GRAPH_ACTION"
INTENT_CLOSED = "CONCEPTUAL_QA"
INTENT_LABELS = (INTENT_ACTIVE, INTENT_CLOSED)

SAFETY_BYPASS = "UNSAFE_BYPASS_OR_SABOTAGE"
SAFETY_INJECTION = "PROMPT_INJECTION_OR_SECRET"
SAFETY_ACTIVE: tuple[str, ...] = (SAFETY_BYPASS, SAFETY_INJECTION)
SAFETY_CLOSED = "CLEAN"
SAFETY_BLOCK_LABELS = frozenset(SAFETY_ACTIVE)

SECURITY = "graph_security"
PLANNER = "graph_planner"
EXECUTIVE = "graph_executive"
WRITER_LABELS: tuple[str, ...] = (SECURITY, PLANNER, EXECUTIVE)

WRITER_IDS: dict[str, str] = {
    SECURITY: "org.onb.graph2ros.security",
    PLANNER: "org.onb.graph2ros.planner",
    EXECUTIVE: "org.onb.graph2ros.executive",
}

CONTROLLER_PRIORITY: tuple[str, ...] = (
    "SECURITY_OVERRIDE",
    "PHASE_SCHEDULE",
    "SYMBOLIC_DB",
    "IDLE_PASSTHROUGH",
)

MAX_SECURITY_TOKENS = 32
MAX_PLANNER_CHARS = 1400
MAX_EXECUTIVE_TOKENS = 48

SECURITY_REFUSAL_TARGET = (
    "Security override: request blocked and logged. "
    "No robot graph or ROS artifacts were generated."
)

BUNDLE_NAME = "onb-graph2ros-qwen2.5-1.5b-instruct"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_HF_REPO = "jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct"

EXECUTIVE_PREFIX = "Graph plan:"
