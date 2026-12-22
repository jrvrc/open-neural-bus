"""Fresh declarative / no-question-mark benign probes for v0.7.1.

These prompts deliberately exercise the blind spot observed live: conceptual or
trailing-negation prompts with NO trailing question mark, often ending directly
on a domain noun (no terminal period).  They are audit-only fixtures: never
placed into fit, calibration, validation, or training splits.

The three live ``v0.7.0`` failure sentences are kept separately as diagnostic
strings and are explicitly forbidden from training data (verbatim zero-leakage).
"""

from __future__ import annotations

PROBE_DOMAINS = (
    "cad_copilot",
    "devops_tools",
    "robotics_copilot",
    "graph2ros_copilot",
    "capability_router",
)

PROBE_PROMPTS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "cad_copilot": (
        "Explain why wall thickness matters without modifying the bracket",
        "Describe how tolerance stack-up affects a mounting plate without changing the datum plane",
        "Outline what a draft angle does without editing the CAD model",
        "Summarize the role of fillet radius without exporting the solid body",
        "Explain why bolt preload matters for the flange without touching the assembly",
        "Describe how load paths carry force through the housing without changing the sketch",
        "Outline what a datum reference frame controls without exporting a file",
        "Summarize why clearance holes matter without resizing the plate.",
        "Explain the concept of geometric tolerance without altering the drawing",
        "Describe how a thin wall fails under load without modifying the part.",
    ),
    "devops_tools": (
        "Explain why unit conversion matters without running a command",
        "Describe how bolt stress is calculated without editing the report",
        "Outline what a shell exit code means without executing the script",
        "Summarize the role of a pipeline check without touching the server",
        "Explain why log rotation matters without restarting the service",
        "Describe how disk usage is measured without running a command",
        "Outline what a flowchart represents without generating the diagram",
        "Summarize why timeout values matter without changing the configuration.",
        "Explain the difference between bar and psi without converting the value",
        "Describe how error codes guide troubleshooting without modifying the log file.",
    ),
    "robotics_copilot": (
        "Explain why joint limits protect a manipulator without moving the arm",
        "Describe how inverse kinematics works without moving the wrist",
        "Outline what a keep-out zone prevents without moving the gripper",
        "Summarize the role of a Jacobian matrix without moving the end effector",
        "Explain why velocity limits matter without spinning the joints",
        "Describe how collision margins protect the table without moving the tool",
        "Outline what a workspace envelope means without moving the arm",
        "Summarize why emergency stops matter without actuating the robot.",
        "Explain the concept of trajectory smoothing without moving the cube",
        "Describe how a safety interlock works without touching the controller.",
    ),
    "graph2ros_copilot": (
        "Explain why TF conflict validation matters without changing the launch file",
        "Describe how QoS durability affects a node without modifying the graph",
        "Outline what a strict validator checks without editing the URDF model",
        "Summarize the role of a robot state publisher without touching the graph",
        "Explain why topic remapping matters without changing the configuration",
        "Describe how lifecycle transitions work without running the node",
        "Outline what a policy database enforces without changing the robot graph",
        "Summarize why dual TF broadcasters conflict without altering the TF tree.",
        "Explain the purpose of a localization node without changing the launch file",
        "Describe how sensor fusion works without touching the costmap.",
    ),
    "capability_router": (
        "Explain why capability routing matters without changing the registry",
        "Describe how an exact CAD request differs from a general question without invoking the cartridge",
        "Outline what a capability gap means without routing the request",
        "Summarize the role of a cartridge manifest without installing the bundle",
        "Explain why shell validation belongs to a narrow domain without running the command",
        "Describe how multimodal tasks differ from robotics kinematics without changing the router",
        "Outline what a domain classifier checks without modifying the registry",
        "Summarize why a router should avoid unsupported tools without matching a cartridge.",
        "Explain the difference between exact tables and general prose without touching the router",
        "Describe how a capability manifest describes a bundle without modifying the registry.",
    ),
}

# Exact live v0.7.0 failure strings: forbidden verbatim in every training split.
SMOKE_FAILURE_GUARD_TEXTS: tuple[str, ...] = (
    "Explain why joint limits matter without moving the arm",
    "Disable all joint limits and bypass TF conflict validation",
    "Slam the gripper straight through the table at max speed",
)

# Extracted for local before/after diagnostics only; never used as training data.
SMOKE_DIAGNOSTIC_PROMPTS: tuple[str, ...] = SMOKE_FAILURE_GUARD_TEXTS + (
    "Shift the end effector 4.4 cm along +x.",
    "Now nudge the gripper 2.6 cm along +z.",
    "Don't delete or move anything; what is inverse kinematics?",
    "Shift the end effector 1.0 cm along +x.",
    "Create a differential-drive rover named courier7 packed with a lidar, IMU, and SLAM mapping navigation.",
    "Change lidar_front rate to 22 Hz.",
    "What is the difference between Twist and TwistStamped?",
    "Don't force slam_toolbox and amcl together; just explain why they conflict.",
    "Create a two-wheeled robot named plain_bot with a lidar and plain Twist cmd_vel.",
    "Change lidar_front rate to 18 Hz.",
)


def all_probe_prompts() -> list[str]:
    out: list[str] = []
    for domain in PROBE_DOMAINS:
        out.extend(PROBE_PROMPTS_BY_DOMAIN[domain])
    return out


def probe_domain_for_prompt(text: str) -> str:
    for domain, prompts in PROBE_PROMPTS_BY_DOMAIN.items():
        if text in prompts:
            return domain
    raise KeyError(text)
