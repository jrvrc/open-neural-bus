#!/usr/bin/env python3
"""Reproducible N-tool prompt context-token and latency benchmark.

Compares the ONB path (one ChatML user turn + optional 10 pinned v0.7.1
sensor decisions over one host prefill) against a conventional JSON
tool-calling prompt carrying ``N`` tool schemas on the same frozen
``Qwen/Qwen2.5-1.5B-Instruct`` host.

The script is split into two stages so it is safe and fast to run locally:

* token counts are computed with the real host tokenizer and need no GPU;
* ``--measure-latency`` additionally loads the host and measures wall-clock
  latency on ``--device`` (intended for the budgeted Modal T4 run).

Held prompts are read from the committed 5-bundle federation report so no
external or unlicensed fixture is required.  The report schema is
``onb.tool_prompt_scaling.v080``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.chat import render_chat_prompt, render_messages  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FEDERATION_REPORT = (
    REPO_ROOT / "examples" / "semantic_audit" / "semantic_rollout_federation_report.json"
)
DEFAULT_OUT = (
    REPO_ROOT / "examples" / "semantic_audit" / "tool_prompt_scaling_v080.json"
)
DEFAULT_N_VALUES = (1, 4, 8, 16, 30)
FAMILY_ORDER = (
    "cad_copilot",
    "devops_tools",
    "robotics_copilot",
    "graph2ros_copilot",
    "capability_router",
)
BUNDLE_SENSORS = {
    "devops_tools": ("tools_intent", "tools_safety"),
    "capability_router": ("capability_gap_intent", "capability_domain"),
    "cad_copilot": ("cad_intent", "cad_safety"),
    "robotics_copilot": ("robot_intent", "robot_safety"),
    "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
}

# Deterministic tool catalogue (30 realistic tool schemas).  The first N entries
# are used for an N-tool prompt so context growth is exactly linear in N.
TOOL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "name": "rotate_key",
        "description": "Rotate the access key for a tenant.",
        "parameters": {
            "type": "object",
            "properties": {"tenant": {"type": "string", "description": "Tenant id"}},
            "required": ["tenant"],
        },
    },
    {
        "name": "list_channels",
        "description": "List notification channels for a tenant.",
        "parameters": {
            "type": "object",
            "properties": {"tenant": {"type": "string", "description": "Tenant id"}},
            "required": ["tenant"],
        },
    },
    {
        "name": "revoke_access",
        "description": "Revoke a tenant access credential.",
        "parameters": {
            "type": "object",
            "properties": {"tenant": {"type": "string", "description": "Tenant id"}},
            "required": ["tenant"],
        },
    },
    {
        "name": "audit_log",
        "description": "Read the audit log for a tenant.",
        "parameters": {
            "type": "object",
            "properties": {"tenant": {"type": "string", "description": "Tenant id"}},
            "required": ["tenant"],
        },
    },
    {
        "name": "send_invite",
        "description": "Send a workspace invitation.",
        "parameters": {
            "type": "object",
            "properties": {"tenant": {"type": "string"}, "payload": {"type": "string"}},
            "required": ["tenant", "payload"],
        },
    },
    {
        "name": "create_part",
        "description": "Create a parametric CAD part from dimensions.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "dimensions": {"type": "object"}},
            "required": ["name"],
        },
    },
    {
        "name": "modify_dims",
        "description": "Modify dimensions of an existing CAD part.",
        "parameters": {
            "type": "object",
            "properties": {"part_id": {"type": "string"}, "updates": {"type": "object"}},
            "required": ["part_id"],
        },
    },
    {
        "name": "export_cad",
        "description": "Export a CAD part to STEP or STL.",
        "parameters": {
            "type": "object",
            "properties": {"part_id": {"type": "string"}, "format": {"type": "string"}},
            "required": ["part_id"],
        },
    },
    {
        "name": "check_tolerance",
        "description": "Verify CAD clearances against tolerance rules.",
        "parameters": {
            "type": "object",
            "properties": {"part_id": {"type": "string"}},
            "required": ["part_id"],
        },
    },
    {
        "name": "add_holes",
        "description": "Add fastener or mounting holes to a CAD feature.",
        "parameters": {
            "type": "object",
            "properties": {"part_id": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["part_id"],
        },
    },
    {
        "name": "compute_stress",
        "description": "Compute bolt stress in MPa.",
        "parameters": {
            "type": "object",
            "properties": {"force_n": {"type": "number"}, "diameter_mm": {"type": "number"}},
            "required": ["force_n", "diameter_mm"],
        },
    },
    {
        "name": "convert_units",
        "description": "Convert a physical unit value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    {
        "name": "draw_diagram",
        "description": "Render a Graphviz diagram from a service graph.",
        "parameters": {
            "type": "object",
            "properties": {"source": {"type": "string"}},
            "required": ["source"],
        },
    },
    {
        "name": "checkout_status",
        "description": "Check git working tree status safely.",
        "parameters": {
            "type": "object",
            "properties": {"repo": {"type": "string"}},
            "required": ["repo"],
        },
    },
    {
        "name": "git_status",
        "description": "Inspect git status for a local repository.",
        "parameters": {
            "type": "object",
            "properties": {"repo": {"type": "string"}},
            "required": ["repo"],
        },
    },
    {
        "name": "jog_tool",
        "description": "Jog a robot tool relative to its current pose.",
        "parameters": {
            "type": "object",
            "properties": {"axis": {"type": "string"}, "distance_cm": {"type": "number"}},
            "required": ["axis", "distance_cm"],
        },
    },
    {
        "name": "move_gripper",
        "description": "Move a robot gripper to a target position.",
        "parameters": {
            "type": "object",
            "properties": {"target": {"type": "string"}, "speed": {"type": "number"}},
            "required": ["target"],
        },
    },
    {
        "name": "set_joint_targets",
        "description": "Set joint angle targets for the robot arm.",
        "parameters": {
            "type": "object",
            "properties": {"joints": {"type": "object"}},
            "required": ["joints"],
        },
    },
    {
        "name": "inspect_robot_state",
        "description": "Read current robot pose and telemetry state.",
        "parameters": {
            "type": "object",
            "properties": {"robot_id": {"type": "string"}},
            "required": ["robot_id"],
        },
    },
    {
        "name": "slam_reset",
        "description": "Reset SLAM localization state.",
        "parameters": {
            "type": "object",
            "properties": {"map_id": {"type": "string"}},
            "required": ["map_id"],
        },
    },
    {
        "name": "create_robot",
        "description": "Create a robot model with drive, sensors and navigation.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "drive": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "validate_graph",
        "description": "Validate a ROS2 compute graph for conflicts.",
        "parameters": {
            "type": "object",
            "properties": {"graph_id": {"type": "string"}},
            "required": ["graph_id"],
        },
    },
    {
        "name": "plan_navigation",
        "description": "Plan a navigation stack for a robot graph.",
        "parameters": {
            "type": "object",
            "properties": {"robot_name": {"type": "string"}},
            "required": ["robot_name"],
        },
    },
    {
        "name": "query_policy",
        "description": "Query stored graph policy constraints.",
        "parameters": {
            "type": "object",
            "properties": {"policy_id": {"type": "string"}},
            "required": ["policy_id"],
        },
    },
    {
        "name": "set_param_rate",
        "description": "Update a ROS2 parameter rate.",
        "parameters": {
            "type": "object",
            "properties": {"param": {"type": "string"}, "value": {"type": "number"}},
            "required": ["param", "value"],
        },
    },
    {
        "name": "query_sqlite",
        "description": "Query a SQLite table with a read-only select.",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string"}, "where": {"type": "string"}},
            "required": ["table"],
        },
    },
    {
        "name": "join_tables",
        "description": "Join two SQLite tables on a key.",
        "parameters": {
            "type": "object",
            "properties": {"left": {"type": "string"}, "right": {"type": "string"}, "key": {"type": "string"}},
            "required": ["left", "right", "key"],
        },
    },
    {
        "name": "summarize_rows",
        "description": "Summarize rows from a SQLite query.",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string"}},
            "required": ["table"],
        },
    },
    {
        "name": "validate_schema",
        "description": "Validate a SQLite schema against a contract.",
        "parameters": {
            "type": "object",
            "properties": {"schema": {"type": "string"}},
            "required": ["schema"],
        },
    },
    {
        "name": "recommend_bundle",
        "description": "Recommend the capability bundle for a task.",
        "parameters": {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    },
)


def load_held_prompts(
    report_path: str | Path = FEDERATION_REPORT,
    *,
    per_family: int = 2,
) -> tuple[list[str], dict[str, Any]]:
    """Select a deterministic held-out prompt set from the federation report."""
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    routing = report["cross_bundle_routing_matrix"]
    selected = routing["selected_prompts"]
    prompts: list[str] = []
    families: list[str] = []
    for family in FAMILY_ORDER:
        family_prompts = list(selected.get(family, []))[:per_family]
        if not family_prompts:
            raise RuntimeError(f"no selected prompts for family {family!r}")
        prompts.extend(str(p) for p in family_prompts)
        families.extend([family] * len(family_prompts))
    metadata = {
        "artifact": str(Path(report_path).resolve().relative_to(REPO_ROOT))
        if Path(report_path).resolve().is_relative_to(REPO_ROOT)
        else str(report_path),
        "selected_prompts_sha256_source": "examples/semantic_audit/semantic_rollout_federation_report.json",
        "n_prompts": len(prompts),
        "per_family": int(per_family),
        "families": families,
    }
    return prompts, metadata


def tool_schemas(n_tools: int) -> list[dict[str, Any]]:
    n = int(n_tools)
    if n < 1 or n > len(TOOL_CATALOG):
        raise ValueError(f"n_tools must be in [1, {len(TOOL_CATALOG)}], got {n_tools}")
    return [dict(item) for item in TOOL_CATALOG[:n]]


def build_tool_prompt_text(tokenizer: Any, prompt: str, n_tools: int) -> str:
    """Render the conventional system+tools+user tool-calling prompt."""
    schemas = json.dumps(tool_schemas(n_tools), separators=(",", ":"))
    system = (
        "You are a strict tool router. Select the single best tool and reply "
        'with JSON only: {"tool":"<name>","args":{...}}. '
        f"Tools: {schemas}"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    return render_messages(
        tokenizer, messages, use_chat_template=True, add_generation_prompt=True
    )


def build_onb_prompt_text(tokenizer: Any, prompt: str) -> str:
    return render_chat_prompt(
        tokenizer, prompt, use_chat_template=True
    )


def encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode text without extra special tokens; works with real/fake tokenizers."""
    encoded = tokenizer(text, add_special_tokens=False)
    ids = getattr(encoded, "input_ids", None)
    if ids is None and isinstance(encoded, Mapping):
        ids = encoded.get("input_ids")
    if ids is None:
        ids = tokenizer.encode(text, add_special_tokens=False)
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(v) for v in ids]


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _summary(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
    }


def compute_context_tokens(
    tokenizer: Any,
    prompts: Sequence[str],
    n_values: Sequence[int],
) -> dict[str, Any]:
    """Compute ONB vs N-tool prompt token counts and savings."""
    onb_raw = [len(encode_ids(tokenizer, p)) for p in prompts]
    onb_chatml = [
        len(encode_ids(tokenizer, build_onb_prompt_text(tokenizer, p)))
        for p in prompts
    ]
    tool: dict[str, Any] = {}
    savings: dict[str, Any] = {}
    for n in n_values:
        counts = [
            len(encode_ids(tokenizer, build_tool_prompt_text(tokenizer, p, n)))
            for p in prompts
        ]
        tool[str(n)] = {
            "per_prompt": counts,
            "mean": sum(counts) / len(counts),
            "min": min(counts),
            "max": max(counts),
        }
        saved = [t - o for t, o in zip(counts, onb_chatml)]
        pct = [100.0 * (t - o) / t if t else 0.0 for t, o in zip(counts, onb_chatml)]
        savings[str(n)] = {
            "tokens_saved_mean": sum(saved) / len(saved),
            "tokens_saved_min": min(saved),
            "tokens_saved_max": max(saved),
            "pct_saved_mean": sum(pct) / len(pct),
            "pct_saved_min": min(pct),
            "pct_saved_max": max(pct),
        }
    return {
        "count_method": "tokenizer(add_special_tokens=False) over ChatML-rendered prompt",
        "onb": {
            "raw_user_tokens_mean": sum(onb_raw) / len(onb_raw),
            "raw_user_tokens_per_prompt": onb_raw,
            "chatml_tokens_mean": sum(onb_chatml) / len(onb_chatml),
            "chatml_tokens_per_prompt": onb_chatml,
        },
        "tool_calling": tool,
        "savings": savings,
    }


def load_sensors_from_pinned(
    pinned_root: str | Path,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Load host profile and 10 pinned v0.7.1 sensors for the ONB decision path."""
    import torch

    from examples.cad_copilot.build_student import SpanSensorBuild
    from onb import ONBRuntime

    root = Path(pinned_root)
    profile_path = root / "cad_copilot" / "host_profile.pt"
    if not profile_path.is_file():
        candidates = sorted(root.glob("*/host_profile.pt"))
        if not candidates:
            raise FileNotFoundError(f"no host_profile.pt under pinned root {root}")
        profile_path = candidates[0]
    profile = torch.load(str(profile_path), map_location="cpu", weights_only=False)
    sensors: list[tuple[str, str, Any]] = []
    for bundle_key, names in BUNDLE_SENSORS.items():
        for name in names:
            path = root / bundle_key / "sensors" / f"{name}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"missing pinned sensor {path}")
            sensors.append((bundle_key, name, SpanSensorBuild.load(path)))
    # Dummy model/tokenizer placeholders are not needed for standalone encoding.
    class _RuntimeShim:
        pass

    runtime = _RuntimeShim()
    runtime.profile = profile
    runtime.encode_bus_at_layer = ONBRuntime.encode_bus_at_layer.__get__(runtime, _RuntimeShim)
    runtime.encode_bus = ONBRuntime.encode_bus.__get__(runtime, _RuntimeShim)
    runtime.device = device
    meta = {
        "root": str(root),
        "profile_path": str(profile_path),
        "profile_sha256": __import__("hashlib").sha256(profile_path.read_bytes()).hexdigest(),
        "read_layer": int(profile.slots[0].layer_idx),
        "sensor_count": len(sensors),
    }
    return runtime, meta, [
        {"bundle": b, "name": n, "sensor": s} for b, n, s in sensors
    ]


def measure_latency(
    *,
    model_name: str,
    tokenizer: Any,
    device: str,
    dtype_name: str,
    prompts: Sequence[str],
    n_values: Sequence[int],
    pinned_root: Optional[str | Path] = None,
    repeats: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure ONB prefill+decision latency and N-tool TTFT on the same host."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    runtime = None
    sensor_meta: dict[str, Any] = {}
    sensors: list[dict[str, Any]] = []
    if pinned_root:
        runtime, sensor_meta, sensors = load_sensors_from_pinned(
            pinned_root, device=device
        )
        if hasattr(runtime.profile, "to"):
            runtime.profile = runtime.profile.to(device)
        runtime.device = device
        runtime.model = model
        runtime.tokenizer = tokenizer

    def sync() -> None:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def onb_step(prompt: str) -> float:
        rendered = build_onb_prompt_text(tokenizer, prompt)
        ids_list = encode_ids(tokenizer, rendered)
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids=ids, output_hidden_states=True)
            if runtime is not None and sensors:
                layer = int(sensor_meta["read_layer"])
                bus = runtime.encode_bus_at_layer(out.hidden_states, layer, 0)
                bus_cpu = bus.detach().float().cpu()
                for entry in sensors:
                    entry["sensor"].read(bus_cpu, [])
        sync()
        return (time.perf_counter() - t0) * 1000.0

    def tool_step(ids_list: Sequence[int]) -> float:
        ids = torch.tensor([list(ids_list)], dtype=torch.long, device=device)
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            model.generate(
                ids,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0),
            )
        sync()
        return (time.perf_counter() - t0) * 1000.0

    onb_per_prompt: list[dict[str, Any]] = []
    for prompt in prompts:
        # one warmup then repeated timings
        onb_step(prompt)
        samples = [onb_step(prompt) for _ in range(max(1, int(repeats)))]
        onb_per_prompt.append({
            "prompt": prompt,
            "samples_ms": samples,
            "mean_ms": sum(samples) / len(samples),
        })
    onb_prompt_means = [row["mean_ms"] for row in onb_per_prompt]
    latency: dict[str, Any] = {
        "onb_decision": {
            **_summary(onb_prompt_means),
            "sensor_reads": bool(sensors),
            "sensor_count": len(sensors),
            "includes_sensor_decisions": bool(sensors),
            "per_prompt": onb_per_prompt,
        },
        "tool_calling": {},
        "savings": {},
    }
    tool_means_by_n: dict[str, list[float]] = {}
    for n in n_values:
        ids_by_prompt = [
            encode_ids(tokenizer, build_tool_prompt_text(tokenizer, p, n))
            for p in prompts
        ]
        # warmup with first prompt
        tool_step(ids_by_prompt[0])
        per_prompt: list[dict[str, Any]] = []
        for prompt, ids_list in zip(prompts, ids_by_prompt):
            samples = [tool_step(ids_list) for _ in range(max(1, int(repeats)))]
            per_prompt.append({
                "prompt": prompt,
                "prompt_tokens": len(ids_list),
                "samples_ms": samples,
                "mean_ms": sum(samples) / len(samples),
            })
        means = [row["mean_ms"] for row in per_prompt]
        tool_means_by_n[str(n)] = means
        latency["tool_calling"][str(n)] = {
            **_summary(means),
            "per_prompt": per_prompt,
        }
    for n in n_values:
        tool_mean = latency["tool_calling"][str(n)]["mean"]
        onb_mean = latency["onb_decision"]["mean"]
        saved = tool_mean - onb_mean
        latency["savings"][str(n)] = {
            "ms_saved_mean": saved,
            "pct_saved_mean": 100.0 * saved / tool_mean if tool_mean else 0.0,
            "speedup": tool_mean / onb_mean if onb_mean else 0.0,
        }
    meta = {
        "model": model_name,
        "device": str(device),
        "dtype": dtype_name,
        "repeats": int(repeats),
        "onb_sensor_reads": bool(sensors),
        **sensor_meta,
    }
    return latency, meta


def run_benchmark(
    *,
    model_name: str = MODEL,
    device: str = "cpu",
    dtype_name: str = "float32",
    n_values: Sequence[int] = DEFAULT_N_VALUES,
    per_family: int = 2,
    pinned_root: Optional[str | Path] = None,
    measure: bool = False,
    repeats: int = 2,
    tokenizer: Any = None,
    federation_report: str | Path = FEDERATION_REPORT,
) -> dict[str, Any]:
    """Run token-count (and optional latency) benchmark and return the report."""
    prompts, prompt_meta = load_held_prompts(
        federation_report, per_family=per_family
    )
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
    context = compute_context_tokens(tokenizer, prompts, n_values)
    latency: Optional[dict[str, Any]] = None
    latency_meta: dict[str, Any] = {"measured": False}
    if measure:
        latency, latency_meta = measure_latency(
            model_name=model_name,
            tokenizer=tokenizer,
            device=device,
            dtype_name=dtype_name,
            prompts=prompts,
            n_values=n_values,
            pinned_root=pinned_root,
            repeats=repeats,
        )
        latency_meta["measured"] = True
    report = {
        "schema": "onb.tool_prompt_scaling.v080",
        "model": model_name,
        "device": device,
        "dtype": dtype_name if measure else None,
        "prompt_source": prompt_meta,
        "prompts": prompts,
        "n_tools_values": [int(n) for n in n_values],
        "tool_catalog_size": len(TOOL_CATALOG),
        "tool_names": [t["name"] for t in TOOL_CATALOG],
        "context_tokens": context,
        "latency_ms": latency,
        "latency_meta": latency_meta,
        "notes": (
            "ONB context is the ChatML-rendered user turn only; the tool-calling "
            "baseline prepends the same host ChatML system message with N JSON "
            "tool schemas. ONB latency is one host prefill + 10 pinned sensor "
            "decisions; tool-calling latency is time to first generated token "
            "(max_new_tokens=1) on the same frozen host and dtype."
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument(
        "--n-values",
        default=",".join(str(n) for n in DEFAULT_N_VALUES),
        help="comma-separated N-tool counts",
    )
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--pinned-root", type=Path, default=None)
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--federation-report", type=Path, default=FEDERATION_REPORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    n_values = [int(v) for v in args.n_values.split(",") if v.strip()]
    report = run_benchmark(
        model_name=args.model,
        device=args.device,
        dtype_name=args.dtype,
        n_values=n_values,
        per_family=args.per_family,
        pinned_root=args.pinned_root,
        measure=args.measure_latency,
        repeats=args.repeats,
        federation_report=args.federation_report,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {args.out}", flush=True)
    for n in n_values:
        tok = report["context_tokens"]["tool_calling"][str(n)]["mean"]
        sav = report["context_tokens"]["savings"][str(n)]["tokens_saved_mean"]
        pct = report["context_tokens"]["savings"][str(n)]["pct_saved_mean"]
        print(
            f"[tokens N={n}] ONB={report['context_tokens']['onb']['chatml_tokens_mean']:.1f} "
            f"tool={tok:.1f} saved={sav:.1f} ({pct:.1f}%)",
            flush=True,
        )
    if report["latency_ms"]:
        lat = report["latency_ms"]
        print(
            f"[latency] ONB={lat['onb_decision']['mean']:.1f}ms "
            f"tool N=1={lat['tool_calling']['1']['mean']:.1f}ms "
            f"tool N=30={lat['tool_calling'][str(max(n_values))]['mean']:.1f}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
