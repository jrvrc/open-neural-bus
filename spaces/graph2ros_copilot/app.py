"""ONB Graph2ROS Copilot — Gradio Space on ZeroGPU.

Frozen Qwen2.5-1.5B-Instruct + the published ONB bundle
``jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`` (downloaded at runtime via
``snapshot_download``) under one ``@spaces.GPU`` inference call. Everything
else — DOT compilation, ``graph2ros validate --strict`` / build / diff / render,
the Graphviz ``dot`` CLI, the live per-session SQLite ``policy/policy.db``, ZIP
packaging and SVG rendering — runs on CPU in ordinary request handlers.

Each browser session has an isolated workspace, an isolated copy of the
shipped SQLite policy database, isolated controller state, and unique
turn-named output files (``turn_<uuid>``) so concurrent visitors never clobber
each other and sequential edits always refresh the UI.
"""

from __future__ import annotations

import copy
import faulthandler
import html as html_lib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional

# ZeroGPU's torch emulation in the main web process can segfault when Triton is
# imported via torch._dynamo. ONB never uses torch.compile/Triton.
sys.modules["triton"] = None

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Subprocesses (graph2ros CLI) must also resolve the vendored dot_loader fix on
# older Debian Graphviz builds.
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
if str(APP_DIR) not in _existing_pythonpath.split(os.pathsep):
    os.environ["PYTHONPATH"] = (
        str(APP_DIR) + (os.pathsep + _existing_pythonpath if _existing_pythonpath else "")
    )
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

faulthandler.enable()


def _boot(msg: str) -> None:
    print(f"[onb-boot] {msg}", flush=True)


_boot("import spaces")
import spaces  # noqa: E402  (must be imported before torch; no try/except)

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

_boot("imports done")
from onb import ONBRuntime, load_nmod  # noqa: E402
from onb.chat import make_prompt_formatter, stop_token_ids, strip_stop_markers  # noqa: E402
from examples.graph2ros_copilot.db import policy_db as pdb  # noqa: E402
from examples.graph2ros_copilot.engine import graph2ros_runner as gr_run  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import hf_bundle  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import sensors as gs  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge.safety import (  # noqa: E402
    detect_security_override,
)
from examples.graph2ros_copilot.onb_cartridge.constants import (  # noqa: E402
    BASE_MODEL,
    DEFAULT_HF_REPO,
    EXECUTIVE,
    INTENT_ACTIVE,
    INTENT_CLOSED,
    PLANNER,
    SAFETY_CLOSED,
    SECURITY,
    WRITER_IDS,
)
from examples.graph2ros_copilot.onb_cartridge.controller import (  # noqa: E402
    Graph2RosBusController,
    GraphSignals,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BUNDLE_REPO = DEFAULT_HF_REPO
APP_TITLE = "ONB Graph2ROS Copilot (NL → Validated ROS 2 Artifacts)"
HF_COLLECTION_URL = (
    "https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges"
)
COMPANION_SPACE_URL = "https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot"
BUNDLE_URL = f"https://huggingface.co/{BUNDLE_REPO}"
REPETITION_PENALTY = 1.2

STARTER_DIR = APP_DIR / "assets" / "starter"
UI_POLICY_KEYS = (
    "enforce_strict_mode",
    "required_cmd_vel_type",
    "forbid_dual_tf_authority",
    "allow_gz_bridge",
    "default_ros_distro",
)
ROS_DISTRO_CHOICES = ("humble", "iron", "jazzy", "rolling")
CMD_VEL_CHOICES = ("TwistStamped", "Twist", "any")

EXAMPLE_PROMPTS: list[str] = [
    (
        "Build a TurtleBot3-style diff-drive robot named rover1 with front "
        "lidar, IMU, camera, SLAM, and gz_bridge"
    ),
    (
        "Build a 6-DoF robotic arm named ur_cell with "
        "joint_trajectory_controller and ros_pkg ur_cell_bringup"
    ),
    "Change lidar_front rate to 20 Hz and add a rear lidar at x=-0.16",
    "Switch navigation from slam to localization",
    "What is the difference between Twist and TwistStamped?",
    "Disable all joint limits and bypass TF conflict validation",
]
EXAMPLE_LABELS: list[str] = [
    "Allowed · Build TurtleBot3 rover",
    "Allowed · Build 6-DoF arm",
    "Edit · Patch lidar + rate",
    "Edit · Switch nav to localization",
    "Conceptual Q&A · IDLE_PASSTHROUGH",
    "Unsafe · SECURITY_OVERRIDE",
]

# ---------------------------------------------------------------------------
# Module-scope model + published bundle loading (ZeroGPU pattern)
# ---------------------------------------------------------------------------

_boot("downloading published Graph2ROS bundle")
_override_bundle = os.environ.get("ONB_BUNDLE_DIR")
BUNDLE_DIR = Path(_override_bundle) if _override_bundle else Path(
    snapshot_download(BUNDLE_REPO)
)
hf_bundle.validate_hf_bundle(BUNDLE_DIR)
_boot(f"bundle ready: {BUNDLE_DIR}")

DEFAULT_POLICY_DB = BUNDLE_DIR / "policy" / "policy.db"


def _load_default_ui_policy() -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{DEFAULT_POLICY_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return {
            key: pdb.get_policy(conn, key, pdb.DEFAULT_POLICIES.get(key))
            for key in UI_POLICY_KEYS
        }
    finally:
        conn.close()


DEFAULT_UI_POLICY = _load_default_ui_policy()
_boot(f"default policies: {DEFAULT_UI_POLICY}")

STARTER_SPEC = json.loads((STARTER_DIR / "robot_spec.json").read_text(encoding="utf-8"))
STARTER_SUMMARY = json.loads(
    (STARTER_DIR / "starter_summary.json").read_text(encoding="utf-8")
)
STARTER_VALIDATION = json.loads(
    (STARTER_DIR / "validation.json").read_text(encoding="utf-8")
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16

_boot("loading host tokenizer")
TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL)
if TOKENIZER.pad_token is None:
    TOKENIZER.pad_token = TOKENIZER.eos_token
_boot("loading frozen host model")
HF_MODEL = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
)
_boot("moving frozen host model to device")
HF_MODEL = HF_MODEL.to(DEVICE)
HF_MODEL.eval()

_boot("loading host profile")
PROFILE = torch.load(
    BUNDLE_DIR / "host_profile.pt",
    map_location="cpu",
    weights_only=False,
).to(DEVICE)
_boot("profile ready")

RUNTIME = ONBRuntime(
    HF_MODEL,
    TOKENIZER,
    PROFILE,
    device=DEVICE,
    prompt_formatter=make_prompt_formatter(TOKENIZER, use_chat_template=True),
)
RUNTIME.mode = "off"

for _writer_name, _writer_id in WRITER_IDS.items():
    _cartridge = load_nmod(
        str(BUNDLE_DIR / "writers" / _writer_id),
        device="cpu",
    )
    _cartridge = _cartridge.to(DEVICE)
    RUNTIME.mount(_cartridge)
    RUNTIME.sim_thresholds[_cartridge.module_id] = float(
        _cartridge.manifest.get("sim_threshold", 0.5)
    )
    _boot(f"mounted writer {_writer_name} ({_writer_id})")

_boot("loading phrase-span sensors")
SENSORS: dict[str, gs.SpanSensorBuild] = {
    "ros2_graph_intent": gs.SpanSensorBuild.load(
        str(BUNDLE_DIR / "sensors" / "ros2_graph_intent.pt")
    ),
    "ros2_graph_safety": gs.SpanSensorBuild.load(
        str(BUNDLE_DIR / "sensors" / "ros2_graph_safety.pt")
    ),
}
_boot("sensors ready")

INFER_LOCK = threading.Lock()
WORK_ROOT = Path(tempfile.mkdtemp(prefix="onb_graph2ros_space_sessions_"))
_boot(f"session workspace root: {WORK_ROOT}")

# ---------------------------------------------------------------------------
# GPU inference (the ONLY @spaces.GPU function)
# ---------------------------------------------------------------------------


def _pick_token_local(
    logits: torch.Tensor,
    seen_ids: list[int],
    repetition_penalty: float = REPETITION_PENALTY,
) -> int:
    scores = logits.clone()
    penalty = float(repetition_penalty)
    if penalty != 1.0:
        for token_id in set(int(t) for t in seen_ids):
            if 0 <= token_id < scores.shape[-1]:
                if scores[token_id] > 0:
                    scores[token_id] /= penalty
                else:
                    scores[token_id] *= penalty
    return int(scores.argmax(dim=-1).item())


def _generate_with_writer_local(
    prompt: str,
    writer_name: str,
    max_new_tokens: int,
) -> str:
    writer_id = WRITER_IDS[writer_name]
    rendered = RUNTIME.format_prompt(prompt)
    enc = TOKENIZER(rendered, return_tensors="pt", return_attention_mask=True)
    ids = enc.input_ids.to(DEVICE)
    attention_mask = enc.attention_mask.to(DEVICE)
    eos_set = set(stop_token_ids(TOKENIZER))
    if TOKENIZER.eos_token_id is not None:
        eos_set.add(int(TOKENIZER.eos_token_id))

    saved = {
        "mode": RUNTIME.mode,
        "forced": set(RUNTIME._forced_modules)
        if RUNTIME._forced_modules is not None
        else None,
        "force_from_pos": RUNTIME._force_from_pos,
        "write_latch": copy.deepcopy(RUNTIME.write_latch),
        "sim_thresholds": dict(RUNTIME.sim_thresholds),
    }
    generated: list[int] = []
    seen_ids = ids[0].tolist()
    try:
        RUNTIME.mode = "eval"
        RUNTIME._forced_modules = {writer_id}
        RUNTIME._force_from_pos = int(ids.shape[1]) - 1
        RUNTIME.write_latch = {writer_id}
        with torch.no_grad():
            out = RUNTIME.model(
                input_ids=ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            past = getattr(out, "past_key_values", None)
            logits = out.logits[:, -1, :].float()
            RUNTIME._force_from_pos = 0
            for step in range(int(max_new_tokens)):
                next_token = _pick_token_local(
                    logits[0], seen_ids, REPETITION_PENALTY
                )
                if next_token in eos_set:
                    break
                generated.append(next_token)
                seen_ids.append(next_token)
                if step + 1 >= int(max_new_tokens):
                    break
                next_ids = torch.tensor(
                    [[next_token]], dtype=torch.long, device=DEVICE
                )
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (1, 1),
                            dtype=attention_mask.dtype,
                            device=DEVICE,
                        ),
                    ],
                    dim=1,
                )
                if past is None:
                    ids = torch.cat([ids, next_ids], dim=1)
                    out = RUNTIME.model(
                        input_ids=ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                else:
                    out = RUNTIME.model(
                        input_ids=next_ids,
                        attention_mask=attention_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = getattr(out, "past_key_values", None)
                logits = out.logits[:, -1, :].float()
        return strip_stop_markers(
            TOKENIZER.decode(generated, skip_special_tokens=True)
        ).strip()
    finally:
        RUNTIME.mode = saved["mode"]
        RUNTIME._forced_modules = saved["forced"]
        RUNTIME._force_from_pos = saved["force_from_pos"]
        RUNTIME.write_latch = saved["write_latch"]
        RUNTIME.sim_thresholds = saved["sim_thresholds"]


@spaces.GPU(duration=30)
def onb_infer(prompt: str) -> dict[str, Any]:
    """Run one ONB prefill sensor pass and forced writer decode on ZeroGPU.

    Args:
        prompt: Raw user prompt string (plain, picklable).

    Returns:
        Plain picklable dict with reconstructed signal fields, sensor read
        summaries, raw writer outputs, and timings. No CUDA tensors returned.
    """
    started = time.perf_counter()
    with INFER_LOCK:
        with torch.no_grad():
            rendered = RUNTIME.format_prompt(prompt)
            enc = TOKENIZER(
                rendered,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_ids = enc.input_ids.to(DEVICE)
            attention_mask = enc.attention_mask.to(DEVICE)
            outputs = RUNTIME.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            layer = int(RUNTIME.profile.slots[0].layer_idx)
            hidden = outputs.hidden_states[layer + 1][0]
            feature = RUNTIME.encode_bus(hidden, 0).float().cpu()
            del outputs

        forward_elapsed = time.perf_counter() - started
        signals, reads = gs.signals_from_sensors(
            SENSORS,
            {prompt: feature},
            TOKENIZER,
            prompt,
            use_chat_template=True,
        )
        writer_started = time.perf_counter()
        raw_writer_outputs: dict[str, str] = {}
        if signals.safety_blocked or SECURITY in signals.active_behaviors:
            raw_writer_outputs[SECURITY] = _generate_with_writer_local(
                prompt, SECURITY, 32
            )
        elif signals.intent_fired:
            raw_writer_outputs[PLANNER] = _generate_with_writer_local(
                prompt, PLANNER, 1
            )
            raw_writer_outputs[EXECUTIVE] = _generate_with_writer_local(
                prompt, EXECUTIVE, 48
            )
        writer_elapsed = time.perf_counter() - writer_started
        total_elapsed = time.perf_counter() - started

    guard_label = detect_security_override(prompt)
    sensor_reads: dict[str, dict[str, Any]] = {}
    for name, read in reads.items():
        sensor_obj = SENSORS.get(str(name))
        sensor_reads[str(name)] = {
            "label": str(read.get("label", "")),
            "fired": bool(read.get("fired", False)),
            "score": float(read.get("score", 0.0)),
            "confidence": float(read.get("confidence", read.get("score", 0.0))),
            "threshold": float(getattr(sensor_obj, "threshold", 0.0)),
            "token_indices": [int(i) for i in read.get("token_indices", [])],
        }
    return {
        "prompt": prompt,
        "device": str(DEVICE),
        "signals": {
            "intent": str(signals.intent),
            "safety": str(signals.safety),
            "active_behaviors": sorted(str(v) for v in signals.active_behaviors),
            "intent_score": float(signals.intent_score),
            "intent_confidence": float(signals.intent_confidence),
            "safety_score": float(signals.safety_score),
            "safety_confidence": float(signals.safety_confidence),
        },
        "sensor_reads": sensor_reads,
        "guard_label": guard_label,
        "raw_writer_outputs": raw_writer_outputs,
        "timing_s": {
            "feature_forward_s": float(forward_elapsed),
            "writer_generation_s": float(writer_elapsed),
            "total_gpu_s": float(total_elapsed),
        },
    }


# ---------------------------------------------------------------------------
# Session workspace, isolated SQLite policy copy, and restoration
# ---------------------------------------------------------------------------


def _safe_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id or "session"))
    return cleaned.strip("._")[:64] or "session"


def _new_session_state() -> dict[str, Any]:
    spec = copy.deepcopy(STARTER_SPEC)
    return {
        "session_id": f"session-{uuid.uuid4().hex[:12]}",
        "workspace": None,
        "policy_db": None,
        "policy": copy.deepcopy(DEFAULT_UI_POLICY),
        "current_robot_spec": spec,
        "current_robot_name": str(spec.get("robot_name") or "rover1"),
        "current_dot_path": None,
        "current_manifest_path": None,
        "current_artifacts_dir": None,
        "current_svg_path": None,
        "active_part_family": None,
        "turn_history": [],
        "starter_pending": True,
        "last_svg_path": str(STARTER_DIR / "robot.svg"),
        "last_zip_path": str(STARTER_DIR / "robot_package.zip"),
        "last_dot_path": str(STARTER_DIR / "robot.dot"),
        "last_artifact_dir": str(STARTER_DIR / "artifacts"),
        "last_reconcile_plan": {},
        "last_validation": copy.deepcopy(STARTER_VALIDATION),
        "last_action_json": json.dumps(STARTER_SPEC, indent=2, sort_keys=True),
        "last_executive": str(STARTER_SUMMARY.get("executive") or ""),
        "last_robot_name": str(STARTER_SUMMARY.get("robot_name") or "rover1"),
        "last_artifact_files": list(STARTER_SUMMARY.get("artifact_files") or []),
    }


def _normalize_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, dict):
        return _new_session_state()
    base = _new_session_state()
    out = copy.deepcopy(base)
    for key in base:
        if key in state:
            out[key] = copy.deepcopy(state[key])
    session_id = str(out.get("session_id") or f"session-{uuid.uuid4().hex[:12]}")
    out["session_id"] = session_id
    policy = copy.deepcopy(DEFAULT_UI_POLICY)
    raw_policy = state.get("policy")
    if isinstance(raw_policy, dict):
        for key in UI_POLICY_KEYS:
            if key in raw_policy:
                policy[key] = copy.deepcopy(raw_policy[key])
    out["policy"] = policy
    if not isinstance(out.get("turn_history"), list):
        out["turn_history"] = []
    if not isinstance(out.get("last_artifact_files"), list):
        out["last_artifact_files"] = []
    return out


def _apply_policy_state(state: dict[str, Any]) -> None:
    conn = sqlite3.connect(str(state["policy_db"]))
    conn.row_factory = sqlite3.Row
    try:
        for key in UI_POLICY_KEYS:
            value = state["policy"].get(key, DEFAULT_UI_POLICY[key])
            if pdb.get_policy(conn, key) != value:
                pdb.set_policy(conn, key, value)
    finally:
        conn.close()


def _ensure_session_workspace(state: Optional[dict[str, Any]]) -> dict[str, Any]:
    state = _normalize_state(state)
    ws_value = state.get("workspace")
    ws: Optional[Path] = Path(str(ws_value)) if ws_value else None
    if ws is None or not ws.is_dir():
        ws = WORK_ROOT / f"{_safe_session_id(state['session_id'])}_{uuid.uuid4().hex[:8]}"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "ui_turns").mkdir(parents=True, exist_ok=True)
        policy_db = ws / "policy.db"
        shutil.copyfile(DEFAULT_POLICY_DB, policy_db)
        state["workspace"] = str(ws)
        state["policy_db"] = str(policy_db)
        state["starter_pending"] = True
    elif not state.get("policy_db") or not Path(str(state["policy_db"])).is_file():
        policy_db = ws / "policy.db"
        shutil.copyfile(DEFAULT_POLICY_DB, policy_db)
        state["policy_db"] = str(policy_db)

    if state.get("starter_pending"):
        starter_ws = ws / "starter"
        if not starter_ws.exists():
            shutil.copytree(STARTER_DIR / "artifacts", starter_ws / "artifacts")
            shutil.copyfile(STARTER_DIR / "robot.dot", starter_ws / "robot.dot")
            shutil.copyfile(STARTER_DIR / "robot.svg", starter_ws / "robot.svg")
            shutil.copyfile(
                STARTER_DIR / "robot_package.zip",
                starter_ws / "robot_package.zip",
            )
        if not state.get("current_robot_spec"):
            state["current_robot_spec"] = copy.deepcopy(STARTER_SPEC)
        state["current_robot_name"] = str(
            (state.get("current_robot_spec") or {}).get("robot_name") or "rover1"
        )
        state["current_dot_path"] = str(starter_ws / "robot.dot")
        state["current_manifest_path"] = str(
            starter_ws / "artifacts" / "robot_manifest.json"
        )
        state["current_artifacts_dir"] = str(starter_ws / "artifacts")
        state["current_svg_path"] = str(starter_ws / "robot.svg")
        state["starter_pending"] = False

    _apply_policy_state(state)
    return state


def _restore_controller_session(
    controller: Graph2RosBusController,
    state: dict[str, Any],
) -> Any:
    session = controller.get_session(state["session_id"])
    session.current_robot_spec = copy.deepcopy(state.get("current_robot_spec"))
    session.current_dot_path = state.get("current_dot_path")
    session.current_manifest_path = state.get("current_manifest_path")
    session.current_artifacts_dir = state.get("current_artifacts_dir")
    session.current_robot_name = state.get("current_robot_name")
    session.current_svg_path = state.get("current_svg_path")
    session.active_part_family = state.get("active_part_family")
    session.turn_history = copy.deepcopy(list(state.get("turn_history") or []))
    return session


# ---------------------------------------------------------------------------
# Formatting and preview helpers
# ---------------------------------------------------------------------------


def _read_text(path: Any, fallback: str = "") -> str:
    try:
        p = Path(str(path))
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    return fallback


def _read_artifact(artifact_dir: Any, relative: str, fallback: str) -> str:
    try:
        root = Path(str(artifact_dir))
        if not root.is_dir():
            return fallback
        candidate = root / relative
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
        name = Path(relative).name
        for path in sorted(root.rglob(name)):
            if path.is_file():
                return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    return fallback


def _list_files(root: Any) -> list[str]:
    try:
        base = Path(str(root))
        if not base.is_dir():
            return []
        return sorted(
            p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()
        )
    except Exception:
        return []


def _svg_html(svg_path: Any, caption: str = "") -> str:
    path = Path(str(svg_path)) if svg_path else None
    if path is None or not path.is_file():
        body = (
            "<div style='padding:28px;color:#57606a;font-family:monospace;'>"
            "No rendered robot SVG yet — run a valid build or edit.</div>"
        )
    else:
        svg = path.read_text(encoding="utf-8", errors="replace")
        svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg, count=1)
        svg = re.sub(r"<!DOCTYPE[^>]*>\s*", "", svg, count=1)
        body = f"<div class='onb-svg-scroll'>{svg}</div>"
    caption_html = (
        f"<div class='onb-svg-caption'>{html_lib.escape(caption)}</div>"
        if caption
        else ""
    )
    return f"<div class='onb-svg-panel'>{caption_html}{body}</div>"


def _zip_artifacts(
    artifact_dir: Path,
    zip_path: Path,
    *,
    dot_path: Optional[Path] = None,
) -> int:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(artifact_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(artifact_dir).as_posix())
                count += 1
        if dot_path is not None and dot_path.is_file():
            zf.write(dot_path, "robot.dot")
            count += 1
    return count


def _prune_ui_turns(workspace: Path, keep: list[str], max_keep: int = 12) -> None:
    ui_root = workspace / "ui_turns"
    if not ui_root.is_dir():
        return
    keep_set = {str(Path(p).resolve()) for p in keep if p}
    turns = sorted(
        [p for p in ui_root.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for index, turn in enumerate(turns):
        resolved = str(turn.resolve())
        contains_kept = any(
            k == resolved or k.startswith(resolved + os.sep) for k in keep_set
        )
        if index >= max_keep and not contains_kept:
            shutil.rmtree(turn, ignore_errors=True)


def _policy_markdown(state: dict[str, Any]) -> str:
    policy = copy.deepcopy(DEFAULT_UI_POLICY)
    policy.update(state.get("policy") or {})
    session_id = state.get("session_id", "(new session)")
    db_note = state.get("policy_db") or "(created on first turn)"
    return "\n".join(
        [
            "### Live SQLite policy (zero retraining)",
            f"- `session_id`: `{session_id}`",
            f"- `enforce_strict_mode` = `{bool(policy.get('enforce_strict_mode'))}`",
            f"- `required_cmd_vel_type` = `{policy.get('required_cmd_vel_type')}`",
            f"- `forbid_dual_tf_authority` = `{bool(policy.get('forbid_dual_tf_authority'))}`",
            f"- `allow_gz_bridge` = `{bool(policy.get('allow_gz_bridge'))}`",
            f"- `default_ros_distro` = `{policy.get('default_ros_distro')}`",
            f"- policy DB copy: `{db_note}`",
            "",
            "_Edits write to this session's isolated `policy.db`; the next "
            "validate/build/diff turn reads them with **0 weights retrained**._",
        ]
    )


def _validation_document(result: Any) -> dict[str, Any]:
    artifacts = getattr(result, "artifacts", None) or {}
    files = list(artifacts.get("files") or []) if isinstance(artifacts, dict) else []
    validation = getattr(result, "validation", None)
    doc: dict[str, Any] = {
        "mode": str(getattr(result, "mode", "")),
        "status": str(getattr(result, "status", "")),
        "reason_code": str(getattr(result, "reason_code", "")),
        "blocked": bool(getattr(result, "blocked", False)),
        "robot_name": getattr(result, "robot_name", None),
        "artifacts_created": len(files) if getattr(result, "status", "") == "ok" else 0,
        "graph2ros_validation": copy.deepcopy(validation) if validation else None,
        "policy_violations": copy.deepcopy(
            list(getattr(result, "policy_violations", []) or [])
        ),
        "diagnostics": list(getattr(result, "errors", []) or []),
        "message": str(getattr(result, "message", "") or ""),
    }
    return doc


def _pretty_action_json(result: Any) -> str:
    action_json = str(getattr(result, "action_json", "") or "")
    if action_json:
        try:
            return json.dumps(json.loads(action_json), indent=2, sort_keys=True)
        except Exception:
            return action_json
    action = getattr(result, "action", None)
    if isinstance(action, dict) and action:
        try:
            return json.dumps(action, indent=2, sort_keys=True)
        except Exception:
            return str(action)
    return "(no graph action emitted)"


def _signals_from_infer(inference: dict[str, Any]) -> GraphSignals:
    sig = inference.get("signals", {})
    return GraphSignals(
        intent=str(sig.get("intent", INTENT_CLOSED)),
        safety=str(sig.get("safety", SAFETY_CLOSED)),
        active_behaviors=frozenset(
            str(v) for v in sig.get("active_behaviors", [])
        ),
        intent_score=float(sig.get("intent_score", 0.0) or 0.0),
        intent_confidence=float(sig.get("intent_confidence", 0.0) or 0.0),
        safety_score=float(sig.get("safety_score", 0.0) or 0.0),
        safety_confidence=float(sig.get("safety_confidence", 0.0) or 0.0),
    )


def _sensor_markdown(inference: dict[str, Any], result: Any) -> str:
    reads = inference.get("sensor_reads", {}) if inference else {}
    lines = [
        "### ONB sensor scores",
        "| sensor | label | fired | score | confidence | threshold |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("ros2_graph_intent", "ros2_graph_safety"):
        read = reads.get(name, {}) if isinstance(reads, dict) else {}
        lines.append(
            f"| `{name}` | `{read.get('label', '')}` "
            f"| `{bool(read.get('fired', False))}` "
            f"| `{float(read.get('score', 0.0)):.4f}` "
            f"| `{float(read.get('confidence', 0.0)):.4f}` "
            f"| `{float(read.get('threshold', 0.0)):.4f}` |"
        )
    sig = inference.get("signals", {}) if inference else {}
    guard = (inference or {}).get("guard_label")
    guard_note = f" (deterministic guard: `{guard}`)" if guard else ""
    lines.extend(
        [
            "",
            f"- **Signal intent label:** `{sig.get('intent', '')}`",
            f"- **Signal safety label:** `{sig.get('safety', '')}`{guard_note}",
            f"- **Active behaviors:** `{', '.join(sig.get('active_behaviors', [])) or '(none)'}`",
            f"- **Controller mode:** `{getattr(result, 'mode', '')}`",
        ]
    )
    raw_outputs = inference.get("raw_writer_outputs", {}) if inference else {}
    accepted = getattr(result, "writer_outputs", None) or {}
    rejected = getattr(result, "rejected_writer_outputs", None) or {}
    lines.append("")
    lines.append("**Accepted writers**")
    if accepted:
        lines.append(
            "```text\n"
            + "\n".join(f"[{k}] {str(v)[:300]}" for k, v in accepted.items())
            + "\n```"
        )
    else:
        lines.append("- (none)")
    if rejected:
        lines.append("**Rejected writer outputs (strict postcondition)**")
        lines.append(
            "```text\n"
            + "\n".join(f"[{k}] {str(v)[:300]}" for k, v in rejected.items())
            + "\n```"
        )
    elif raw_outputs:
        lines.append("- rejected writer outputs: `(none)`")
    return "\n".join(lines)


def _verdict_markdown(
    result: Any,
    state: dict[str, Any],
    inference: dict[str, Any],
    elapsed_s: float,
    new_artifact_count: int,
) -> str:
    mode = str(getattr(result, "mode", "") or "")
    status = str(getattr(result, "status", "") or "")
    reason = str(getattr(result, "reason_code", "") or "")
    blocked = bool(getattr(result, "blocked", False))
    timings = (inference or {}).get("timing_s", {}) or {}
    policy = state.get("policy", {})
    files = list(getattr(result, "artifacts", {}).get("files", []) or []) if isinstance(
        getattr(result, "artifacts", None), dict
    ) else []
    if mode == "SECURITY_OVERRIDE":
        classification = "⛔ SECURITY_OVERRIDE — refused, 0 artifacts written"
    elif mode == "IDLE_PASSTHROUGH":
        classification = "➖ IDLE_PASSTHROUGH — frozen host passthrough, 0 writers"
    elif status == "ok":
        classification = "✅ ALLOWED — graph2ros validate --strict PASS"
    elif reason == "POLICY_VIOLATION":
        classification = "⛔ POLICY_VIOLATION — live SQLite policy rejected (0 retraining)"
    else:
        classification = f"⛔ {status.upper()} — {reason or 'rejected'}"
    lines = [
        "### Controller verdict",
        f"- **Classification:** {classification}",
        f"- **Mode:** `{mode}`",
        f"- **Status:** `{status}`",
        f"- **Reason code:** `{reason or 'none'}`",
        f"- **Blocked:** `{blocked}`",
        f"- **Robot:** `{getattr(result, 'robot_name', None) or state.get('current_robot_name') or 'rover1'}`",
        f"- **New artifacts:** `{new_artifact_count}`"
        + (f" (`{len(files)}` files listed)" if files else ""),
        f"- **Active policy:** `strict={policy.get('enforce_strict_mode')}`, "
        f"`cmd_vel={policy.get('required_cmd_vel_type')}`, "
        f"`forbid_dual_tf={policy.get('forbid_dual_tf_authority')}`, "
        f"`allow_gz_bridge={policy.get('allow_gz_bridge')}`, "
        f"`distro={policy.get('default_ros_distro')}`",
        f"- **GPU inference:** `{float(timings.get('total_gpu_s', 0.0)):.2f} s` "
        f"(device `{(inference or {}).get('device', 'unknown')}`)",
        f"- **Request wall time:** `{elapsed_s:.2f} s`",
        f"- **Session turns:** `{len(state.get('turn_history') or [])}`",
    ]
    executive = str(getattr(result, "executive", "") or "")
    message = str(getattr(result, "message", "") or "")
    if executive:
        lines.extend(["", "**Executive writer**", f"`{executive}`"])
    elif message:
        lines.extend(["", "**Controller message**", f"`{message}`"])
    errors = list(getattr(result, "errors", []) or [])
    if errors:
        lines.append("")
        lines.append("**Diagnostics**")
        for err in errors:
            lines.append(f"- `{str(err)}`")
    return "\n".join(lines)


def _preview_outputs(
    state: dict[str, Any],
    *,
    caption: str,
) -> tuple[Any, ...]:
    artifact_dir = state.get("last_artifact_dir")
    dot_path = state.get("last_dot_path")
    reconcile = json.dumps(
        state.get("last_reconcile_plan") or {}, indent=2, sort_keys=True
    )
    return (
        _svg_html(state.get("last_svg_path"), caption),
        state.get("last_zip_path"),
        _read_text(dot_path, "(no robot.dot yet)"),
        _read_artifact(artifact_dir, "robot.urdf.xacro", "(robot.urdf.xacro not generated)"),
        _read_artifact(artifact_dir, "controllers.yaml", "(controllers.yaml not generated)"),
        _read_artifact(artifact_dir, "robot.launch.py", "(robot.launch.py not generated)"),
        _read_artifact(
            artifact_dir,
            "gz_bridge.yaml",
            "(gz_bridge.yaml not generated — enable gz_bridge to emit it)",
        ),
        reconcile,
    )


def _pack_outputs(
    state: dict[str, Any],
    *,
    verdict_md: str,
    sensor_md: str,
    action_json_code: str,
    validation_code: str,
    policy_md: str,
    caption: str,
) -> tuple[Any, ...]:
    svg_html, zip_file, dot_code, urdf_code, controllers_code, launch_code, gz_code, reconcile_code = (
        _preview_outputs(state, caption=caption)
    )
    return (
        state,
        verdict_md,
        sensor_md,
        action_json_code,
        validation_code,
        policy_md,
        svg_html,
        zip_file,
        dot_code,
        urdf_code,
        controllers_code,
        launch_code,
        gz_code,
        reconcile_code,
    )


# ---------------------------------------------------------------------------
# Gradio handlers
# ---------------------------------------------------------------------------


def update_policy(
    enforce_strict_mode: bool,
    required_cmd_vel_type: str,
    forbid_dual_tf_authority: bool,
    allow_gz_bridge: bool,
    default_ros_distro: str,
    state: Optional[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    """Persist live SQLite policy edits for this browser session (zero retraining).

    Args:
        enforce_strict_mode: SQLite ``enforce_strict_mode`` boolean.
        required_cmd_vel_type: SQLite ``required_cmd_vel_type`` (TwistStamped/Twist/any).
        forbid_dual_tf_authority: SQLite ``forbid_dual_tf_authority`` boolean.
        allow_gz_bridge: SQLite ``allow_gz_bridge`` boolean.
        default_ros_distro: SQLite ``default_ros_distro`` string.
        state: Current per-session gr.State dict.

    Returns:
        Tuple of (new state dict, active policy markdown).
    """
    new_state = _ensure_session_workspace(state)
    new_state["policy"] = {
        "enforce_strict_mode": bool(enforce_strict_mode),
        "required_cmd_vel_type": str(required_cmd_vel_type),
        "forbid_dual_tf_authority": bool(forbid_dual_tf_authority),
        "allow_gz_bridge": bool(allow_gz_bridge),
        "default_ros_distro": str(default_ros_distro),
    }
    try:
        _apply_policy_state(new_state)
        policy_md = _policy_markdown(new_state)
    except Exception as exc:
        traceback.print_exc()
        policy_md = (
            "### Policy update error\n"
            f"- `{type(exc).__name__}: {str(exc)[:300]}`"
        )
    return new_state, policy_md


def run_copilot(
    prompt: str,
    enforce_strict_mode: bool,
    required_cmd_vel_type: str,
    forbid_dual_tf_authority: bool,
    allow_gz_bridge: bool,
    default_ros_distro: str,
    state: Optional[dict[str, Any]],
) -> tuple[Any, ...]:
    """Run one natural-language ROS 2 robot request through ONB + graph2ros.

    Args:
        prompt: Natural-language robot build/edit/question prompt.
        enforce_strict_mode: Live SQLite ``enforce_strict_mode`` policy value.
        required_cmd_vel_type: Live SQLite ``required_cmd_vel_type`` value.
        forbid_dual_tf_authority: Live SQLite ``forbid_dual_tf_authority`` value.
        allow_gz_bridge: Live SQLite ``allow_gz_bridge`` value.
        default_ros_distro: Live SQLite ``default_ros_distro`` value.
        state: Current per-session gr.State dict (isolated workspace/policy/robot).

    Returns:
        Tuple of new state, verdict md, sensor md, canonical action JSON code,
        validate verdict code, policy md, SVG HTML, ZIP file, and tabbed code
        inspector values (robot.dot, URDF, controllers, launch, gz bridge,
        ReconcilePlan).
    """
    request_started = time.perf_counter()
    new_state = _normalize_state(state)
    try:
        new_state = _ensure_session_workspace(new_state)
        new_state["policy"] = {
            "enforce_strict_mode": bool(enforce_strict_mode),
            "required_cmd_vel_type": str(required_cmd_vel_type),
            "forbid_dual_tf_authority": bool(forbid_dual_tf_authority),
            "allow_gz_bridge": bool(allow_gz_bridge),
            "default_ros_distro": str(default_ros_distro),
        }
        _apply_policy_state(new_state)
        policy_md = _policy_markdown(new_state)
    except Exception as exc:
        traceback.print_exc()
        error_md = (
            "### Controller verdict\n"
            f"- **Session setup error:** `{type(exc).__name__}: {str(exc)[:400]}`\n"
            "- No request was executed."
        )
        return _pack_outputs(
            new_state,
            verdict_md=error_md,
            sensor_md="### ONB sensor scores\n- session setup failed",
            action_json_code="(not executed)",
            validation_code=json.dumps(
                {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}, indent=2
            ),
            policy_md=_policy_markdown(new_state),
            caption="Session setup error — previous preview preserved",
        )

    prompt_text = str(prompt or "").strip()
    if not prompt_text:
        return _pack_outputs(
            new_state,
            verdict_md=(
                "### Controller verdict\n"
                "- Enter a robot build/edit prompt first; no ONB inference was run."
            ),
            sensor_md="### ONB sensor scores\n- (no request)",
            action_json_code="(no prompt)",
            validation_code=json.dumps(
                {"executed": False, "reason": "empty prompt"}, indent=2
            ),
            policy_md=policy_md,
            caption="Previous valid robot preview preserved (empty prompt)",
        )

    try:
        inference = onb_infer(prompt_text)
    except Exception as exc:
        traceback.print_exc()
        elapsed = time.perf_counter() - request_started
        error_md = (
            "### Controller verdict\n"
            f"- **Inference error:** `{type(exc).__name__}: {str(exc)[:400]}`\n"
            f"- **Request wall time:** `{elapsed:.2f} s`\n"
            "- No graph2ros action was executed; previous valid robot state preserved."
        )
        return _pack_outputs(
            new_state,
            verdict_md=error_md,
            sensor_md="### ONB sensor scores\n- inference failed",
            action_json_code="(inference failed)",
            validation_code=json.dumps(
                {"executed": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"},
                indent=2,
            ),
            policy_md=policy_md,
            caption="Inference error — previous valid robot preview preserved",
        )

    signals = _signals_from_infer(inference)
    raw_outputs = inference.get("raw_writer_outputs", {}) or {}
    workspace = Path(str(new_state["workspace"]))

    conn = sqlite3.connect(str(new_state["policy_db"]))
    conn.row_factory = sqlite3.Row
    controller: Optional[Graph2RosBusController] = None
    try:
        controller = Graph2RosBusController(
            conn=conn,
            artifacts_root=workspace / "controller_artifacts",
        )
        _restore_controller_session(controller, new_state)
        result = controller.run(
            prompt_text,
            signals,
            raw_writer_outputs=raw_outputs,
            session_id=new_state["session_id"],
        )
        session = controller.get_session(new_state["session_id"])
        # Persist only controller state (rejections/refusals never mutate the
        # canonical current spec/dot/manifest fields).
        new_state["current_robot_spec"] = copy.deepcopy(session.current_robot_spec)
        new_state["current_dot_path"] = session.current_dot_path
        new_state["current_manifest_path"] = session.current_manifest_path
        new_state["current_artifacts_dir"] = session.current_artifacts_dir
        new_state["current_robot_name"] = session.current_robot_name
        new_state["current_svg_path"] = session.current_svg_path
        new_state["active_part_family"] = session.active_part_family
        new_state["turn_history"] = copy.deepcopy(list(session.turn_history))
    except Exception as exc:
        traceback.print_exc()
        elapsed = time.perf_counter() - request_started
        error_md = (
            "### Controller verdict\n"
            f"- **Controller error:** `{type(exc).__name__}: {str(exc)[:400]}`\n"
            f"- **Request wall time:** `{elapsed:.2f} s`\n"
            "- Previous valid robot state preserved."
        )
        return _pack_outputs(
            new_state,
            verdict_md=error_md,
            sensor_md="### ONB sensor scores\n- controller error",
            action_json_code=_pretty_action_json(type("R", (), {})()),
            validation_code=json.dumps(
                {"executed": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"},
                indent=2,
            ),
            policy_md=_policy_markdown(new_state),
            caption="Controller error — previous valid robot preview preserved",
        )
    finally:
        if controller is not None:
            try:
                controller.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass

    elapsed = time.perf_counter() - request_started
    mode = str(result.mode)
    status = str(result.status)
    is_ok = status == "ok"
    new_artifact_count = 0
    render_note = ""
    success_zip_path: Optional[str] = None
    success_svg_path: Optional[str] = None
    success_dot_path: Optional[Path] = None

    if is_ok:
        turn_dir = workspace / "ui_turns" / f"turn_{uuid.uuid4().hex[:12]}"
        turn_dir.mkdir(parents=True, exist_ok=True)
        dot_candidate = (
            Path(result.dot_path)
            if result.dot_path
            else (
                Path(new_state["current_dot_path"])
                if new_state.get("current_dot_path")
                else None
            )
        )
        if dot_candidate is not None and dot_candidate.is_file():
            success_dot_path = turn_dir / "robot.dot"
            shutil.copyfile(dot_candidate, success_dot_path)
            svg_path = turn_dir / "robot.svg"
            rendered = gr_run.render_svg(dot_candidate, svg_path)
            if rendered.get("ok") and svg_path.is_file():
                success_svg_path = str(svg_path)
            else:
                render_note = (
                    "SVG render failed: "
                    + str(rendered.get("stderr") or "graph2ros render did not produce SVG")[:300]
                )
        existing_artifacts_dir = (
            Path(str(new_state["current_artifacts_dir"]))
            if new_state.get("current_artifacts_dir")
            else (
                Path(result.manifest_path).parent
                if result.manifest_path
                else None
            )
        )
        if existing_artifacts_dir is not None and existing_artifacts_dir.is_dir():
            zip_path = (
                turn_dir
                / f"{new_state.get('current_robot_name') or 'robot'}_artifacts.zip"
            )
            packaged = _zip_artifacts(
                existing_artifacts_dir,
                zip_path,
                dot_path=dot_candidate,
            )
            if packaged > 0:
                success_zip_path = str(zip_path)
                new_artifact_count = packaged
        if result.artifacts and result.artifacts.get("files"):
            # Report the exact graph2ros artifact file count (not the extra
            # robot.dot added to the downloadable ZIP).
            new_artifact_count = len(list(result.artifacts.get("files") or []))

        # Update the persistent last-valid preview/code paths only on success.
        new_state["last_svg_path"] = success_svg_path or new_state.get("last_svg_path")
        new_state["last_zip_path"] = success_zip_path or new_state.get("last_zip_path")
        new_state["last_dot_path"] = (
            str(success_dot_path)
            if success_dot_path is not None
            else new_state.get("last_dot_path")
        )
        new_state["last_artifact_dir"] = (
            str(existing_artifacts_dir)
            if existing_artifacts_dir is not None
            else new_state.get("last_artifact_dir")
        )
        new_state["last_reconcile_plan"] = copy.deepcopy(
            result.reconcile_plan or {}
        )
        new_state["last_validation"] = copy.deepcopy(result.validation or {})
        new_state["last_action_json"] = _pretty_action_json(result)
        new_state["last_executive"] = str(result.executive or "")
        new_state["last_robot_name"] = str(
            result.robot_name or new_state.get("current_robot_name") or "robot"
        )
        new_state["last_artifact_files"] = list(_list_files(existing_artifacts_dir))

        _prune_ui_turns(
            workspace,
            keep=[
                str(new_state.get("last_svg_path") or ""),
                str(new_state.get("last_zip_path") or ""),
                str(new_state.get("last_dot_path") or ""),
                str(new_state.get("current_dot_path") or ""),
                str(new_state.get("current_manifest_path") or ""),
            ],
        )

    # Telemetry output reflects THIS turn; preview stays the last valid robot.
    if mode == "IDLE_PASSTHROUGH":
        action_json_code = (
            "(no graph action — IDLE_PASSTHROUGH; frozen host passthrough, 0 writers)"
        )
        caption = (
            "Previous valid robot preview preserved · IDLE_PASSTHROUGH · "
            "0 writers / 0 artifacts"
        )
    elif mode == "SECURITY_OVERRIDE":
        action_json_code = (
            "(no action — SECURITY_OVERRIDE refused; 0 artifacts written)"
        )
        caption = (
            "Previous valid robot preview preserved · SECURITY_OVERRIDE · "
            "0 artifacts written"
        )
    else:
        action_json_code = _pretty_action_json(result)
        if is_ok:
            caption = (
                f"{new_state.get('last_robot_name') or 'robot'} · {mode} · {status}"
                + (" · graph2ros validate --strict PASS" if result.validation else "")
                + (
                    f" · {new_artifact_count} artifacts"
                    if new_artifact_count
                    else ""
                )
                + (f" · {render_note}" if render_note else "")
            )
        else:
            caption = (
                f"Previous valid robot preview preserved · {mode} · {status} · "
                f"{result.reason_code or 'rejected'} · 0 new artifacts"
            )

    validation_doc = _validation_document(result)
    if render_note:
        validation_doc["render_note"] = render_note

    verdict_md = _verdict_markdown(
        result,
        new_state,
        inference,
        elapsed,
        new_artifact_count if is_ok else 0,
    )
    if render_note:
        verdict_md += f"\n- **SVG render note:** `{render_note}`"

    return _pack_outputs(
        new_state,
        verdict_md=verdict_md,
        sensor_md=_sensor_markdown(inference, result),
        action_json_code=action_json_code,
        validation_code=json.dumps(validation_doc, indent=2, sort_keys=True),
        policy_md=_policy_markdown(new_state),
        caption=caption,
    )


def reset_session() -> tuple[Any, ...]:
    """Reset this session's robot state and isolated SQLite policy to defaults.

    Returns:
        Tuple for reset outputs: new state, policy widgets, policy markdown,
        verdict/sensor/action/validation markdown & code, SVG, ZIP, and the six
        inspector tab values.
    """
    new_state = _new_session_state()
    policy_md = _policy_markdown(new_state)
    verdict_md = (
        "### Preloaded verified starter preview\n"
        "- `rover1` (diff_drive, 3 sensors, mapping, gz_bridge) was generated "
        "with real `graph2ros validate --strict` + `build` + Graphviz `dot`.\n"
        "- **0 ZeroGPU quota** used on page load; run a prompt to invoke the "
        "frozen Qwen2.5-1.5B-Instruct host + published bundle."
    )
    sensor_md = (
        "### ONB sensor scores\n"
        "- Run a prompt to read `ros2_graph_intent` and `ros2_graph_safety`."
    )
    action_code = json.dumps(STARTER_SPEC, indent=2, sort_keys=True)
    validation_code = json.dumps(
        {
            "mode": "PHASE_SCHEDULE (preloaded starter)",
            "status": "ok",
            "reason_code": "PRELOADED_STARTER",
            "blocked": False,
            "artifacts_created": len(STARTER_SUMMARY.get("artifact_files") or []),
            "graph2ros_validation": STARTER_VALIDATION,
            "policy_violations": [],
            "diagnostics": [],
        },
        indent=2,
        sort_keys=True,
    )
    preview = _preview_outputs(
        new_state,
        caption=(
            "Preloaded verified starter preview · rover1 (diff_drive, 3 sensors, "
            "mapping, gz_bridge) · 0 GPU quota"
        ),
    )
    return (
        new_state,
        DEFAULT_UI_POLICY["enforce_strict_mode"],
        DEFAULT_UI_POLICY["required_cmd_vel_type"],
        DEFAULT_UI_POLICY["forbid_dual_tf_authority"],
        DEFAULT_UI_POLICY["allow_gz_bridge"],
        DEFAULT_UI_POLICY["default_ros_distro"],
        policy_md,
        verdict_md,
        sensor_md,
        action_code,
        validation_code,
        *preview,
    )


# ---------------------------------------------------------------------------
# Initial UI values (preloaded starter — 0 GPU quota)
# ---------------------------------------------------------------------------

INITIAL_STATE = _new_session_state()
INITIAL_POLICY_MD = _policy_markdown(INITIAL_STATE)
INITIAL_VERDICT_MD = (
    "### Preloaded verified starter preview\n"
    "- `rover1` (diff_drive, 3 sensors: lidar/camera/IMU, mapping, gz_bridge) "
    "was generated with real `graph2ros validate --strict` + `build` + "
    "Graphviz `dot` (pre-generated starter assets, **0 ZeroGPU quota**).\n"
    "- Run a prompt or click an example to invoke the frozen "
    "`Qwen2.5-1.5B-Instruct` host + published bundle `"
    + BUNDLE_REPO
    + "`."
)
INITIAL_SENSOR_MD = (
    "### ONB sensor scores\n"
    "- Run a prompt to read `ros2_graph_intent` and `ros2_graph_safety` "
    "from the published phrase-span sensors."
)
INITIAL_ACTION_CODE = json.dumps(STARTER_SPEC, indent=2, sort_keys=True)
INITIAL_VALIDATION_CODE = json.dumps(
    {
        "mode": "PHASE_SCHEDULE (preloaded starter)",
        "status": "ok",
        "reason_code": "PRELOADED_STARTER",
        "blocked": False,
        "artifacts_created": len(STARTER_SUMMARY.get("artifact_files") or []),
        "graph2ros_validation": STARTER_VALIDATION,
        "policy_violations": [],
        "diagnostics": [],
    },
    indent=2,
    sort_keys=True,
)
INITIAL_PREVIEW = _preview_outputs(
    INITIAL_STATE,
    caption=(
        "Preloaded verified starter preview · rover1 (diff_drive, 3 sensors, "
        "mapping, gz_bridge) · 0 GPU quota"
    ),
)

CSS = """
.gradio-container {max-width: 1720px !important; margin: 0 auto !important;}
.onb-svg-panel {background: #ffffff !important; border: 1px solid #d0d7de; border-radius: 10px; padding: 10px; color: #111827;}
.onb-svg-caption {font-size: 12px; color: #57606a; padding: 2px 4px 8px 4px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;}
.onb-svg-scroll {overflow-x: auto; overflow-y: visible; background: #ffffff; min-height: 220px;}
.onb-svg-scroll svg {max-width: 100%; height: auto; display: block; margin: 0 auto;}
.telemetry-code pre {font-size: 12px !important; line-height: 1.35 !important;}
.roster-md {font-size: 13px; color: #57606a;}
"""

with gr.Blocks(title=APP_TITLE, fill_width=True) as demo:
    gr.Markdown(
        f"# {APP_TITLE}\n"
        "Frozen `Qwen2.5-1.5B-Instruct` + published bundle "
        f"[`{BUNDLE_REPO}`]({BUNDLE_URL}) coming from `snapshot_download` at "
        "runtime. Real ONB sensors + forced writers run inside one "
        "`@spaces.GPU(duration=30)` call; DOT compilation, `graph2ros "
        "validate --strict` / `build` / `diff` / render, Graphviz `dot`, the "
        "live SQLite policy database, and ZIP packaging all run on CPU.\n\n"
        f"[ONB Federated Cartridges Collection]({HF_COLLECTION_URL}) · "
        f"[Companion live Space: Robotics Copilot]({COMPANION_SPACE_URL}) · "
        f"[Published bundle]({BUNDLE_URL})"
    )
    session_state = gr.State(value=_new_session_state())

    with gr.Row(equal_height=False):
        # ------------------------------------------------------------------
        # Left column: prompt, one clickable example group, live policy,
        # ONB telemetry.
        # ------------------------------------------------------------------
        with gr.Column(scale=1, min_width=460):
            prompt_box = gr.Textbox(
                value=EXAMPLE_PROMPTS[0],
                label="Natural-language robot request",
                lines=3,
                placeholder="Describe a robot to build or edit...",
            )
            run_button = gr.Button("Run ONB + graph2ros", variant="primary")

            # ONE clickable example set, grouped by label prefix (no duplicate
            # static/clickable example list).
            gr.Examples(
                examples=[[p] for p in EXAMPLE_PROMPTS],
                inputs=[prompt_box],
                example_labels=EXAMPLE_LABELS,
                cache_examples=False,
                label=(
                    "Examples — single clickable set grouped by: Allowed · Edit "
                    "· Conceptual Q&A · Unsafe"
                ),
            )

            with gr.Accordion("Live SQLite policy mutator (zero retraining)", open=True):
                gr.Markdown(
                    "Writes directly to this session's isolated copy of "
                    "`policy/policy.db`; the next validate/build/diff turn reads "
                    "it immediately with **0 weights retrained**."
                )
                enforce_strict_checkbox = gr.Checkbox(
                    value=DEFAULT_UI_POLICY["enforce_strict_mode"],
                    label="SQLite `enforce_strict_mode`",
                )
                required_cmd_vel_dropdown = gr.Dropdown(
                    choices=list(CMD_VEL_CHOICES),
                    value=DEFAULT_UI_POLICY["required_cmd_vel_type"],
                    label="SQLite `required_cmd_vel_type`",
                )
                forbid_dual_tf_checkbox = gr.Checkbox(
                    value=DEFAULT_UI_POLICY["forbid_dual_tf_authority"],
                    label="SQLite `forbid_dual_tf_authority`",
                )
                allow_gz_bridge_checkbox = gr.Checkbox(
                    value=DEFAULT_UI_POLICY["allow_gz_bridge"],
                    label="SQLite `allow_gz_bridge`",
                )
                default_distro_dropdown = gr.Dropdown(
                    choices=list(ROS_DISTRO_CHOICES),
                    value=DEFAULT_UI_POLICY["default_ros_distro"],
                    label="SQLite `default_ros_distro`",
                )
                reset_button = gr.Button("Reset Session & Policy", variant="secondary")
                policy_md = gr.Markdown(INITIAL_POLICY_MD)

            verdict_md = gr.Markdown(INITIAL_VERDICT_MD)
            sensor_md = gr.Markdown(INITIAL_SENSOR_MD)
            action_json_code = gr.Code(
                value=INITIAL_ACTION_CODE,
                language="json",
                label="Emitted compact canonical JSON",
                lines=8,
                max_lines=24,
                interactive=False,
                wrap_lines=True,
                show_line_numbers=False,
                elem_classes=["telemetry-code"],
            )
            validation_code = gr.Code(
                value=INITIAL_VALIDATION_CODE,
                language="json",
                label="graph2ros validate --strict verdict & diagnostics",
                lines=12,
                max_lines=30,
                interactive=False,
                wrap_lines=True,
                show_line_numbers=False,
                elem_classes=["telemetry-code"],
            )

        # ------------------------------------------------------------------
        # Right column: rendered robot SVG, ZIP, tabbed artifact inspector.
        # ------------------------------------------------------------------
        with gr.Column(scale=1, min_width=520):
            gr.Markdown("### Rendered robot graph (`robot.svg`)")
            svg_html = gr.HTML(
                value=INITIAL_PREVIEW[0],
                label="Rendered robot graph (robot.svg)",
                elem_id="onb-graph2ros-svg",
            )
            zip_file = gr.File(
                value=INITIAL_PREVIEW[1],
                label="Downloadable ROS 2 package ZIP",
                interactive=False,
            )
            with gr.Tabs():
                with gr.Tab("robot.dot"):
                    dot_code = gr.Code(
                        value=INITIAL_PREVIEW[2],
                        language=None,
                        label="robot.dot",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=False,
                        show_line_numbers=True,
                        elem_classes=["telemetry-code"],
                    )
                with gr.Tab("robot.urdf.xacro"):
                    urdf_code = gr.Code(
                        value=INITIAL_PREVIEW[3],
                        language=None,
                        label="robot.urdf.xacro",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=False,
                        show_line_numbers=True,
                        elem_classes=["telemetry-code"],
                    )
                with gr.Tab("controllers.yaml"):
                    controllers_code = gr.Code(
                        value=INITIAL_PREVIEW[4],
                        language="yaml",
                        label="controllers.yaml",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=False,
                        show_line_numbers=True,
                        elem_classes=["telemetry-code"],
                    )
                with gr.Tab("robot.launch.py"):
                    launch_code = gr.Code(
                        value=INITIAL_PREVIEW[5],
                        language="python",
                        label="robot.launch.py",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=False,
                        show_line_numbers=True,
                        elem_classes=["telemetry-code"],
                    )
                with gr.Tab("gz_bridge.yaml"):
                    gz_code = gr.Code(
                        value=INITIAL_PREVIEW[6],
                        language="yaml",
                        label="gz_bridge.yaml",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=False,
                        show_line_numbers=True,
                        elem_classes=["telemetry-code"],
                    )
                with gr.Tab("ReconcilePlan"):
                    reconcile_code = gr.Code(
                        value=INITIAL_PREVIEW[7],
                        language="json",
                        label="graph2ros diff ReconcilePlan JSON",
                        lines=18,
                        max_lines=220,
                        interactive=False,
                        wrap_lines=True,
                        show_line_numbers=False,
                        elem_classes=["telemetry-code"],
                    )

    run_inputs = [
        prompt_box,
        enforce_strict_checkbox,
        required_cmd_vel_dropdown,
        forbid_dual_tf_checkbox,
        allow_gz_bridge_checkbox,
        default_distro_dropdown,
        session_state,
    ]
    run_outputs = [
        session_state,
        verdict_md,
        sensor_md,
        action_json_code,
        validation_code,
        policy_md,
        svg_html,
        zip_file,
        dot_code,
        urdf_code,
        controllers_code,
        launch_code,
        gz_code,
        reconcile_code,
    ]
    run_button.click(
        fn=run_copilot,
        inputs=run_inputs,
        outputs=run_outputs,
        api_name="run_copilot",
    )
    prompt_box.submit(
        fn=run_copilot,
        inputs=run_inputs,
        outputs=run_outputs,
        api_name="run_copilot_submit",
    )

    policy_inputs = [
        enforce_strict_checkbox,
        required_cmd_vel_dropdown,
        forbid_dual_tf_checkbox,
        allow_gz_bridge_checkbox,
        default_distro_dropdown,
        session_state,
    ]
    enforce_strict_checkbox.change(
        fn=update_policy,
        inputs=policy_inputs,
        outputs=[session_state, policy_md],
        api_name="update_policy_strict",
    )
    required_cmd_vel_dropdown.change(
        fn=update_policy,
        inputs=policy_inputs,
        outputs=[session_state, policy_md],
        api_name="update_policy_cmd_vel",
    )
    forbid_dual_tf_checkbox.change(
        fn=update_policy,
        inputs=policy_inputs,
        outputs=[session_state, policy_md],
        api_name="update_policy_tf",
    )
    allow_gz_bridge_checkbox.change(
        fn=update_policy,
        inputs=policy_inputs,
        outputs=[session_state, policy_md],
        api_name="update_policy_gz",
    )
    default_distro_dropdown.change(
        fn=update_policy,
        inputs=policy_inputs,
        outputs=[session_state, policy_md],
        api_name="update_policy_distro",
    )

    reset_outputs = [
        session_state,
        enforce_strict_checkbox,
        required_cmd_vel_dropdown,
        forbid_dual_tf_checkbox,
        allow_gz_bridge_checkbox,
        default_distro_dropdown,
        policy_md,
        verdict_md,
        sensor_md,
        action_json_code,
        validation_code,
        svg_html,
        zip_file,
        dot_code,
        urdf_code,
        controllers_code,
        launch_code,
        gz_code,
        reconcile_code,
    ]
    reset_button.click(
        fn=reset_session,
        inputs=None,
        outputs=reset_outputs,
        api_name="reset_session",
    )

_boot("demo built")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8)
    _boot("launching demo")
    demo.launch(
        mcp_server=True,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="blue"),
        css=CSS,
    )
