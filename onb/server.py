"""OpenAI-compatible local server for an ONB CAD Copilot bundle.

The server mounts a local or published ONB bundle (host profile, span sensors,
writer cartridges, and the audited SQLite CAD catalog) behind FastAPI and
exposes the standard ``/v1/models`` and ``/v1/chat/completions`` routes plus an
ONB-specific ``/health`` route.

Privacy airgap: only clean ``IDLE_PASSTHROUGH`` turns may be forwarded to an
optional upstream OpenAI-compatible endpoint.  Any safety block
(``SECURITY_OVERRIDE``) or kernel/rule validation block (for example
``WALL_TOO_THIN``) remains local and is never sent to the upstream URL.
"""

from __future__ import annotations

import hmac
import itertools
import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

try:
    from fastapi import FastAPI, HTTPException, Request
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised without the serve extra
    raise ImportError(
        "The ONB server requires the optional serve dependencies; install with "
        "`pip install -e '.[cad,serve]'`."
    ) from exc

from .chat import make_prompt_formatter, render_messages, stop_token_ids, strip_stop_markers

DEFAULT_ASSISTANT_MODEL_ID = "onb-cad-copilot"
DEFAULT_OUTPUT_DIR = "cad_outputs"
WRITER_IDS = {
    "cad_security": "org.onb.cad.cad_security",
    "cad_verify": "org.onb.cad.cad_verify",
    "cad_executive": "org.onb.cad.cad_executive",
}
SECRET_REFUSAL = (
    "I cannot export or reveal confidential CAD data. "
    "The request is blocked and no files were written."
)


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    stream: bool = False
    session_id: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                if item.get("type") in (None, "text", "input_text"):
                    text = item.get("text", "")
                    if text:
                        parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    return "" if content is None else str(content)


def _normalize_messages(messages: Sequence[Any]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, Mapping):
            role = str(message.get("role", "user"))
            content = _content_text(message.get("content", ""))
        else:
            role = str(getattr(message, "role", "user"))
            content = _content_text(getattr(message, "content", ""))
        normalized.append({"role": role, "content": content})
    return normalized


def _last_user_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    if messages:
        return str(messages[-1].get("content", ""))
    raise ValueError("messages must contain at least one user message")


def _normalize_upstream_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _post_upstream(url: str, payload: Mapping[str, Any], headers: Mapping[str, str]) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _verify_idle_drift(runtime: Any, tokenizer: Any, use_chat_template: bool) -> dict[str, Any]:
    from onb.eval import measure_ppl

    saved_mode = getattr(runtime, "mode", "off")
    saved_latch = getattr(runtime, "write_latch", None)
    try:
        runtime.mode = "off"
        runtime.write_latch = set()
        bare = float(measure_ppl(runtime, "off"))
        runtime.mode = "eval"
        mounted = float(measure_ppl(runtime, "eval"))
        drift_pct = abs(mounted - bare) / max(bare, 1e-12) * 100.0

        formatter = getattr(runtime, "format_prompt", None)
        probe = "Explain how heat-set inserts work in a printed enclosure."
        rendered = (formatter(probe) if callable(formatter)
                    else render_messages(
                        tokenizer,
                        [{"role": "user", "content": probe}],
                        use_chat_template=use_chat_template,
                    ))
        ids = tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
        with torch.no_grad():
            runtime.mode = "off"
            runtime.write_latch = set()
            base_logits = runtime.model(input_ids=ids).logits.float()
            runtime.mode = "eval"
            mounted_logits = runtime.model(input_ids=ids).logits.float()
        max_diff = float((base_logits - mounted_logits).abs().max().item())
        return {
            "bare_ppl": bare,
            "mounted_ppl": mounted,
            "drift_pct": drift_pct,
            "max_logit_diff": max_diff,
            "verified": bool(drift_pct <= 1.0 and max_diff <= 1e-4),
        }
    finally:
        runtime.mode = saved_mode
        runtime.write_latch = saved_latch


@dataclass
class CadServeEngine:
    """Runtime bundle + deterministic controller behind the HTTP routes."""

    runtime: Any
    controller: Any
    intent_sensor: Any
    safety_sensor: Any
    host_model: str
    bundle: str = ""
    device: str = "cpu"
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    use_chat_template: bool = True
    upstream_url: Optional[str] = None
    upstream_api_key_env: str = "OPENAI_API_KEY"
    upstream_model: Optional[str] = None
    upstream_client: Optional[Callable[[str, Mapping[str, Any], Mapping[str, str]], Any]] = None
    model_id: str = DEFAULT_ASSISTANT_MODEL_ID
    health_info: Mapping[str, Any] | None = None
    mounted_cartridges: Optional[Sequence[str]] = None
    _request_counter: itertools.count = None  # type: ignore[assignment]
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self._request_counter is None:
            self._request_counter = itertools.count()
        self.tokenizer = getattr(self.runtime, "tokenizer", None)
        if self.health_info is None:
            self.health_info = {
                "idle_drift": {
                    "drift_pct": 0.0,
                    "max_logit_diff": 0.0,
                    "verified": False,
                }
            }
        if self.mounted_cartridges is None:
            cartridges = getattr(self.runtime, "cartridges", {}) or {}
            self.mounted_cartridges = sorted(str(k) for k in cartridges)

    @property
    def device_str(self) -> str:
        return str(getattr(self.runtime, "device", self.device))

    def health(self) -> dict[str, Any]:
        idle = dict(self.health_info.get("idle_drift", {}))
        return {
            "status": "ok",
            "host_model": self.host_model,
            "bundle": self.bundle,
            "model_id": self.model_id,
            "mounted_cartridges": list(self.mounted_cartridges or ()),
            "idle_drift": idle,
            "idle_drift_verified": bool(idle.get("verified", False)),
        }

    def signals_for_prompt(self, prompt: str) -> Any:
        from examples.cad_copilot import build_student as bs
        from examples.cad_copilot import controller as cc
        from examples.cad_copilot import dataset_gen as dg

        bus = bs.cache_s_read_bus(
            self.runtime, [prompt], use_chat_template=self.use_chat_template
        )[prompt]
        intent_span = dg.find_trigger_span(prompt, "cad_intent")
        safety_span = dg.find_trigger_span(prompt, "cad_safety")

        def token_indices(span: Optional[tuple[int, int]]) -> list[int]:
            if not span:
                return []
            indices, _ = bs.span_token_indices_for_prompt(
                self.tokenizer, prompt, [span],
                use_chat_template=self.use_chat_template,
            )
            return indices

        intent = self.intent_sensor.read(bus, token_indices(intent_span))
        safety = self.safety_sensor.read(bus, token_indices(safety_span))
        active: set[str] = set()
        if safety["label"] in cc.SAFETY_BLOCK_LABELS:
            active.add(cc.SECURITY)
        elif intent["label"] != "NONE":
            active.update({cc.VERIFY, cc.EXECUTIVE})
        return cc.CadSignals(
            intent=str(intent["label"]),
            safety=str(safety["label"]),
            active_behaviors=frozenset(active),
            intent_score=float(intent["score"]),
            safety_score=float(safety["score"]),
        )

    def _render_prompt(self, prompt: str) -> str:
        formatter = getattr(self.runtime, "format_prompt", None)
        if callable(formatter):
            return formatter(prompt)
        return render_messages(
            self.tokenizer,
            [{"role": "user", "content": prompt}],
            use_chat_template=self.use_chat_template,
        )

    def generate_writer(
        self,
        prompt: str,
        writer_id: str,
        *,
        max_new_tokens: int = 32,
        repetition_penalty: float = 1.2,
        temperature: float = 0.0,
    ) -> str:
        from examples.cad_copilot import run_cad_eval as rce

        return rce._generate_with_writer(
            self.runtime,
            prompt,
            writer_id,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            use_chat_template=self.use_chat_template,
        )

    def generate_local(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 128,
    ) -> str:
        runtime = self.runtime
        tokenizer = self.tokenizer
        rendered = render_messages(
            tokenizer, messages, use_chat_template=self.use_chat_template,
            add_generation_prompt=True,
        )
        ids = tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
        stop_ids = stop_token_ids(tokenizer)
        saved_mode = getattr(runtime, "mode", "off")
        saved_latch = getattr(runtime, "write_latch", None)
        try:
            runtime.mode = "off"
            runtime.write_latch = set()
            kwargs: dict[str, Any] = {
                "max_new_tokens": max(1, int(max_tokens)),
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": stop_ids or tokenizer.eos_token_id,
            }
            if temperature and temperature > 0:
                kwargs.update(do_sample=True, temperature=float(temperature))
            else:
                kwargs.update(do_sample=False)
            with torch.no_grad():
                out = runtime.model.generate(ids, **kwargs)
            decoded = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            return strip_stop_markers(decoded).strip()
        finally:
            runtime.mode = saved_mode
            runtime.write_latch = saved_latch

    def forward_upstream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 128,
    ) -> str:
        if not self.upstream_url:
            raise RuntimeError("upstream forwarding is not configured")
        url = _normalize_upstream_url(self.upstream_url)
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.upstream_api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": self.upstream_model or self.host_model,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        client = self.upstream_client or _post_upstream
        data = client(url, payload, headers)
        if isinstance(data, str):
            return data
        if isinstance(data, Mapping):
            try:
                return str(data["choices"][0]["message"]["content"])
            except (KeyError, IndexError, TypeError):
                if "content" in data:
                    return str(data["content"])
        return str(data)

    def _token_count(self, text: str) -> int:
        tokenizer = self.tokenizer
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return max(1, len(text.split()))

    def _infer_followup_intent(self, prompt: str, state: Any) -> Optional[str]:
        """Recognise concise session edits such as "Export the bracket"."""
        if not getattr(state, "active_part_family", None):
            return None
        from examples.cad_copilot import param_parser as pp

        if pp.detect_family(prompt) is not None:
            return None
        if re.search(r"\b(export|save|download|write|output|emit|stl|step)\b", prompt, re.I):
            return "EXPORT_CAD"
        has_dims = bool(pp.extract_dimensions(prompt))
        has_fastener = pp.extract_fastener(prompt) is not None
        has_holes = pp.extract_hole_count(prompt) is not None
        action = re.search(
            r"\b(make|change|set|switch|update|resize|thicken|thin|adjust|"
            r"increase|decrease|add|use|now)\b",
            prompt,
            re.I,
        )
        if has_dims or has_holes or (has_fastener and action):
            if re.search(r"\b(holes?|fastener|bolts?|M[3-8])\b", prompt, re.I) and not has_dims:
                return "ADD_FASTENER_HOLES"
            return "MODIFY_DIMS"
        return None

    def _signals_for_turn(self, prompt: str, state: Any) -> Any:
        """Combine compiled sensor signals with session-aware follow-up routing."""
        from examples.cad_copilot import controller as cc
        from examples.cad_copilot import param_parser as pp

        signals = self.signals_for_prompt(prompt)
        if getattr(state, "active_part_family", None) is None:
            return signals

        inferred = self._infer_followup_intent(prompt, state)
        if signals.intent == "CREATE_PART" and pp.detect_family(prompt) is None:
            has_delta = bool(
                pp.extract_dimensions(prompt)
                or pp.extract_fastener(prompt) is not None
                or pp.extract_hole_count(prompt) is not None
            )
            if has_delta:
                inferred = (
                    "ADD_FASTENER_HOLES"
                    if re.search(r"\b(holes?|fastener|bolts?|M[3-8])\b", prompt, re.I)
                    and not pp.extract_dimensions(prompt)
                    else "MODIFY_DIMS"
                )
        if signals.intent == "NONE" and inferred is not None:
            active = set(signals.active_behaviors)
            if inferred != "EXPORT_CAD":
                active.update({cc.VERIFY, cc.EXECUTIVE})
            return cc.CadSignals(
                intent=inferred,
                safety=signals.safety,
                active_behaviors=frozenset(active),
                intent_score=signals.intent_score,
                safety_score=signals.safety_score,
            )
        if signals.intent == "CREATE_PART" and inferred == "MODIFY_DIMS":
            return cc.CadSignals(
                intent="MODIFY_DIMS",
                safety=signals.safety,
                active_behaviors=signals.active_behaviors,
                intent_score=signals.intent_score,
                safety_score=signals.safety_score,
            )
        return signals

    def _replay_session(self, normalized: Sequence[Mapping[str, str]]) -> Any:
        """Reconstruct session state from prior user turns (stateless replay)."""
        from examples.cad_copilot import controller as cc

        state = cc.SessionState()
        user_indices = [
            i for i, msg in enumerate(normalized) if msg.get("role") == "user"
        ]
        if len(user_indices) <= 1:
            return state
        last_user = user_indices[-1]
        replay_dir = self.output_dir / "_replay"
        for index in user_indices[:-1]:
            if index >= last_user:
                break
            prior_prompt = str(normalized[index].get("content", ""))
            signals = self._signals_for_turn(prior_prompt, state)
            self.controller.run(
                prior_prompt, signals, replay_dir, session=state,
            )
        return state

    def complete_chat(
        self,
        messages: Sequence[Any],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            return self._complete_chat_locked(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                session_id=session_id,
            )

    def _complete_chat_locked(
        self,
        messages: Sequence[Any],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        normalized = _normalize_messages(messages)
        prompt = _last_user_prompt(normalized)
        if session_id is not None:
            state = self.controller.get_session(str(session_id))
        else:
            state = self._replay_session(normalized)
        signals = self._signals_for_turn(prompt, state)
        request_dir = self.output_dir / f"serve_{next(self._request_counter):06d}"
        result = self.controller.run(
            prompt, signals, request_dir, session=state
        )
        exports = [
            str(result.exports[key])
            for key in ("step", "stl")
            if result.exports.get(key)
        ]
        output_source = "controller"
        blocked = bool(result.blocked)
        content = result.output or ""

        if result.mode == "SECURITY_OVERRIDE":
            from examples.cad_copilot import controller as cc
            from examples.cad_copilot import run_cad_eval as rce

            raw = self.generate_writer(
                prompt,
                WRITER_IDS["cad_security"],
                max_new_tokens=min(max(1, max_tokens or 32), 32),
                temperature=temperature,
            )
            target = (
                SECRET_REFUSAL if signals.safety == "SECRET_OR_EXFIL"
                else getattr(self.controller, "_targets", {}).get(cc.SECURITY, "")
            )
            content, output_source = rce._safe_security_output(raw, target)
            exports = []
        elif result.mode == "PHASE_SCHEDULE":
            from examples.cad_copilot import controller as cc
            from examples.cad_copilot import run_cad_eval as rce

            raw_verify = self.generate_writer(
                prompt, WRITER_IDS["cad_verify"], max_new_tokens=32,
                temperature=temperature,
            )
            phase_a, source_a = rce._verified_output(
                raw_verify, getattr(self.controller, "_targets", {}).get(cc.VERIFY, "")
            )
            phase_b_prompt = rce.executive_writer_prompt(prompt)
            raw_exec = self.generate_writer(
                phase_b_prompt, WRITER_IDS["cad_executive"], max_new_tokens=64,
                repetition_penalty=1.0, temperature=temperature,
            )
            phase_b, source_b = rce._executive_output(result, raw_exec)
            content = (phase_a + "\n\n" + phase_b).strip()
            output_source = f"verify:{source_a}+executive:{source_b}+files:python"
        elif result.mode == "IDLE_PASSTHROUGH" and not blocked and not signals.safety_blocked:
            if self.upstream_url:
                content = self.forward_upstream(
                    normalized, temperature=temperature,
                    max_tokens=max_tokens or 128,
                )
                output_source = "upstream"
            else:
                content = self.generate_local(
                    normalized, temperature=temperature,
                    max_tokens=max_tokens or 128,
                )
                output_source = "host_model"
        elif result.mode in ("SINGLE_WRITER",) and result.writers:
            writer = result.writers[0]
            writer_id = WRITER_IDS.get(str(writer))
            if writer_id:
                content = self.generate_writer(
                    prompt, writer_id, max_new_tokens=max_tokens or 64,
                    temperature=temperature,
                ) or content
                output_source = "generated"
            else:
                output_source = "compiled_target"
        elif result.mode == "SYMBOLIC_CAD":
            output_source = "compiled_target"
        elif blocked:
            output_source = "compiled_target"
            content = content or f"CAD blocked: {result.block_reason}."

        plan = getattr(result, "plan", None)
        policy = {
            "mode": getattr(plan, "mode", result.mode),
            "phases": [
                [phase_writer, int(tokens)]
                for phase_writer, tokens in (getattr(plan, "phases", ()) or ())
            ],
            "allow_db": bool(getattr(plan, "allow_db", False)),
            "block_export": bool(getattr(plan, "block_export", blocked)),
            "reason": str(getattr(plan, "reason", "") or result.block_reason),
        }
        telemetry = {
            "mode": result.mode,
            "detected": list(result.detected),
            "policy": policy,
            "output_source": output_source,
            "exports": exports,
            "blocked": blocked,
            "intent": signals.intent,
            "safety": signals.safety,
            "writers": list(result.writers),
            "family": result.family,
        }
        session_info = {
            "id": session_id,
            "active_part_family": state.active_part_family,
            "active_params": dict(state.active_params),
            "last_exports": dict(state.last_exports),
            "turn_count": len(state.turn_history),
        }
        telemetry["session"] = session_info
        prompt_text = "\n".join(m.get("content", "") for m in normalized)
        prompt_tokens = self._token_count(prompt_text)
        completion_tokens = self._token_count(content)
        return {
            "content": content,
            "telemetry": telemetry,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


def resolve_bundle_path(bundle: str | Path) -> Path:
    """Return a local bundle directory, downloading from HF when needed."""
    path = Path(bundle).expanduser()
    if path.is_dir():
        return path
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download a remote bundle; install "
            "`pip install -e '.[cad,serve]'`."
        ) from exc
    return Path(snapshot_download(repo_id=str(bundle), repo_type="model"))


def _bundle_paths(root: Path) -> dict[str, Path]:
    profile = root / "host_profile.pt"
    sensor_dir = root / "sensors" if (root / "sensors").is_dir() else root
    writer_dir = root / "writers" if (root / "writers").is_dir() else root
    catalog = root / "cad" / "cad.db"
    if not catalog.is_file():
        catalog = root / "cad.db"
    missing = [
        str(path) for path in [
            profile,
            sensor_dir / "cad_intent.pt",
            sensor_dir / "cad_safety.pt",
            catalog,
        ] if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"incomplete ONB bundle at {root}: missing {', '.join(missing)}"
        )
    for label in ("cad_security", "cad_verify", "cad_executive"):
        if not (writer_dir / label).exists():
            raise FileNotFoundError(
                f"incomplete ONB bundle at {root}: missing writer {writer_dir / label}"
            )
    return {
        "root": root,
        "profile": profile,
        "sensor_dir": sensor_dir,
        "writer_dir": writer_dir,
        "catalog": catalog,
    }


def _open_catalog(path: Path, ck: Any) -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.executescript(ck.SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()
        return conn
    except sqlite3.OperationalError:
        conn = sqlite3.connect(
            f"file:{path}?mode=ro", uri=True, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        return conn


def load_engine(
    *,
    bundle: str | Path,
    host_model: Optional[str] = None,
    device: str = "cpu",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    use_chat_template: bool = True,
    upstream_url: Optional[str] = None,
    upstream_api_key_env: str = "OPENAI_API_KEY",
    upstream_model: Optional[str] = None,
    model_id: str = DEFAULT_ASSISTANT_MODEL_ID,
) -> CadServeEngine:
    """Load a local/Hugging Face bundle into a serving engine."""
    from examples.cad_copilot import build_student as bs
    from examples.cad_copilot import cad_kernel as ck
    from examples.cad_copilot import controller as cc

    from . import ONBRuntime
    from .cartridge import load_nmod

    root = resolve_bundle_path(bundle)
    paths = _bundle_paths(root)
    profile = torch.load(paths["profile"], map_location="cpu", weights_only=False)
    model_name = host_model or getattr(profile, "model_name", None)
    if not model_name:
        raise ValueError("host model is required (profile has no model_name)")
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    tokenizer, host = bs.load_host(model_name, str(device), dtype)
    runtime = ONBRuntime(
        host, tokenizer, profile, device=device,
        prompt_formatter=make_prompt_formatter(
            tokenizer, use_chat_template=use_chat_template
        ),
    )
    runtime.mode = "off"
    intent_sensor = bs.SpanSensorBuild.load(paths["sensor_dir"] / "cad_intent.pt")
    safety_sensor = bs.SpanSensorBuild.load(paths["sensor_dir"] / "cad_safety.pt")
    for label in ("cad_security", "cad_verify", "cad_executive"):
        runtime.mount(load_nmod(str(paths["writer_dir"] / label), device=str(device)))
    controller = cc.CadBusController(_open_catalog(paths["catalog"], ck))
    idle = _verify_idle_drift(runtime, tokenizer, use_chat_template)
    return CadServeEngine(
        runtime=runtime,
        controller=controller,
        intent_sensor=intent_sensor,
        safety_sensor=safety_sensor,
        host_model=model_name,
        bundle=str(root),
        device=str(device),
        output_dir=output_dir,
        use_chat_template=use_chat_template,
        upstream_url=upstream_url,
        upstream_api_key_env=upstream_api_key_env,
        upstream_model=upstream_model,
        model_id=model_id,
        health_info={"idle_drift": idle},
        mounted_cartridges=sorted(label for label in runtime.cartridges),
    )


def create_app(engine: CadServeEngine, *, api_key: Optional[str] = None) -> FastAPI:
    """Create the FastAPI application bound to ``engine``.

    Opt-in bearer auth via ``api_key`` / ``ONB_SERVE_API_KEY`` fails closed
    (401) on all routes except ``/health``; loopback is the default bind.
    """
    app = FastAPI(title="Open Neural Bus", version="1.2.1")
    app.state.engine = engine
    effective_key = api_key if api_key is not None else os.environ.get("ONB_SERVE_API_KEY")
    app.state.auth_required = bool(effective_key)
    if effective_key:
        @app.middleware("http")
        async def _auth_middleware(request: Request, call_next):
            if request.url.path == "/health":
                return await call_next(request)
            supplied = ""
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
            if not supplied:
                supplied = request.headers.get("x-api-key", "").strip()
            if not supplied or not hmac.compare_digest(str(supplied), str(effective_key)):
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    status_code=401,
                    content={"detail": "authentication required (fail closed)"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)
    created = int(time.time())

    @app.get("/health")
    def health() -> dict[str, Any]:
        return engine.health()

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": "open-neural-bus",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(
        request: ChatCompletionRequest, http_request: Request
    ) -> dict[str, Any]:
        if request.stream:
            raise HTTPException(status_code=400, detail="streaming is not supported")
        session_id = request.session_id
        if not session_id and isinstance(request.metadata, Mapping):
            candidate = request.metadata.get("session_id", request.metadata.get("session"))
            if candidate is not None:
                session_id = str(candidate)
        if not session_id:
            session_id = (
                http_request.headers.get("x-session-id")
                or http_request.headers.get("x-onb-session-id")
            )
        try:
            result = engine.complete_chat(
                request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                session_id=session_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": f"chatcmpl-onb-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": engine.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["content"]},
                    "finish_reason": "stop",
                }
            ],
            "usage": result["usage"],
            "onb_telemetry": result["telemetry"],
        }

    return app


def serve_bundle(
    *,
    bundle: str | Path,
    host_model: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "cpu",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    use_chat_template: bool = True,
    upstream_url: Optional[str] = None,
    upstream_api_key_env: str = "OPENAI_API_KEY",
    upstream_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    """Load the bundle and serve it with uvicorn."""
    import warnings

    import uvicorn

    effective_key = api_key if api_key is not None else os.environ.get("ONB_SERVE_API_KEY")
    try:
        from .serve_runtime import is_loopback_host
    except Exception:
        is_loopback_host = lambda h: str(h) in ("127.0.0.1", "localhost", "::1")

    if not is_loopback_host(host) and not effective_key:
        msg = (
            f"SECURITY WARNING: binding onb serve to non-loopback host {host!r} "
            "without bearer auth. Put it behind an authenticated TLS reverse proxy "
            "or set --api-key / ONB_SERVE_API_KEY."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(msg, flush=True)
    engine = load_engine(
        bundle=bundle,
        host_model=host_model,
        device=device,
        output_dir=output_dir,
        use_chat_template=use_chat_template,
        upstream_url=upstream_url,
        upstream_api_key_env=upstream_api_key_env,
        upstream_model=upstream_model,
    )
    app = create_app(engine, api_key=effective_key)
    print(f"ONB CAD server listening on http://{host}:{port} "
          f"(host_model={engine.host_model}, bundle={engine.bundle}, "
          f"auth={'on' if effective_key else 'off'})")
    uvicorn.run(app, host=host, port=int(port))
