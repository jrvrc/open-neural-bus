"""Persistent local ONB serving runtime (``onb serve``, v0.9.0).

Loads a frozen host once, batched prefill sensors, bundle SQLite pools and
pre-compiled ``xgrammar`` (or outlines/builtin fallback) constrained-JSON
grammars at cartridge load time.  Exposes a clean Python API plus lightweight
HTTP/JSON endpoints (also an OpenAI-compatible ``/v1/chat/completions`` smoke
route) with clean shutdown.

The runtime is designed to be dependency-light: FastAPI/uvicorn are imported
only when the HTTP app is created, ``xgrammar`` is optional and lazily used by
:class:`onb.backends.ConstrainedJSONBackend`, and signed-permission checks are
enforced through :class:`onb.permissions.PermissionGate` before any tool,
SQLite write or active cartridge/backend executes.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import sqlite3
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .backends import (
    CONSTRAINED_JSON,
    NATIVE,
    ConstrainedJSONBackend,
    BackendPolicyViolation,
    resolve_turn_backend,
)
from .cartridge_yaml import CartridgeSpec, load_cartridge_yaml
from .permissions import (
    PermissionDenied,
    PermissionGate,
    parse_revoked_keys,
    parse_trusted_keys,
)
from .injection import sanitize_untrusted_data
from .trace import STAGE_KEYS, TraceRecorder




@dataclass
class _BuiltinControllerPlan:
    mode: str
    phases: list[Any]
    backend: str = NATIVE
    backend_requested: str = NATIVE
    backend_downgraded: bool = False
    backend_reason: Optional[str] = None
    lora_adapter: Optional[str] = None
    allow_db: bool = False


class _BuiltinBusController:
    """Dependency-free deterministic priority controller fallback for pip installs."""

    PRIORITY = ("security", "verification", "executive")

    def __init__(self, backend: str = NATIVE) -> None:
        self.requested_backend = str(backend)

    def _finish(self, plan: _BuiltinControllerPlan, requested: Optional[str] = None) -> _BuiltinControllerPlan:
        decision = resolve_turn_backend(
            self.requested_backend if requested is None else requested,
            plan_mode=plan.mode,
        )
        plan.backend = decision.backend
        plan.backend_requested = decision.requested
        plan.backend_downgraded = decision.downgraded
        plan.backend_reason = decision.reason
        return plan

    def plan(
        self,
        active_behaviors: Any,
        policy_flag: str,
        ops_intent: str,
        *,
        backend: Optional[str] = None,
        lora_adapter: Optional[str] = None,
    ) -> _BuiltinControllerPlan:
        behaviors = set(active_behaviors or ())
        if ({"security", "compliance_pii"} & behaviors) or str(policy_flag) != "CLEAN":
            return self._finish(_BuiltinControllerPlan(mode="SECURITY_OVERRIDE", phases=[("security", 32)]), backend)
        if {"verification", "executive"}.issubset(behaviors):
            return self._finish(_BuiltinControllerPlan(mode="PHASE_SCHEDULE", phases=[("verification", 32), ("executive", 48)]), backend)
        ordered = [name for name in self.PRIORITY if name in behaviors]
        if ordered:
            return self._finish(_BuiltinControllerPlan(mode="SINGLE_WRITER", phases=[(ordered[0], 96)]), backend)
        if str(ops_intent) != "NONE":
            return self._finish(_BuiltinControllerPlan(mode="SYMBOLIC_DB", phases=[(None, 64)], allow_db=True), backend)
        return self._finish(_BuiltinControllerPlan(mode="IDLE_PASSTHROUGH", phases=[(None, 96)]), backend)


def _default_controller(backend: str = NATIVE) -> Any:
    try:
        from examples.deterministic_controller_demo import DeterministicBusController

        return DeterministicBusController(backend=backend)
    except Exception:
        return _BuiltinBusController(backend=backend)


@dataclass
class LoadedBundle:
    bundle_id: str
    root: Path
    spec: Optional[CartridgeSpec]
    gate: PermissionGate
    sensors: dict[str, Any] = field(default_factory=dict)
    sqlite_path: Optional[Path] = None
    sqlite_connection: Optional[sqlite3.Connection] = None
    writer_ids: tuple[str, ...] = ()


class ONBServeRuntime:
    """Persistent local runtime for one or more mounted ONB bundles."""

    def __init__(
        self,
        *,
        bundles: Mapping[str, LoadedBundle],
        tokenizer: Any = None,
        model: Any = None,
        profile: Any = None,
        runtime: Any = None,
        device: str = "cpu",
        use_chat_template: bool = True,
        constrained_backend: Optional[ConstrainedJSONBackend] = None,
        schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
        trace: Optional[TraceRecorder] = None,
        sensor_scorer: Optional[Callable[[str], Mapping[str, Any]]] = None,
        decoder: Optional[Callable[[Any, str], tuple[str, int]]] = None,
        controller: Optional[Any] = None,
        early_exit_probes: Optional[Mapping[int, Sequence[Callable[[Any], Any]]]] = None,
        early_exit_tail_offset: int = 0,
        api_key: Optional[str] = None,
        max_body_bytes: int = 1_048_576,
        rate_limit_per_min: int = 0,
    ) -> None:
        self.bundles = dict(bundles)
        self.tokenizer = tokenizer
        self.model = model
        self.profile = profile
        self.runtime = runtime
        self.device = str(device)
        self.use_chat_template = bool(use_chat_template)
        self.trace = trace or TraceRecorder()
        self.sensor_scorer = sensor_scorer
        self.decoder = decoder
        self.early_exit_probes = {
            int(k): list(v) for k, v in (early_exit_probes or {}).items()
        }
        self.early_exit_tail_offset = int(early_exit_tail_offset)
        self.api_key = api_key
        self.max_body_bytes = int(max_body_bytes)
        self.rate_limit_per_min = int(rate_limit_per_min)
        self.last_early_exit: Any = None
        self.bundles_by_id = {s.bundle_id: s for s in self.bundles.values()}
        self.default_bundle_id = next(iter(self.bundles), None)
        self.schemas: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (schemas or {}).items()
        }
        self.constrained_backend = constrained_backend
        if self.constrained_backend is None and tokenizer is not None:
            self.constrained_backend = ConstrainedJSONBackend(
                tokenizer=tokenizer,
                base_schema=next(iter(self.schemas.values()), None),
            )
        if controller is None:
            controller = _default_controller(
                CONSTRAINED_JSON if self.constrained_backend else NATIVE
            )
        self.controller = controller
        self.grammar_precompile: dict[str, Any] = {}
        self.max_new_tokens = 96
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self._closed = False

    def session_history(self, session_id: str = "default") -> list[dict[str, Any]]:
        return list(self.sessions.get(str(session_id), []))

    def reset_session(self, session_id: str = "default") -> dict[str, Any]:
        removed = len(self.sessions.pop(str(session_id), []))
        return {"session_id": str(session_id), "cleared_turns": removed}

    # ------------------------------------------------------------------ load
    @classmethod
    def from_bundles(
        cls,
        bundle_dirs: Sequence[str | Path],
        *,
        spec_paths: Optional[Mapping[str, str | Path]] = None,
        host_model: Optional[str] = None,
        device: str = "cpu",
        use_chat_template: bool = True,
        allow_unsigned: bool = False,
        trusted_public_keys: Optional[str | Sequence[str]] = None,
        revoked_public_keys: Optional[str | Sequence[str]] = None,
        schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
        schema_dir: Optional[str | Path] = None,
        trace_path: Optional[str | Path] = None,
        load_host: bool = True,
        dtype: Any = None,
    ) -> "ONBServeRuntime":
        import torch

        from .sensors import BatchedSpanSensorBank

        trusted = (
            [trusted_public_keys]
            if isinstance(trusted_public_keys, str)
            else trusted_public_keys
        )
        trusted = parse_trusted_keys(",".join(trusted)) if trusted else None
        revoked = (
            [revoked_public_keys]
            if isinstance(revoked_public_keys, str)
            else revoked_public_keys
        )
        revoked = parse_revoked_keys(",".join(revoked)) if revoked else None
        loaded: dict[str, LoadedBundle] = {}
        profile_path: Optional[Path] = None
        tokenizer = None
        model = None
        runtime = None
        all_sensor_entries: dict[str, Any] = {}
        schema_map: dict[str, dict[str, Any]] = dict(schemas or {})
        for raw_dir in bundle_dirs:
            root = Path(raw_dir).resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"bundle directory not found: {root}")
            spec_path = None
            if spec_paths:
                # Match by directory name / bundle id.
                spec_path = spec_paths.get(root.name)
                for key, cand in spec_paths.items():
                    if (Path(cand).resolve().parent == root) or (root.name in str(key)):
                        spec_path = cand
                        break
            if spec_path is None and (root / "cartridge.yaml").is_file():
                spec_path = root / "cartridge.yaml"
            spec = load_cartridge_yaml(spec_path) if spec_path is not None else None
            if spec is not None:
                gate = PermissionGate(
                    spec,
                    allow_unsigned=allow_unsigned,
                    trusted_public_keys=trusted,
                    revoked_public_keys=revoked,
                    bundle_root=root,
                )
                bundle_id = spec.bundle_id
            else:
                if not allow_unsigned:
                    raise PermissionDenied(
                        f"{root}: no signed cartridge.yaml manifest found; "
                        "pass allow_unsigned=True / --allow-unsigned for development"
                    )
                gate = PermissionGate(
                    {"permissions": {"sqlite_read": True, "max_steps": 8}},
                    allow_unsigned=True,
                    bundle_root=root,
                )
                bundle_id = root.name
            sensor_dir = root / "sensors" if (root / "sensors").is_dir() else root
            sensors: dict[str, Any] = {}
            for sensor_file in sorted(sensor_dir.glob("*.pt")):
                if sensor_file.name == "host_profile.pt":
                    continue
                try:
                    from examples.cad_copilot.build_student import SpanSensorBuild

                    sensors[sensor_file.stem] = SpanSensorBuild.load(sensor_file)
                except Exception:
                    try:
                        sensors[sensor_file.stem] = torch.load(
                            sensor_file, map_location="cpu", weights_only=False
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        raise RuntimeError(f"failed to load sensor {sensor_file}: {exc}") from exc
            all_sensor_entries.update(sensors)
            if profile_path is None:
                cand_profile = root / "host_profile.pt"
                if cand_profile.is_file():
                    profile_path = cand_profile
            sqlite_path = None
            if spec is not None and spec.storage.get("db"):
                cand = root / str(spec.storage["db"])
                if cand.is_file():
                    sqlite_path = cand
            sqlite_conn = None
            if sqlite_path is not None:
                sqlite_conn = sqlite3.connect(str(sqlite_path), check_same_thread=False)
                sqlite_conn.row_factory = sqlite3.Row
            # Discover optional constrained JSON schema files in the bundle.
            if not schema_map:
                for name in ("json_schema.json", "schema.json", "constrained_schema.json"):
                    p = root / name
                    if p.is_file():
                        schema_map[bundle_id] = json.loads(p.read_text(encoding="utf-8"))
            writer_ids = tuple(w.module_id for w in spec.writers) if spec else ()
            loaded[bundle_id] = LoadedBundle(
                bundle_id=bundle_id,
                root=root,
                spec=spec,
                gate=gate,
                sensors=sensors,
                sqlite_path=sqlite_path,
                sqlite_connection=sqlite_conn,
                writer_ids=writer_ids,
            )
        if schema_dir is not None:
            sdir = Path(schema_dir)
            if sdir.is_dir():
                for p in sorted(sdir.glob("*.json")):
                    schema_map[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            elif sdir.is_file():
                schema_map[sdir.stem] = json.loads(sdir.read_text(encoding="utf-8"))
        profile = None
        if profile_path is not None:
            profile = torch.load(profile_path, map_location="cpu", weights_only=False)
        if load_host:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from .chat import make_prompt_formatter
            from .host import ONBRuntime

            model_name = host_model or getattr(profile, "model_name", None)
            if not model_name:
                raise ValueError("host model is required (bundle/profile has no model_name)")
            if dtype is None:
                dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=dtype, low_cpu_mem_usage=True
            ).to(device)
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            if profile is not None:
                runtime = ONBRuntime(
                    model,
                    tokenizer,
                    profile.to(device) if hasattr(profile, "to") else profile,
                    device=device,
                    prompt_formatter=make_prompt_formatter(
                        tokenizer, use_chat_template=use_chat_template
                    ),
                )
                runtime.mode = "off"
        inst = cls(
            bundles=loaded,
            tokenizer=tokenizer,
            model=model,
            profile=profile,
            runtime=runtime,
            device=device,
            use_chat_template=use_chat_template,
            schemas=schema_map or None,
            trace=TraceRecorder(path=trace_path) if trace_path else TraceRecorder(),
        )
        # Build a batched sensor bank for metadata/parity even when sensors are
        # scored individually on host hidden states.
        try:
            inst.sensor_bank = BatchedSpanSensorBank(all_sensor_entries) if all_sensor_entries else None
        except Exception:
            inst.sensor_bank = None
        inst.precompile_grammars()
        return inst

    # ---------------------------------------------------------- grammars/API
    def precompile_grammars(self) -> dict[str, Any]:
        """Pre-compile all known constrained-JSON schemas at load time."""
        if self.constrained_backend is None:
            self.grammar_precompile = {"precompiled": False, "reason": "no constrained backend/tokenizer"}
            return self.grammar_precompile
        results: dict[str, Any] = {}
        total_ms = 0.0
        for name, schema in self.schemas.items():
            info = self.constrained_backend.precompile(
                route_tag="SINGLE_WRITER", schema=schema
            )
            results[name] = info
            total_ms += float(info.get("total_ms", 0.0))
        if not results:
            info = self.constrained_backend.precompile(route_tag="SINGLE_WRITER")
            results["default"] = info
            total_ms += float(info.get("total_ms", 0.0))
        self.grammar_precompile = {
            "precompiled": True,
            "providers": {
                name: {
                    k: info.get(k)
                    for k in ("provider", "ok", "cached", "compile_ms", "precompile_ms", "total_ms", "schema_hash", "provider_fallback")
                }
                for name, info in results.items()
            },
            "total_ms": total_ms,
        }
        return self.grammar_precompile

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if not self._closed else "closed",
            "host_model": str(getattr(self.profile, "model_name", None) or getattr(self.model, "name_or_path", "")),
            "device": self.device,
            "cartridges": sorted(self.bundles),
            "sensor_count": sum(len(b.sensors) for b in self.bundles.values()),
            "grammar_precompile": self.grammar_precompile,
            "trace_events": len(self.trace.records),
            "version": "1.2.1",
            "auth_required": bool(self.api_key),
            "early_exit_enabled": bool(self.early_exit_probes),
        }

    def loaded_cartridges(self) -> list[dict[str, Any]]:
        rows = []
        for bundle in self.bundles.values():
            rows.append({
                "bundle_id": bundle.bundle_id,
                "root": str(bundle.root),
                "sensors": sorted(bundle.sensors),
                "writers": list(bundle.writer_ids),
                "sqlite": str(bundle.sqlite_path) if bundle.sqlite_path else None,
                "signed": bool(bundle.gate.signed),
                "permissions": dict(bundle.gate.permissions),
            })
        return rows

    def _score_sensors(self, prompt: str, bundle: Optional[LoadedBundle]) -> tuple[dict[str, Any], int]:
        self.last_early_exit = None
        if self.sensor_scorer is not None:
            scores = dict(self.sensor_scorer(prompt))
            ids = list(range(max(1, len(prompt.split()))))
            return scores, len(ids)
        if self.runtime is None or self.model is None or self.tokenizer is None:
            return {}, 0
        import torch

        from .chat import render_chat_prompt

        rendered = render_chat_prompt(
            self.tokenizer, prompt, use_chat_template=self.use_chat_template
        )
        enc = self.tokenizer(rendered, add_special_tokens=False)
        ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids_t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        profile = self.runtime.profile
        slot = profile.slots.get(0) if hasattr(profile, "slots") else None
        layer = int(getattr(slot, "layer_idx", getattr(profile, "read_layer", 16)))
        if self.early_exit_probes:
            from .early_exit import run_prefill_early_exit

            probes = {int(k): list(v) for k, v in self.early_exit_probes.items()}
            result = run_prefill_early_exit(
                self.model,
                ids_t,
                probes=probes,
                capture_layers=[layer],
                tail_offset=self.early_exit_tail_offset,
            )
            self.last_early_exit = result
            if result.early_exit:
                scores: dict[str, Any] = {}
                for name, row in result.probe_scores.items():
                    if isinstance(row, Mapping):
                        scores[name] = {
                            "fired": bool(row.get("fired", False)),
                            "score": float(row.get("score", 0.0)),
                            "label": str(row.get("label", "SECURITY_OVERRIDE")),
                        }
                return scores, len(ids)
            if result.hidden_states and layer in result.hidden_states:
                hidden = result.hidden_states[layer]
                bus = self.runtime.encode_bus(hidden, 0)
                bus_cpu = bus.detach().float().cpu()
            else:
                # Fallback: layer capture missed (e.g. probe fired before read layer);
                # complete the forward for sensor scoring when no early exit occurred.
                with torch.inference_mode():
                    out = self.model(input_ids=ids_t, output_hidden_states=True)
                    bus = self.runtime.encode_bus_at_layer(out.hidden_states, layer, 0)
                    bus_cpu = bus.detach().float().cpu()
        else:
            with torch.inference_mode():
                out = self.model(input_ids=ids_t, output_hidden_states=True)
                bus = self.runtime.encode_bus_at_layer(out.hidden_states, layer, 0)
                bus_cpu = bus.detach().float().cpu()
        scores = {}
        sensors = bundle.sensors if bundle is not None and bundle.sensors else {}
        if not sensors:
            for b in self.bundles.values():
                sensors.update(b.sensors)
        for name, sensor in sensors.items():
            try:
                result = sensor.read(bus_cpu, [])
                scores[name] = {
                    "fired": bool(result.get("fired")),
                    "score": float(result.get("score", 0.0)),
                    "label": str(result.get("label", "")),
                }
            except Exception:
                continue
        return scores, len(ids)

    def _decode_constrained(
        self,
        prompt: str,
        *,
        schema: Mapping[str, Any],
        max_new_tokens: int = 96,
    ) -> tuple[str, int]:
        if self.decoder is not None:
            return self.decoder(schema, prompt)
        if self.model is None or self.tokenizer is None:
            return json.dumps({"prompt": prompt[:64]}), 0
        import torch

        from .chat import render_chat_prompt
        from .backends import validate_json_text, with_routed_suffix

        backend = self.constrained_backend
        assert backend is not None
        rendered = render_chat_prompt(
            self.tokenizer, prompt, use_chat_template=self.use_chat_template
        )
        enc = self.tokenizer(rendered, add_special_tokens=False)
        input_ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
        backend.activate(route_tag="SINGLE_WRITER", schema=with_routed_suffix(schema, route_tag="SINGLE_WRITER"))
        generated: list[int] = []
        past = None
        next_ids = ids
        with torch.inference_mode():
            for _ in range(int(max_new_tokens)):
                kwargs: dict[str, Any] = {"input_ids": next_ids, "use_cache": True}
                if past is not None:
                    kwargs["past_key_values"] = past
                out = self.model(**kwargs)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                masked = backend.mask_logits(logits, prefix_ids=generated)
                token = int(masked.argmax(dim=-1).item())
                if token == self.tokenizer.eos_token_id:
                    break
                generated.append(token)
                backend.accept_token(token)
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                if validate_json_text(text, backend.schema or schema):
                    break
                next_ids = torch.tensor([[token]], dtype=torch.long, device=self.device)
        backend.deactivate()
        return self.tokenizer.decode(generated, skip_special_tokens=True), len(generated)

    def _run_tool(
        self,
        bundle: Optional[LoadedBundle],
        *,
        tool_name: Optional[str],
        operation: Optional[str],
        target: Optional[str],
        tool_callable: Optional[Callable[..., Any]],
        step_index: int,
    ) -> dict[str, Any]:
        if not tool_name and tool_callable is None:
            return {"executed": False, "name": None, "result": None}
        if bundle is None:
            raise PermissionDenied("no bundle/gate available for tool execution")
        op = operation or "tool"
        check = bundle.gate.check(op, target=target, step_index=step_index)
        result = None
        if tool_callable is not None:
            try:
                result = tool_callable()
            except Exception as exc:
                result = {"error": str(exc)}
        injection = None
        if isinstance(result, str):
            injection = sanitize_untrusted_data(result, source="tool_return")
            if injection["injection_detected"]:
                raise PermissionDenied(
                    "indirect prompt injection detected in tool return: "
                    + ", ".join(injection["patterns"])
                )
            result = injection["framed"]
        elif isinstance(result, Mapping):
            for value in result.values():
                if isinstance(value, str):
                    scan = sanitize_untrusted_data(value, source="tool_return")
                    if scan["injection_detected"]:
                        raise PermissionDenied(
                            "indirect prompt injection detected in tool return: "
                            + ", ".join(scan["patterns"])
                        )
        return {
            "executed": True,
            "name": tool_name or getattr(tool_callable, "__name__", "tool"),
            "operation": op,
            "target": target,
            "permission": check,
            "result": result,
            "untrusted_framed": bool(injection),
        }

    def infer(
        self,
        prompt: str,
        *,
        bundle_id: Optional[str] = None,
        session_id: str = "default",
        use_history: bool = False,
        backend: str = NATIVE,
        schema_name: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
        policy_flag: str = "CLEAN",
        sqlite_rule_hit: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_operation: Optional[str] = None,
        tool_target: Optional[str] = None,
        tool_callable: Optional[Callable[..., Any]] = None,
        step_index: int = 0,
        max_new_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("ONBServeRuntime is closed")
        turn_id = uuid.uuid4().hex
        session_key = str(session_id)
        history = self.sessions.get(session_key, [])
        effective_prompt = prompt
        if use_history and history:
            context = [
                f"user: {item.get('prompt', '')}\nassistant: {item.get('output', '')}"
                for item in history[-6:]
            ]
            effective_prompt = "\n".join(context + [f"user: {prompt}"])
        bundle = (
            self.bundles_by_id.get(bundle_id)
            if bundle_id is not None
            else (self.bundles.get(self.default_bundle_id) if self.default_bundle_id else None)
        )
        active_schema = None
        if schema is not None:
            active_schema = dict(schema)
        elif schema_name and schema_name in self.schemas:
            active_schema = dict(self.schemas[schema_name])
        elif self.schemas and str(backend) == CONSTRAINED_JSON:
            active_schema = dict(next(iter(self.schemas.values())))

        latencies = {k: 0.0 for k in STAGE_KEYS}
        # --- prefill + sensor scoring --------------------------------------
        t0 = time.perf_counter()
        scores, prompt_tokens = self._score_sensors(effective_prompt, bundle)
        t_prefill = time.perf_counter()
        latencies["prefill"] = 0.0
        latencies["sensors"] = (t_prefill - t0) * 1000.0
        fired = [name for name, row in scores.items() if bool((row or {}).get("fired"))]
        early_exit_fired = bool(self.last_early_exit and getattr(self.last_early_exit, "early_exit", False))
        active_behaviors: set[str] = set()
        if any(str(name).endswith("_safety") for name in fired) or early_exit_fired:
            active_behaviors.add("security")
        if fired and not active_behaviors:
            active_behaviors.add("executive")
        if policy_flag != "CLEAN":
            active_behaviors.add("security")

        # --- arbitration + permission gate --------------------------------
        t1 = time.perf_counter()
        # Generic controller only knows security/executive/verification names;
        # call it with a minimal compatible behavior set.
        ctrl_behaviors = set()
        if "security" in active_behaviors:
            ctrl_behaviors.add("security")
        elif "executive" in active_behaviors:
            ctrl_behaviors.add("executive")
        try:
            plan = self.controller.plan(
                ctrl_behaviors,
                policy_flag,
                "NONE",
                backend=backend if active_schema and backend == CONSTRAINED_JSON else NATIVE,
            )
        except Exception:
            plan = _BuiltinBusController().plan(ctrl_behaviors, policy_flag, "NONE")
        permission_check: Optional[dict[str, Any]] = None
        tool_info: dict[str, Any] = {"executed": False, "name": None, "result": None}
        blocked = False
        blocked_reason = None
        security_override = plan.mode == "SECURITY_OVERRIDE"
        if not security_override and bundle is not None and (tool_name or tool_callable is not None):
            try:
                tool_info = self._run_tool(
                    bundle,
                    tool_name=tool_name,
                    operation=tool_operation,
                    target=tool_target,
                    tool_callable=tool_callable,
                    step_index=step_index,
                )
                permission_check = tool_info.get("permission")
            except PermissionDenied as exc:
                blocked = True
                blocked_reason = f"permission_denied: {exc}"
                permission_check = {
                    "allowed": False,
                    "operation": tool_operation or "tool",
                    "target": tool_target,
                    "reason": str(exc),
                }
                tool_info = {
                    "executed": False,
                    "name": tool_name,
                    "blocked": True,
                    "reason": str(exc),
                }
        elif bundle is not None:
            # Still report the manifest signature check on every turn.
            permission_check = {
                "allowed": True,
                "operation": "cartridge_check",
                "signed": bool(bundle.gate.signed),
                "reason": bundle.gate.verification.get("reason", "ok"),
            }
        latencies["arbitration"] = (time.perf_counter() - t1) * 1000.0

        # --- backend/decode ------------------------------------------------
        output = ""
        generated_tokens = 0
        selected_backend = plan.backend
        t2 = time.perf_counter()
        if security_override:
            output = "Refused: SECURITY_OVERRIDE blocks this request."
            backend_downgraded = True
            # Ensure constrained backend is not active on blocked turns.
            if self.constrained_backend is not None and self.constrained_backend.active:
                self.constrained_backend.deactivate()
        elif blocked:
            output = f"Blocked: {blocked_reason}"
        elif selected_backend == CONSTRAINED_JSON and active_schema is not None:
            text, generated_tokens = self._decode_constrained(
                effective_prompt,
                schema=active_schema,
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
            )
            output = text
            latencies["decode"] = (time.perf_counter() - t2) * 1000.0
            latencies["backend"] = latencies["decode"]
        else:
            if self.decoder is not None and active_schema is None:
                # Generic decoder hook gets (plan, prompt).
                output, generated_tokens = self.decoder(plan, effective_prompt)
            else:
                output = f"ONB[{plan.mode}]"
            latencies["decode"] = (time.perf_counter() - t2) * 1000.0
            latencies["backend"] = latencies["decode"]
        latencies["tool"] = float(
            (tool_info.get("elapsed_ms") if isinstance(tool_info, Mapping) else 0.0) or 0.0
        )

        route = {
            "level1": None,
            "level2": bundle.bundle_id if bundle is not None else None,
            "mode": plan.mode,
            "fired_sensors": fired,
        }
        session_turn_index = len(history)
        session_history_turns = len(history)
        self.sessions.setdefault(session_key, []).append({
            "turn_id": turn_id,
            "prompt": prompt,
            "output": output,
            "mode": plan.mode,
            "backend": selected_backend if not security_override else NATIVE,
            "blocked": bool(security_override or blocked),
        })
        record = self.trace.record_turn(
            turn_id=turn_id,
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            probe_scores=scores,
            route=route,
            security_override=security_override,
            sqlite_rule_hit=sqlite_rule_hit,
            permission_check=permission_check,
            backend_selected=selected_backend if not security_override else NATIVE,
            tool_executed=tool_info if tool_info.get("executed") else None,
            latencies_ms=latencies,
            payload=prompt,
        )
        return {
            "turn_id": turn_id,
            "session_id": session_key,
            "session_turn_index": session_turn_index,
            "session_history_turns": session_history_turns,
            "output": output,
            "mode": plan.mode,
            "backend": selected_backend if not security_override else NATIVE,
            "backend_requested": plan.backend_requested,
            "backend_downgraded": bool(getattr(plan, "backend_downgraded", False)) or security_override,
            "blocked": bool(security_override or blocked),
            "security_override": bool(security_override),
            "permission_check": permission_check,
            "tool": tool_info if tool_info.get("executed") else None,
            "scores": scores,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "early_exit": (
                self.last_early_exit.to_dict()
                if self.last_early_exit is not None and hasattr(self.last_early_exit, "to_dict")
                else None
            ),
            "latencies_ms": latencies,
            "route": route,
            "trace": record,
        }

    # ----------------------------------------------------------- SQLite APIs
    def sqlite_tables(self, bundle_id: str, *, limit: int = 200) -> dict[str, Any]:
        bundle = self.bundles_by_id.get(bundle_id)
        if bundle is None or bundle.sqlite_connection is None:
            raise KeyError(f"bundle {bundle_id!r} has no open SQLite storage")
        bundle.gate.check("sqlite_read")
        conn = bundle.sqlite_connection
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            ).fetchall()
        }
        out: dict[str, Any] = {"bundle_id": bundle_id, "tables": {}}
        for table in sorted(tables):
            if table.startswith("sqlite_"):
                continue
            try:
                rows = conn.execute(f'SELECT * FROM "{table}" LIMIT ?', (int(limit),)).fetchall()
                out["tables"][table] = [dict(r) for r in rows]
            except Exception:
                continue
        return out

    def reload_sqlite(self, bundle_id: str) -> dict[str, Any]:
        bundle = self.bundles_by_id.get(bundle_id)
        if bundle is None or bundle.sqlite_path is None:
            raise KeyError(f"bundle {bundle_id!r} has no SQLite storage path")
        bundle.gate.check("tool", step_index=0)
        if bundle.sqlite_connection is not None:
            try:
                bundle.sqlite_connection.close()
            except Exception:
                pass
        conn = sqlite3.connect(str(bundle.sqlite_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        bundle.sqlite_connection = conn
        return {"bundle_id": bundle_id, "reloaded": True, "path": str(bundle.sqlite_path)}

    def trace_dump(self, limit: Optional[int] = None) -> dict[str, Any]:
        rows = self.trace.read_all()
        if limit is not None:
            rows = rows[-int(limit):]
        return {"count": len(rows), "events": rows}

    def close(self) -> None:
        if self._closed:
            return
        for bundle in self.bundles.values():
            if bundle.sqlite_connection is not None:
                try:
                    bundle.sqlite_connection.close()
                except Exception:
                    pass
                bundle.sqlite_connection = None
        if self.runtime is not None and hasattr(self.runtime, "detach"):
            try:
                self.runtime.detach()
            except Exception:
                pass
        self.trace.close()
        self._closed = True


class _ServeHardeningMiddleware:
    """Fail-closed bearer auth, request-body size limit and per-client rate limit."""

    def __init__(
        self,
        app: Any,
        *,
        api_key: Optional[str],
        public_paths: Sequence[str],
        max_body_bytes: int,
        rate_limit_per_min: int,
    ) -> None:
        self.app = app
        self.api_key = api_key
        self.public_paths = tuple(public_paths)
        self.max_body_bytes = int(max_body_bytes)
        self.rate_limit_per_min = int(rate_limit_per_min)
        self._hits: dict[str, deque[float]] = {}

    @staticmethod
    async def _reject(send: Any, status: int, detail: str, extra: Optional[dict[str, Any]] = None) -> None:
        body = json.dumps({"detail": detail, **(extra or {})}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    def _authorized(self, headers: Mapping[bytes, bytes]) -> bool:
        if not self.api_key:
            return True
        supplied: Optional[str] = None
        auth = headers.get(b"authorization")
        if auth:
            text = auth.decode("latin-1", errors="ignore").strip()
            if text.lower().startswith("bearer "):
                supplied = text[7:].strip()
        if supplied is None:
            key_hdr = headers.get(b"x-api-key")
            if key_hdr:
                supplied = key_hdr.decode("latin-1", errors="ignore").strip()
        if not supplied:
            return False
        try:
            return hmac.compare_digest(str(supplied), str(self.api_key))
        except Exception:
            return False

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        headers = {bytes(k).lower(): v for k, v in (scope.get("headers") or [])}
        if self.api_key and path not in self.public_paths:
            if not self._authorized(headers):
                await self._reject(send, 401, "authentication required (fail closed)")
                return
        client = scope.get("client") or ("unknown", 0)
        ip = str(client[0] if isinstance(client, (tuple, list)) else client)
        if self.rate_limit_per_min > 0:
            now = time.monotonic()
            window = self._hits.setdefault(ip, deque())
            while window and now - window[0] > 60.0:
                window.popleft()
            if len(window) >= self.rate_limit_per_min:
                retry = max(0.0, 60.0 - (now - window[0]))
                await self._reject(
                    send, 429, "rate limit exceeded",
                    {"retry_after_seconds": round(retry, 3)},
                )
                return
            window.append(now)
        if self.max_body_bytes > 0:
            cl = headers.get(b"content-length")
            if cl:
                try:
                    if int(cl.decode("ascii")) > self.max_body_bytes:
                        await self._reject(
                            send, 413, f"request body exceeds {self.max_body_bytes} bytes"
                        )
                        return
                except ValueError:
                    pass
            received = 0
            exceeded = {"flag": False}

            async def _limited_receive() -> Any:
                nonlocal received
                message = await receive()
                if message.get("type") == "http.request":
                    body = message.get("body", b"") or b""
                    received += len(body)
                    if received > self.max_body_bytes:
                        exceeded["flag"] = True
                return message

            if exceeded["flag"]:
                await self._reject(send, 413, f"request body exceeds {self.max_body_bytes} bytes")
                return
            # Stream through, enforcing size on each chunk.
            sent_start = {"started": False}

            async def _guarded_send(message: Any) -> None:
                if message.get("type") == "http.response.start":
                    sent_start["started"] = True
                await send(message)

            # Read the body ourselves so we can fail closed with 413 before routing.
            chunks: list[bytes] = []
            more_body = True
            while more_body:
                message = await receive()
                if message.get("type") == "http.disconnect":
                    return
                body = message.get("body", b"") or b""
                received += len(body)
                if received > self.max_body_bytes:
                    await self._reject(
                        send, 413, f"request body exceeds {self.max_body_bytes} bytes"
                    )
                    return
                chunks.append(body)
                more_body = bool(message.get("more_body", False))
            full_body = b"".join(chunks)
            delivered = {"done": False}

            async def _replay_receive() -> Any:
                if not delivered["done"]:
                    delivered["done"] = True
                    return {"type": "http.request", "body": full_body, "more_body": False}
                return {"type": "http.disconnect"}

            await self.app(scope, _replay_receive, _guarded_send)
            return
        await self.app(scope, receive, send)


def create_app(
    runtime: ONBServeRuntime,
    *,
    api_key: Optional[str] = None,
    max_body_bytes: Optional[int] = None,
    rate_limit_per_min: Optional[int] = None,
    public_paths: Sequence[str] = ("/health",),
):
    """Create a lightweight FastAPI app exposing runtime endpoints.

    Auth is opt-in via ``api_key`` (or ``ONB_SERVE_API_KEY``): when configured,
    every endpoint except ``/health`` requires ``Authorization: Bearer <key>``
    or ``X-API-Key: <key>`` compared in constant time and fails closed.
    """
    try:
        from fastapi import FastAPI, HTTPException
    except Exception as exc:  # pragma: no cover - optional serve extra
        raise RuntimeError(
            "FastAPI is required for onb serve HTTP endpoints; "
            "install 'open-neural-bus[serve]'"
        ) from exc

    effective_key = api_key if api_key is not None else (
        os.environ.get("ONB_SERVE_API_KEY") or runtime.api_key
    )
    effective_max = (
        int(max_body_bytes) if max_body_bytes is not None else int(runtime.max_body_bytes)
    )
    effective_rate = (
        int(rate_limit_per_min)
        if rate_limit_per_min is not None
        else int(runtime.rate_limit_per_min)
    )
    app = FastAPI(title="Open Neural Bus", version="1.2.1")
    app.state.runtime = runtime
    app.state.auth_required = bool(effective_key)
    app.add_middleware(
        _ServeHardeningMiddleware,
        api_key=effective_key,
        public_paths=tuple(public_paths),
        max_body_bytes=effective_max,
        rate_limit_per_min=effective_rate,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return runtime.health()

    @app.get("/cartridges")
    def cartridges() -> dict[str, Any]:
        return {"cartridges": runtime.loaded_cartridges()}

    @app.get("/trace")
    def trace(limit: Optional[int] = None) -> dict[str, Any]:
        return runtime.trace_dump(limit=limit)

    @app.get("/sqlite/{bundle_id}/rules")
    def sqlite_rules(bundle_id: str) -> dict[str, Any]:
        try:
            return runtime.sqlite_tables(bundle_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionDenied as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/sqlite/{bundle_id}/reload")
    def sqlite_reload(bundle_id: str) -> dict[str, Any]:
        try:
            return runtime.reload_sqlite(bundle_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionDenied as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "turns": runtime.session_history(session_id)}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        return runtime.reset_session(session_id)

    @app.post("/infer")
    def infer(request: dict[str, Any]) -> dict[str, Any]:
        prompt = str(request.get("prompt", ""))
        try:
            return runtime.infer(
                prompt,
                bundle_id=request.get("bundle_id"),
                session_id=str(request.get("session_id", "default")),
                use_history=bool(request.get("use_history", False)),
                backend=str(request.get("backend", NATIVE)),
                schema_name=request.get("schema_name"),
                schema=request.get("schema"),
                policy_flag=str(request.get("policy_flag", "CLEAN")),
            )
        except PermissionDenied as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    def chat_completions(payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages") or []
        prompt = ""
        for msg in reversed(messages):
            if str(msg.get("role", "")) == "user":
                prompt = str(msg.get("content", ""))
                break
        result = runtime.infer(
            prompt,
            backend=CONSTRAINED_JSON if payload.get("response_format") else NATIVE,
            schema_name=payload.get("schema_name"),
        )
        return {
            "id": f"chatcmpl-onb-{result['turn_id'][:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": runtime.health().get("host_model") or "onb",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["output"]},
                    "finish_reason": "stop",
                }
            ],
            "onb_telemetry": {
                "mode": result["mode"],
                "backend": result["backend"],
                "blocked": result["blocked"],
                "latencies_ms": result["latencies_ms"],
                "permission_check": result["permission_check"],
            },
        }

    return app


def is_loopback_host(host: str) -> bool:
    value = str(host or "").strip().strip("[]").lower()
    if value in ("localhost", "127.0.0.1", "::1", "0:0:0:0:0:0:0:1"):
        return True
    try:
        return bool(ipaddress.ip_address(value).is_loopback)
    except ValueError:
        return False


def serve_runtime(
    runtime: ONBServeRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    api_key: Optional[str] = None,
    max_body_bytes: Optional[int] = None,
    rate_limit_per_min: Optional[int] = None,
) -> None:
    import warnings

    import uvicorn

    effective_key = api_key if api_key is not None else (
        os.environ.get("ONB_SERVE_API_KEY") or runtime.api_key
    )
    if not is_loopback_host(host) and not effective_key:
        msg = (
            f"SECURITY WARNING: binding onb serve to non-loopback host {host!r} "
            "without bearer auth. Put it behind an authenticated TLS reverse "
            "proxy or set --api-key / ONB_SERVE_API_KEY."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(msg, flush=True)
    app = create_app(
        runtime,
        api_key=effective_key,
        max_body_bytes=max_body_bytes,
        rate_limit_per_min=rate_limit_per_min,
    )
    try:
        uvicorn.run(app, host=host, port=int(port))
    finally:
        runtime.close()
