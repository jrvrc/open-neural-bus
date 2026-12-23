"""``logic_intent`` 3-state prefill sensor artifact loader/reader.

The artifact is a standard ONB span-sensor payload (``k_bus=256``, slot 0,
``last_user_token`` contextual pooling, ``read_layer=16``) extended with the
three-state ``t_low`` / ``t_high`` thresholds required by the Logic Copilot
control plane:

* ``score < t_low``          -> ``IDLE``      (bypass cartridge completely)
* ``t_low <= score < t_high`` -> ``UNCERTAIN`` (do not activate)
* ``score >= t_high``        -> ``FIRE``      (activate Constrained JSON -> Z3)

The payload is intentionally compatible with
``examples.cad_copilot.build_student.SpanSensorBuild.load`` so ``onb serve``
can mount and score the bundle without special-casing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from onb.abi import sensor_artifact_envelope
from onb.hardening import three_state
from onb.sensors import contextual_span_pool, is_contextual_span_mode
from onb.slot0 import contrast_span_pool

from .dataset_gen import ACTIVE_LABELS, HOST_FAMILY, BASE_MODEL, LOGIC_ACTIVE, LOGIC_CLOSED

SENSOR_NAME = "logic_intent"
SENSOR_KIND = "prefill_sensor"
SENSOR_FEATURE = "hidden_L16"
READ_LAYER = 16


@dataclass
class LogicIntentSensor:
    name: str
    active_labels: tuple[str, ...]
    closed_label: str
    span_mode: str
    key: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    mu: torch.Tensor
    sd: torch.Tensor
    keys: torch.Tensor
    labels: list[str]
    slot: Any
    threshold: float
    t_low: float
    t_high: float
    calibration: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    contextual_tail_offset: int = 0
    contextual_k: int = 1
    sensor_slot_index: int = 0
    read_layer: Optional[int] = READ_LAYER
    gate_center: Optional[torch.Tensor] = None
    gate_mode: str = "cosine"
    feature: str = SENSOR_FEATURE
    read_layers: tuple[int, ...] = (READ_LAYER,)
    host_model: str = BASE_MODEL
    offline_surrogate: bool = True

    def pool(self, tokens: torch.Tensor, token_indices: Sequence[int] = ()) -> torch.Tensor:
        h = tokens.float()
        if h.dim() == 3:
            h = h.squeeze(0)
        if h.dim() == 1:
            h = h.unsqueeze(0)
        if is_contextual_span_mode(self.span_mode):
            return contextual_span_pool(
                h, self.key, self.span_mode,
                tail_offset=self.contextual_tail_offset,
                k=self.contextual_k,
            )
        if not token_indices:
            return torch.zeros(self.weight.shape[1], dtype=torch.float32)
        return contrast_span_pool(h[list(token_indices)], self.key, self.span_mode).float()

    def score(self, tokens: torch.Tensor, token_indices: Sequence[int] = ()) -> float:
        if not is_contextual_span_mode(self.span_mode) and not token_indices:
            return 0.0
        pooled = self.pool(tokens, token_indices).float()
        if self.gate_mode == "linear":
            w = self.weight.float().to(pooled.device).reshape(-1)
            b = float(self.bias.float().reshape(-1)[0].item())
            z = float((pooled.reshape(-1) * w).sum().item()) + b
            return float(torch.sigmoid(torch.tensor(z)).item())
        if self.gate_center is not None:
            pooled = pooled - self.gate_center.float().to(pooled.device)
        return float(torch.clamp(
            torch.nn.functional.cosine_similarity(
                pooled.reshape(1, -1), self.key.float().reshape(1, -1)
            ),
            min=0.0,
        ).item())

    def state(self, score: Optional[float] = None, *, tokens: Any = None,
              token_indices: Sequence[int] = ()) -> str:
        if score is None:
            if tokens is None:
                raise ValueError("score or tokens is required")
            score = self.score(tokens, token_indices)
        return three_state(float(score), self.t_low, self.t_high)

    def read(self, tokens: torch.Tensor, token_indices: Sequence[int] = ()) -> Dict[str, Any]:
        score = self.score(tokens, token_indices)
        state = three_state(score, self.t_low, self.t_high)
        if state != "FIRE":
            return {
                "label": self.closed_label,
                "fired": False,
                "state": state,
                "score": score,
                "confidence": 0.0,
                "t_low": self.t_low,
                "t_high": self.t_high,
            }
        pooled = self.pool(tokens, token_indices)
        logits = ((pooled.float() - self.mu.float()) / self.sd.float()) @ self.weight.float().T + self.bias.float()
        probs = torch.softmax(logits.reshape(-1), dim=-1)
        idx = int(probs.argmax())
        return {
            "label": self.active_labels[idx % len(self.active_labels)],
            "fired": True,
            "state": state,
            "score": score,
            "confidence": float(probs[idx].item()),
            "t_low": self.t_low,
            "t_high": self.t_high,
        }

    def to_payload(self) -> Dict[str, Any]:
        # Field names intentionally match SpanSensorBuild.load's payload.
        return {
            "kind": "onb.cad.span_sensor",
            "logic_sensor_schema": "onb.logic_intent.v1",
            "name": self.name,
            "active_labels": list(self.active_labels),
            "closed_label": self.closed_label,
            "span_mode": self.span_mode,
            "key": self.key.detach().cpu(),
            "threshold": float(self.threshold),
            "t_low": float(self.t_low),
            "t_high": float(self.t_high),
            "three_state": {
                "t_low": float(self.t_low),
                "t_high": float(self.t_high),
                "states": ["IDLE", "UNCERTAIN", "FIRE"],
            },
            "feature": self.feature,
            "read_layers": list(self.read_layers),
            "host_model": self.host_model,
            "offline_surrogate": bool(self.offline_surrogate),
            "head": {
                "weight": self.weight.detach().cpu(),
                "bias": self.bias.detach().cpu(),
                "mu": self.mu.detach().cpu(),
                "sd": self.sd.detach().cpu(),
                "keys": self.keys.detach().cpu(),
                "labels": list(self.labels),
                "slot": self.slot,
            },
            "calibration": dict(self.calibration),
            "metrics": dict(self.metrics),
            "contextual_tail_offset": int(self.contextual_tail_offset),
            "contextual_k": int(self.contextual_k),
            "sensor_slot_index": int(self.sensor_slot_index),
            "read_layer": int(self.read_layer) if self.read_layer is not None else None,
            "in_domain_negatives_n": int(self.calibration.get("in_domain_negatives_n", 0)),
            "gate_center": self.gate_center.detach().cpu() if self.gate_center is not None else None,
            "gate_mode": self.gate_mode,
            "linear_weight": None,
            "linear_bias": None,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_payload(), str(out))
        return out

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> "LogicIntentSensor":
        h = data.get("head") or {}
        if not h:
            raise ValueError("logic_intent payload missing head mapping")
        t_high = float(data.get("t_high", data.get("threshold", 0.5)))
        t_low = float(data.get("t_low", t_high))
        if t_low > t_high:
            raise ValueError(f"logic_intent t_low={t_low} > t_high={t_high}")
        return cls(
            name=str(data.get("name", SENSOR_NAME)),
            active_labels=tuple(data.get("active_labels", ACTIVE_LABELS)),
            closed_label=str(data.get("closed_label", LOGIC_CLOSED)),
            span_mode=str(data.get("span_mode", "last_user_token")),
            key=data["key"].float().cpu(),
            weight=h["weight"].float().cpu(),
            bias=h["bias"].float().cpu(),
            mu=h["mu"].float().cpu(),
            sd=h["sd"].float().cpu(),
            keys=h["keys"].float().cpu(),
            labels=list(h.get("labels", list(ACTIVE_LABELS))),
            slot=h.get("slot", 0),
            threshold=t_high,
            t_low=t_low,
            t_high=t_high,
            calibration=dict(data.get("calibration", {})),
            metrics=dict(data.get("metrics", {})),
            contextual_tail_offset=int(data.get("contextual_tail_offset", 0)),
            contextual_k=int(data.get("contextual_k", 1)),
            sensor_slot_index=int(data.get("sensor_slot_index", 0)),
            read_layer=(
                int(data["read_layer"]) if data.get("read_layer") is not None else None
            ),
            gate_center=(
                data["gate_center"].float().cpu()
                if data.get("gate_center") is not None else None
            ),
            gate_mode=str(data.get("gate_mode", "cosine")),
            feature=str(data.get("feature", SENSOR_FEATURE)),
            read_layers=tuple(int(v) for v in data.get("read_layers", [READ_LAYER])),
            host_model=str(data.get("host_model", BASE_MODEL)),
            offline_surrogate=bool(data.get("offline_surrogate", True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "LogicIntentSensor":
        data = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(data, Mapping):
            raise ValueError(f"unexpected logic_intent artifact type: {type(data).__name__}")
        return cls.from_payload(data)

    def envelope(self, artifact_path: str | Path) -> Dict[str, Any]:
        raw = Path(artifact_path).read_bytes()
        artifact_sha = hashlib.sha256(raw).hexdigest()
        return sensor_artifact_envelope(
            name=self.name,
            kind=SENSOR_KIND,
            feature=self.feature,
            read_layers=list(self.read_layers),
            threshold=float(self.t_high),
            t_low=float(self.t_low),
            t_high=float(self.t_high),
            active_labels=list(self.active_labels),
            closed_label=self.closed_label,
            calibration={
                **self.calibration,
                "offline_surrogate": bool(self.offline_surrogate),
                "qwen_model_backed": not bool(self.offline_surrogate),
            },
            metrics=dict(self.metrics),
            host_model=self.host_model,
            host_family=HOST_FAMILY,
            artifact_sha256=artifact_sha,
        )

    def save_with_envelope(self, pt_path: str | Path, envelope_path: str | Path) -> Dict[str, Any]:
        out = self.save(pt_path)
        env = self.envelope(out)
        env_path = Path(envelope_path)
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return env


def load_logic_intent_sensor(path: str | Path) -> LogicIntentSensor:
    return LogicIntentSensor.load(path)


__all__ = [
    "SENSOR_NAME",
    "SENSOR_KIND",
    "SENSOR_FEATURE",
    "READ_LAYER",
    "LogicIntentSensor",
    "load_logic_intent_sensor",
]
