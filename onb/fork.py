"""Frozen-trunk fork descriptor (``onb.fork.v2``).

This module standardizes the boundary between the frozen host trunk and the
mounted cartridge runtime:

* ``L_fork`` is the *maximum sensor read layer* (0-based decoder layer index,
  inclusive).  Single-layer and multi-layer sensor taps may read any layer
  ``<= L_fork`` (for example ``hidden_L12_L20_avg`` reads ``[12, 20]`` and
  therefore has ``L_fork = 20``).
* The universal shared prefill KV cache covers ``0 .. L_fork`` (plus the
  remaining frozen layers for pure idle passthrough).
* ``tau_grid`` resolves the upper-layer depth taps
  ``(0.60, 0.73, 0.86, 0.96)`` to concrete 0-based layer indices for any host
  depth (16 / 24 / 28 / 32 layers, ...).
* Multimodal ``inputs_embeds`` are accepted as a first-class trunk entry (no
  extra text tokens).

Backward compatibility with v1 cartridges
-----------------------------------------
Existing v1 cartridges (including the published ``onb-logic-copilot`` v6
adapter on Qwen2.5-1.5B layers ``17..27``) may have a per-cartridge
``adapter_start_layer`` (e.g. ``17``) below the safety probe's
``sensor_max_layer`` (e.g. ``20``).  Those adapters remain valid without
retraining because frozen prefill arbitration runs with every modulator OFF
and completes all sensor taps ``<= L_fork`` before any modulator activates for
decode/continuation.  A legacy descriptor is explicit
(``legacy_v1_overlap=True``) and records the overlap layers so the runtime can
enforce the prefill-before-modulator ordering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from .arch import get_num_layers

FORK_SCHEMA = "onb.fork.v2"
TAU_GRID: Tuple[float, float, float, float] = (0.60, 0.73, 0.86, 0.96)
DEFAULT_SENSOR_TAP_LAYER = 16


class ForkContractError(ValueError):
    """Raised when a fork descriptor or modulator scope violates the contract."""


def resolve_tau_layers(
    num_layers: int,
    tau_grid: Sequence[float] = TAU_GRID,
) -> Tuple[int, ...]:
    """Resolve normalized upper-layer depth taps to 0-based layer indices.

    The convention is ``min(num_layers - 1, floor(tau * num_layers))`` over
    decoder layer indices ``0 .. num_layers - 1`` (output indices).  For a
    28-layer host this resolves to ``(16, 20, 24, 26)``.
    """
    n = int(num_layers)
    if n <= 0:
        raise ForkContractError("num_layers must be >= 1")
    out = []
    for tau in tau_grid:
        value = float(tau)
        if not (0.0 <= value <= 1.0):
            raise ForkContractError(f"tau must be in [0, 1], got {tau!r}")
        idx = int(value * n)
        idx = max(0, min(n - 1, idx))
        out.append(idx)
    return tuple(out)


def sensor_taps_from_feature(
    feature: str,
    *,
    fallback_layer: int = DEFAULT_SENSOR_TAP_LAYER,
) -> Tuple[int, ...]:
    """Parse canonical sensor feature names into 0-based tap layer indices.

    Supports ``hidden_L12_L20_avg`` / ``hidden_L12_L20_concat`` (taps
    ``(12, 20)``), ``hidden_L16`` / ``bus_L16`` (tap ``(16,)``), and generic
    ``hidden_L<n>`` forms.  Unknown feature names use ``fallback_layer`` for
    compatibility with legacy per-cartridge ``read_layer`` metadata.
    """
    text = str(feature or "").strip()
    multi = re.match(r"hidden_L(\d+)_L(\d+)_(?:avg|concat)$", text)
    if multi:
        return tuple(sorted({int(multi.group(1)), int(multi.group(2))}))
    single = re.match(r"hidden_L(\d+)$", text)
    if single:
        return (int(single.group(1)),)
    bus = re.match(r"bus_L(\d+)$", text)
    if bus:
        return (int(bus.group(1)),)
    return (int(fallback_layer),)


def resolve_sensor_taps(
    sensor_taps: Optional[Sequence[int]] = None,
    *,
    sensor_features: Optional[Sequence[str]] = None,
    default_layer: int = DEFAULT_SENSOR_TAP_LAYER,
) -> Tuple[int, ...]:
    """Return sorted unique sensor tap layers from explicit taps/features."""
    taps: list[int] = []
    if sensor_taps is not None:
        taps.extend(int(v) for v in sensor_taps)
    if sensor_features is not None:
        for feature in sensor_features:
            taps.extend(
                sensor_taps_from_feature(feature, fallback_layer=default_layer)
            )
    if not taps:
        taps = [int(default_layer)]
    return tuple(sorted(set(taps)))


@dataclass(frozen=True)
class ForkDescriptor:
    """Standardized ``onb.fork.v2`` frozen-trunk/fork contract descriptor."""

    num_layers: int
    sensor_taps: Tuple[int, ...]
    tau_grid: Tuple[float, ...] = TAU_GRID
    tau_layers: Tuple[int, ...] = ()
    adapter_start_layer: Optional[int] = None
    legacy_v1_overlap: bool = False
    canon_proj: Optional[Any] = None
    supports_inputs_embeds: bool = True
    schema: str = FORK_SCHEMA

    def __post_init__(self) -> None:
        n = int(self.num_layers)
        if n <= 0:
            raise ForkContractError("num_layers must be >= 1")
        taps = tuple(sorted({int(v) for v in self.sensor_taps}))
        if not taps:
            raise ForkContractError("sensor_taps must contain at least one layer")
        if any(t < 0 or t >= n for t in taps):
            raise ForkContractError(
                f"sensor taps {taps} must lie in 0..{n - 1}"
            )
        object.__setattr__(self, "num_layers", n)
        object.__setattr__(self, "sensor_taps", taps)
        grid = tuple(float(v) for v in self.tau_grid)
        if len(grid) != 4:
            raise ForkContractError("tau_grid must contain four normalized taps")
        object.__setattr__(self, "tau_grid", grid)
        tau_layers = (
            tuple(int(v) for v in self.tau_layers)
            if self.tau_layers
            else resolve_tau_layers(n, grid)
        )
        if len(tau_layers) != len(grid):
            raise ForkContractError("tau_layers length must match tau_grid")
        if any(t < 0 or t >= n for t in tau_layers):
            raise ForkContractError(
                f"tau_layers {tau_layers} must lie in 0..{n - 1}"
            )
        object.__setattr__(self, "tau_layers", tau_layers)
        if self.adapter_start_layer is None:
            start = self.L_fork + 1
        else:
            start = int(self.adapter_start_layer)
        if start < 0 or start >= n:
            raise ForkContractError(
                f"adapter_start_layer={start} must lie in 0..{n - 1}"
            )
        if start <= self.L_fork and not self.legacy_v1_overlap:
            raise ForkContractError(
                f"activation modulator layers must start strictly above L_fork="
                f"{self.L_fork}; got adapter_start_layer={start}. "
                "Use legacy_v1_overlap=True only for explicit v1 cartridge "
                "compatibility with frozen-prefill arbitration."
            )
        object.__setattr__(self, "adapter_start_layer", start)
        if not self.supports_inputs_embeds:
            # Reserved for future text-only hosts; multimodal entry is default.
            pass

    @property
    def L_fork(self) -> int:
        """Maximum sensor read layer (0-based, inclusive)."""
        return int(max(self.sensor_taps))

    @property
    def sensor_max_layer(self) -> int:
        return self.L_fork

    @property
    def modulator_start_layer(self) -> int:
        return int(self.adapter_start_layer if self.adapter_start_layer is not None else self.L_fork + 1)

    @property
    def overlap_layers(self) -> Tuple[int, ...]:
        if not self.legacy_v1_overlap:
            return ()
        return tuple(range(self.modulator_start_layer, self.L_fork + 1))

    @property
    def prefill_lora_off_required(self) -> bool:
        return bool(self.legacy_v1_overlap)

    @property
    def shared_kv_layers(self) -> Tuple[int, ...]:
        return tuple(range(0, self.L_fork + 1))

    def validate_modulator_layers(
        self,
        layer_indices: Sequence[int],
        *,
        prefill_lora_off_complete: bool = False,
        completed_sensor_taps: Optional[Sequence[int]] = None,
    ) -> None:
        """Validate modulator layers and legacy prefill/sensor ordering."""
        layers = tuple(sorted({int(v) for v in layer_indices}))
        if not layers:
            raise ForkContractError("modulator layer_indices must be non-empty")
        if any(v < 0 or v >= self.num_layers for v in layers):
            raise ForkContractError(
                f"modulator layers {layers} outside 0..{self.num_layers - 1}"
            )
        below = [v for v in layers if v <= self.L_fork]
        if below and not self.legacy_v1_overlap:
            raise ForkContractError(
                f"modulator layers {below} must be strictly above L_fork={self.L_fork}"
            )
        if below and self.legacy_v1_overlap:
            if not prefill_lora_off_complete:
                raise ForkContractError(
                    "legacy v1 overlap requires frozen prefill arbitration "
                    "(LoRA OFF) before modulator activation"
                )
            completed = {int(v) for v in (completed_sensor_taps or ())}
            missing = [v for v in self.sensor_taps if v not in completed]
            if missing:
                raise ForkContractError(
                    f"legacy v1 overlap requires all sensor taps <= L_fork "
                    f"({self.L_fork}) to complete before modulator activation; "
                    f"missing taps {missing}"
                )

    def model_inputs(
        self,
        *,
        input_ids: Any = None,
        inputs_embeds: Any = None,
        attention_mask: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build host forward kwargs accepting either ids or multimodal embeds."""
        if input_ids is None and inputs_embeds is None:
            raise ForkContractError("input_ids or inputs_embeds is required")
        if inputs_embeds is not None and not self.supports_inputs_embeds:
            raise ForkContractError("host does not support inputs_embeds entry")
        out: dict[str, Any] = {}
        if inputs_embeds is not None:
            out["inputs_embeds"] = inputs_embeds
        else:
            out["input_ids"] = input_ids
        if attention_mask is not None:
            out["attention_mask"] = attention_mask
        out.update(kwargs)
        return out

    def to_dict(self) -> dict[str, Any]:
        proj = self.canon_proj
        if proj is None:
            proj_desc: Any = None
        elif isinstance(proj, Mapping):
            proj_desc = dict(proj)
        elif hasattr(proj, "shape"):
            proj_desc = {"shape": [int(v) for v in proj.shape]}
        else:
            proj_desc = str(type(proj).__name__)
        return {
            "schema": self.schema,
            "num_layers": int(self.num_layers),
            "L_fork": self.L_fork,
            "sensor_max_layer": self.sensor_max_layer,
            "sensor_taps": [int(v) for v in self.sensor_taps],
            "tau_grid": [float(v) for v in self.tau_grid],
            "tau_layers": [int(v) for v in self.tau_layers],
            "modulator_start_layer": self.modulator_start_layer,
            "adapter_start_layer": self.modulator_start_layer,
            "legacy_v1_overlap": bool(self.legacy_v1_overlap),
            "overlap_layers": [int(v) for v in self.overlap_layers],
            "prefill_lora_off_required": self.prefill_lora_off_required,
            "shared_kv_layers": [int(v) for v in self.shared_kv_layers],
            "supports_inputs_embeds": bool(self.supports_inputs_embeds),
            "canon_proj": proj_desc,
        }


def build_fork_descriptor(
    *,
    num_layers: Optional[int] = None,
    model: Any = None,
    sensor_taps: Optional[Sequence[int]] = None,
    sensor_features: Optional[Sequence[str]] = None,
    default_sensor_layer: int = DEFAULT_SENSOR_TAP_LAYER,
    adapter_start_layer: Optional[int] = None,
    legacy_v1_overlap: bool = False,
    tau_grid: Sequence[float] = TAU_GRID,
    canon_proj: Optional[Any] = None,
    supports_inputs_embeds: bool = True,
) -> ForkDescriptor:
    """Construct and validate an ``onb.fork.v2`` descriptor."""
    if num_layers is None:
        if model is None:
            raise ForkContractError("num_layers or model is required")
        num_layers = get_num_layers(model)
    taps = resolve_sensor_taps(
        sensor_taps,
        sensor_features=sensor_features,
        default_layer=default_sensor_layer,
    )
    return ForkDescriptor(
        num_layers=int(num_layers),
        sensor_taps=taps,
        tau_grid=tuple(float(v) for v in tau_grid),
        adapter_start_layer=adapter_start_layer,
        legacy_v1_overlap=bool(legacy_v1_overlap),
        canon_proj=canon_proj,
        supports_inputs_embeds=bool(supports_inputs_embeds),
    )


def legacy_v1_fork_descriptor(
    *,
    num_layers: int = 28,
    adapter_start_layer: int = 17,
    sensor_taps: Sequence[int] = (12, 20),
    canon_proj: Optional[Any] = None,
) -> ForkDescriptor:
    """Explicit v1 compatibility descriptor for an adapter overlapping sensors.

    Example: ``onb-logic-copilot`` v6 on Qwen2.5-1.5B has adapter layers
    ``17..27`` while the multi-layer global safety probe reads ``L12`` and
    ``L20`` (``L_fork=20``).  Frozen prefill arbitration completes both taps
    with LoRA OFF before decode modulation begins.
    """
    return build_fork_descriptor(
        num_layers=int(num_layers),
        sensor_taps=sensor_taps,
        adapter_start_layer=int(adapter_start_layer),
        legacy_v1_overlap=True,
        canon_proj=canon_proj,
    )


__all__ = [
    "FORK_SCHEMA",
    "TAU_GRID",
    "DEFAULT_SENSOR_TAP_LAYER",
    "ForkContractError",
    "ForkDescriptor",
    "build_fork_descriptor",
    "legacy_v1_fork_descriptor",
    "resolve_tau_layers",
    "resolve_sensor_taps",
    "sensor_taps_from_feature",
]
