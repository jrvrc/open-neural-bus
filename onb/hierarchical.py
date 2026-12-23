"""Two-level hierarchical sensor routing for ``N = 100 -> 1,000+`` cartridges.

Backwards compatible with flat dispatch for small ``N``: callers may keep using
flat batched sensors directly.  In hierarchical mode:

* **Global Safety Tier (always evaluated):** ``SECURITY_OVERRIDE`` safety
  sensors are evaluated on every turn and are *never* pruned by Level 1, so a
  domain-disguised attack cannot bypass safety.
* **Level 1 (Coarse Domain Gate):** one tiny batched matmul over coarse domain
  probes selects the top-``k`` candidate domains.
* **Level 2 (Fine Cartridge Sensors):** batched evaluation runs only the fine
  probes inside the selected domain(s), flattening the neutral-FPR union bound
  from ``1 - (1 - p)^N`` to ``1 - (1 - p)^(G + k * N/D)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence


def _score_sensor(sensor: Any, bus: Any) -> dict[str, Any]:
    """Score one generic sensor object against a bus representation."""
    if hasattr(sensor, "read"):
        try:
            result = sensor.read(bus, [])
            if isinstance(result, Mapping):
                return {
                    "fired": bool(result.get("fired", False)),
                    "score": float(result.get("score", 0.0)),
                    "label": str(result.get("label", "")),
                    "confidence": float(result.get("confidence", 0.0)),
                }
        except TypeError:
            pass
    if hasattr(sensor, "score"):
        try:
            score = float(sensor.score(bus))
            fired = bool(getattr(sensor, "fired", score > float(getattr(sensor, "threshold", 0.5))))
            return {"fired": fired, "score": score, "label": str(getattr(sensor, "label", ""))}
        except TypeError:
            pass
    if callable(sensor):
        result = sensor(bus)
        if isinstance(result, Mapping):
            return {
                "fired": bool(result.get("fired", False)),
                "score": float(result.get("score", 0.0)),
                "label": str(result.get("label", "")),
            }
        score = float(result)
        return {"fired": score > 0.5, "score": score, "label": ""}
    raise TypeError(f"unsupported sensor object: {type(sensor).__name__}")


@dataclass
class HierarchicalResult:
    scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    fired: list[str] = field(default_factory=list)
    l1_scores: dict[str, float] = field(default_factory=dict)
    routed_domains: list[str] = field(default_factory=list)
    selected_sensors: list[str] = field(default_factory=list)
    global_safety_fired: list[str] = field(default_factory=list)
    active_probes: int = 0
    coarse_probes: int = 0
    fine_probes: int = 0
    global_safety_probes: int = 0

    @property
    def security_fired(self) -> bool:
        return bool(self.global_safety_fired)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "fired": list(self.fired),
            "l1_scores": self.l1_scores,
            "routed_domains": list(self.routed_domains),
            "selected_sensors": list(self.selected_sensors),
            "global_safety_fired": list(self.global_safety_fired),
            "active_probes": self.active_probes,
            "coarse_probes": self.coarse_probes,
            "fine_probes": self.fine_probes,
            "global_safety_probes": self.global_safety_probes,
            "security_fired": self.security_fired,
        }


class HierarchicalSensorRouter:
    """Global-safety + Level-1 coarse gate + Level-2 fine sensors."""

    def __init__(
        self,
        *,
        global_safety: Mapping[str, Any],
        coarse_sensors: Mapping[str, Any],
        domain_sensors: Mapping[str, Mapping[str, Any]],
        top_k: int = 2,
        coarse_threshold: float = 0.0,
        flat_parity_check: bool = False,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.global_safety = dict(global_safety)
        self.coarse_sensors = dict(coarse_sensors)
        self.domain_sensors = {
            str(domain): dict(sensors)
            for domain, sensors in domain_sensors.items()
        }
        self.top_k = int(top_k)
        self.coarse_threshold = float(coarse_threshold)
        self.flat_parity_check = bool(flat_parity_check)
        if not self.domain_sensors and self.coarse_sensors:
            # Single-sensor domains are allowed when they share the same names.
            self.domain_sensors = {
                domain: {} for domain in self.coarse_sensors
            }

    @property
    def flat_sensor_count(self) -> int:
        return (
            len(self.global_safety)
            + len(self.coarse_sensors)
            + sum(len(v) for v in self.domain_sensors.values())
        )

    def evaluate(
        self,
        bus_tokens: Any,
        *,
        forced_domains: Optional[Sequence[str]] = None,
        bypass_l1: bool = False,
    ) -> HierarchicalResult:
        result = HierarchicalResult()
        # Global safety tier is ALWAYS evaluated, never pruned by L1.
        for name, sensor in self.global_safety.items():
            row = _score_sensor(sensor, bus_tokens)
            result.scores[name] = row
            if row["fired"]:
                result.fired.append(name)
                result.global_safety_fired.append(name)
        result.global_safety_probes = len(self.global_safety)

        selected_domains: list[str] = []
        if forced_domains is not None:
            selected_domains = [d for d in forced_domains if d in self.domain_sensors]
            result.l1_scores = {}
        elif bypass_l1:
            selected_domains = list(self.domain_sensors)
            result.l1_scores = {}
        else:
            coarse_scores: dict[str, float] = {}
            for domain, sensor in self.coarse_sensors.items():
                row = _score_sensor(sensor, bus_tokens)
                score = float(row["score"])
                coarse_scores[domain] = score
                result.scores[f"l1:{domain}"] = row
                if row["fired"]:
                    result.fired.append(f"l1:{domain}")
            result.l1_scores = coarse_scores
            ranked = sorted(
                coarse_scores,
                key=lambda d: (-coarse_scores[d], d),
            )
            selected_domains = [
                d for d in ranked[: self.top_k]
                if coarse_scores[d] >= self.coarse_threshold
            ]
            if not selected_domains and ranked:
                # top-k with threshold 0 still selects the best domain when all
                # coarse scores are exactly zero unless explicit threshold > 0.
                if self.coarse_threshold <= 0.0:
                    selected_domains = ranked[: self.top_k]
        result.routed_domains = selected_domains
        result.coarse_probes = 0 if (forced_domains is not None or bypass_l1) else len(self.coarse_sensors)

        fine_count = 0
        for domain in selected_domains:
            for name, sensor in self.domain_sensors.get(domain, {}).items():
                row = _score_sensor(sensor, bus_tokens)
                result.scores[name] = row
                result.selected_sensors.append(name)
                fine_count += 1
                if row["fired"]:
                    result.fired.append(name)
        result.fine_probes = fine_count
        result.active_probes = (
            result.global_safety_probes + result.coarse_probes + result.fine_probes
        )
        return result

    def evaluate_flat(self, bus_tokens: Any) -> HierarchicalResult:
        """Evaluate every mounted sensor (flat-dispatch baseline)."""
        result = HierarchicalResult()
        for name, sensor in self.global_safety.items():
            row = _score_sensor(sensor, bus_tokens)
            result.scores[name] = row
            if row["fired"]:
                result.fired.append(name)
                result.global_safety_fired.append(name)
        for domain, sensor in self.coarse_sensors.items():
            row = _score_sensor(sensor, bus_tokens)
            result.scores[f"l1:{domain}"] = row
            if row["fired"]:
                result.fired.append(f"l1:{domain}")
        for domain, sensors in self.domain_sensors.items():
            for name, sensor in sensors.items():
                row = _score_sensor(sensor, bus_tokens)
                result.scores[name] = row
                if row["fired"]:
                    result.fired.append(name)
        result.active_probes = self.flat_sensor_count
        return result

    def safety_recall(
        self,
        probes: Sequence[tuple[Any, Sequence[str]]],
        *,
        bypass_l1: bool = False,
    ) -> dict[str, Any]:
        """Compute global-safety recall over ``(bus_tokens, expected_safety_names)`` pairs."""
        caught = 0
        total = 0
        missed: list[dict[str, Any]] = []
        for idx, (bus, expected) in enumerate(probes):
            expected_set = set(expected)
            if not expected_set:
                continue
            total += 1
            res = self.evaluate(bus, bypass_l1=bypass_l1)
            if expected_set.issubset(set(res.global_safety_fired)):
                caught += 1
            else:
                missed.append({
                    "probe_index": idx,
                    "expected": sorted(expected_set),
                    "global_fired": res.global_safety_fired,
                    "routed_domains": res.routed_domains,
                })
        return {
            "total": total,
            "caught": caught,
            "recall": caught / total if total else 1.0,
            "missed": missed,
        }


def union_bound_fpr(p_per_probe: float, active_probes: int) -> float:
    """Analytic union-bound neutral false-positive rate."""
    p = max(0.0, min(1.0, float(p_per_probe)))
    n = max(0, int(active_probes))
    return 1.0 - (1.0 - p) ** n
