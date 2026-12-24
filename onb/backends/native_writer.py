"""Native ONB residual-writer backend (the default execution path).

The backend is a thin, policy-safe wrapper around the existing ONB runtime
writer latch.  It enforces the one-writer-per-turn invariant and is a pure
no-op when inactive so the idle passthrough remains bit-for-bit identical.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from .base import NATIVE, BackendError, ExecutionBackend


class NativeWriterBackend(ExecutionBackend):
    kind = NATIVE
    modulator_kind = "native_writer"
    modulator_mode = "prefill_and_decode"
    activation_mode = "native_residual"
    scope = "full_depth"

    def __init__(
        self,
        runtime: Any = None,
        *,
        tau_taps: Optional[Iterable[int]] = None,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.active_writer: Optional[str] = None
        self._tau_taps: tuple[int, ...] = tuple(
            int(v) for v in (tau_taps or ())
        )

    @property
    def tau_taps(self) -> tuple[int, ...]:
        return tuple(self._tau_taps)

    def set_tau_taps(self, taps: Iterable[int]) -> tuple[int, ...]:
        """Bind multi-tap ``tau`` layer indices for ``.nmod`` v2 writers."""
        values = tuple(sorted({int(v) for v in taps}))
        if any(v < 0 for v in values):
            raise BackendError("tau taps must be non-negative layer indices")
        self._tau_taps = values
        return values

    def tau_interface(self) -> dict[str, Any]:
        return {
            "kind": "multi_tap_tau",
            "taps": list(self._tau_taps),
            "num_taps": len(self._tau_taps),
        }

    def attach(self, runtime: Any) -> None:
        self.runtime = runtime

    def _allowed_writers(self, runtime: Any) -> set[str]:
        carts = getattr(runtime, "cartridges", None)
        if isinstance(carts, Mapping):
            return {str(k) for k in carts}
        return set()

    def activate(
        self,
        writer_id: Optional[str] = None,
        *,
        runtime: Any = None,
        turn_tag: Optional[str] = None,
    ) -> Optional[str]:
        rt = runtime if runtime is not None else self.runtime
        if rt is None:
            raise BackendError("NativeWriterBackend requires an ONBRuntime")
        if self.active:
            self.deactivate()
        if writer_id is not None:
            allowed = self._allowed_writers(rt)
            if allowed and writer_id not in allowed:
                raise BackendError(f"unknown writer id {writer_id!r}")
        self.runtime = rt
        self.active_writer = writer_id
        self._active_turn_tag = turn_tag
        self.active = True
        if writer_id is None:
            # Idle/passthrough: ensure every forced writer is closed.
            rt._forced_modules = set()
            rt._force_from_pos = None
            if hasattr(rt, "write_latch"):
                rt.write_latch = set()
        else:
            # Strictly <= 1 active writer.
            rt._forced_modules = {writer_id}
            rt._force_from_pos = 0
            if hasattr(rt, "write_latch"):
                rt.write_latch = {writer_id}
        if hasattr(rt, "mode"):
            rt.mode = "eval"
        return writer_id

    def deactivate(self) -> None:
        rt = self.runtime
        self.active_writer = None
        self.active = False
        self._active_turn_tag = None
        if rt is not None:
            rt._forced_modules = set()
            rt._force_from_pos = None
            if hasattr(rt, "write_latch"):
                rt.write_latch = set()

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        # The native writer acts through hidden-state hooks, never on logits.
        return logits

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        info["active_writer"] = self.active_writer
        info["modulator_kind"] = self.modulator_kind
        info["modulator_mode"] = self.modulator_mode
        info["activation_mode"] = self.activation_mode
        info["scope"] = self.scope
        info["tau_taps"] = list(self._tau_taps)
        return info


__all__ = ["NativeWriterBackend"]
