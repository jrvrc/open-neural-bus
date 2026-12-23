"""ONBRuntime: mounts .nmod cartridges onto any calibrated HuggingFace CausalLM."""

from __future__ import annotations

import warnings
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .arch import get_hidden_layers
from .cartridge import Cartridge
from .protocol import (
    center_key_bank, competitive_route, decorrelate_deltas, prompt_max_scores, spherical_cap,
)
from .portable_bundle import (
    PortableFFN,
    PortableMoEBundle,
    host_fingerprint,
    mount_ffn,
)
from .prefill_kv import SharedPrefillCache, crop_past_key_values
from .register_abi import is_supported_register_abi
from .slot0 import LowRankProjection
from .subspaces import HostProfile


def _classify_gate_activity(gates: Dict[str, torch.Tensor]) -> Dict[str, str]:
    """Classifies each cartridge gate as "skip", "partial", or "full" with one host sync."""
    if not gates:
        return {}
    names = list(gates.keys())
    active = torch.stack([g > 0 for g in gates.values()])
    any_on = active.flatten(1).any(dim=1).tolist()
    all_on = active.flatten(1).all(dim=1).tolist()
    return {
        mid: "full" if full else ("partial" if any_p else "skip")
        for mid, any_p, full in zip(names, any_on, all_on)
    }


def _final_query_gates(gates: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Zeroes every cartridge whose gate is closed at the final (query) position.

    Per-token routing lets a cartridge fire on any position it matches. In multi-hop
    composition the carried first-hop prefix still matches the first-hop cartridge, so its
    delta is re-injected while the second-hop query is being answered. Aligning the active set
    to the final position isolates the hop that actually owns the next-token decision.
    """
    isolated: Dict[str, torch.Tensor] = {}
    for mid, g in gates.items():
        keep = (g[:, -1] > 0).to(g.dtype)
        isolated[mid] = g * keep.unsqueeze(-1)
    return isolated


class ONBRuntime:
    def __init__(
        self,
        model,
        tokenizer,
        profile: HostProfile,
        device: str | torch.device,
        eps: float = 0.25,
        lam: float = 0.85,
        sim_threshold: float = 0.62,
        gain: float = 1.0,
        lazy: bool = True,
        residency: str = "gpu",
        residency_cache_size: int = 4,
        debias_keys: bool = False,
        sim_thresholds: Optional[Dict[str, float]] = None,
        route_mode: str = "per_token",
        winner_take_all: bool = False,
        contrastive_margin: Optional[float] = None,
        cascade_slot: Optional[int] = None,
        cascade_threshold: Optional[float] = None,
        register_writer_id: Optional[str] = None,
        cascade_require_entry: bool = False,
        cascade_union: bool = False,
        slot0_center_input: bool = False,
        slot0_input_mu: Optional[torch.Tensor] = None,
        slot0_projections: Optional[Dict[str, LowRankProjection]] = None,
        slot0_soft: bool = False,
        slot0_temperature: float = 0.05,
        prompt_formatter: Optional[Callable[[str], str]] = None,
        read_layer: Optional[int] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_formatter = prompt_formatter
        self.profile = profile.to(device)
        self.device = device
        if read_layer is not None:
            read_layer = int(read_layer)
            if read_layer < 0:
                raise ValueError("read_layer must be >= 0")
        # Optional sensor read layer override (0-based physical host layer).
        # ``None`` preserves legacy slot-indexed reads (v0.1.0-v0.7.1).
        self.read_layer: Optional[int] = read_layer
        self.eps = eps
        self.lam = lam
        self.sim_threshold = sim_threshold
        self.sim_thresholds: Dict[str, float] = dict(sim_thresholds or {})
        # Per-cartridge neutral-similarity statistics (mu, sigma) and portable z thresholds.
        self.sim_stats: Dict[str, Tuple[float, float]] = {}
        self.sim_z_thresholds: Dict[str, float] = {}
        self.gain = gain
        self.lazy = lazy
        # Residency: "gpu" pins every mounted cartridge's weights on the device (default).
        # "streamed" keeps only keys/neutral/register_head resident and moves a cartridge's
        # slot MLPs to the device on demand, behind a bounded LRU GPU cache.
        if residency not in ("gpu", "streamed"):
            raise ValueError(f"Unknown residency {residency!r}; expected 'gpu' or 'streamed'.")
        if residency_cache_size < 1:
            raise ValueError("residency_cache_size must be >= 1.")
        self.residency = residency
        self.residency_cache_size = residency_cache_size
        self._gpu_cache: "OrderedDict[str, None]" = OrderedDict()
        # Template-debiased routing: center both each cartridge's keys and the query on the
        # cartridge's key centroid, removing the shared prompt-template direction.
        self.debias_keys = debias_keys
        # "per_token": route each position independently (legacy). "final_query": only keep
        # cartridges active at the final position, isolating the hop that owns the prediction.
        if route_mode not in ("per_token", "final_query", "prompt_max", "prompt_proj"):
            raise ValueError(f"Unknown route_mode {route_mode!r}.")
        self.route_mode = route_mode
        # Slot-0 prompt gate: subtract the per-prompt token mean (or a fixed input mean) before
        # max-pooling token similarities. This is the dilution fix; inert for other route modes.
        self.slot0_center_input = slot0_center_input
        self.slot0_input_mu = slot0_input_mu
        self.slot0_projections: Dict[str, LowRankProjection] = dict(slot0_projections or {})
        self.slot0_soft = slot0_soft
        self.slot0_temperature = slot0_temperature
        # Mutual-exclusion routing: only the top-similarity cartridge may fire per token.
        self.winner_take_all = winner_take_all
        # Contrastive neutral margin: penalize generic neutral similarity when gating. ``None``
        # defers to each cartridge's ``manifest['contrastive_margin']``; a float overrides globally.
        self.contrastive_margin_override = contrastive_margin
        self.contrastive_margins: Dict[str, float] = {}
        # Single-pass two-stage cascade: re-route from per-slot keys at ``cascade_slot`` using
        # ``cascade_threshold`` (absolute; ``None`` reuses the entry thresholds).
        self.cascade_slot = cascade_slot
        self.cascade_threshold = cascade_threshold
        # Optional capture of the exact per-slot bus state routing sees (used to register
        # cascade keys from the *post-stage-1* state).
        self._capture_slots: Optional[set] = None
        self.captured_slot_buses: Dict[int, List[torch.Tensor]] = {}
        # Canonical register ABI (B2): the writer cartridge emits a register at an early slot; reader
        # cartridges consume it at/after ``cascade_slot`` via their ``reg_down`` port.
        self.register_writer_id = register_writer_id
        self.register: Optional[torch.Tensor] = None
        # Multi-hop register chain (depth > 2): when ``register_writers`` is set, each
        # ``(slot_idx, module_id)`` overwrites the bus register at that slot, handing a single
        # register off hop-by-hop (write@s1 -> read@s2 -> write@s3 -> read@s4 ...). Reader ports
        # may consume the register at/after ``register_read_from_slot`` (legacy 2-hop path
        # defaults to ``cascade_slot``).
        self.register_read_from_slot: Optional[int] = None
        self.register_writers: Optional[List[Tuple[int, str]]] = None
        # Explicit multi-stage orchestration for orchestrated pipelines (depth>2). Each entry is
        # ``(from_slot, [module_ids])`` applied for every slot >= ``from_slot`` until the next
        # entry. When set, it overrides learned routing during eval (the host drives the stages).
        self.stage_schedule: Optional[List[Tuple[int, List[str]]]] = None
        # Write the register from the *post-delta* state of the writing slot (so a hop can read an
        # earlier register and publish its own result in the same stage). Default keeps the legacy
        # pre-delta write used by the validated 2-hop pipeline.
        self.register_write_after_delta: bool = False
        # Gated/overwrite read for register readers: 0.0 = legacy additive delta; 1.0 = replace
        # the (entity-contaminated) base hidden state at the read position with the norm-matched
        # register-decoded delta. Values in between interpolate. Readers should also be
        # ``register_only`` so the decoded delta does not itself depend on the base state.
        self.register_overwrite: float = 0.0
        # Direct register -> vocabulary logit port: emit the answer at the final position from the
        # canonical register alone, bypassing residual-stream contamination on unseen inputs.
        self.logit_port: Optional[torch.nn.Module] = None
        self.logit_port_enabled: bool = False
        # True: the port *replaces* the answer-position logits (pure register emission).
        # False: the port only adds a bias on top of the host logits.
        self.logit_port_replace: bool = False
        self._logit_hook = None
        # Persistent workspace + outer loop (opt-in; distinct from the per-forward register).
        # ``workspace`` survives the forward reset; writers stage candidates into
        # ``_workspace_out`` and the outer loop applies the update rule.
        self.workspace: Optional[torch.Tensor] = None
        self.workspace_mode: bool = False
        self._workspace_in: Optional[torch.Tensor] = None
        self._workspace_out: Optional[torch.Tensor] = None
        self.workspace_writers: List[Tuple[int, str]] = []
        self.workspace_read_slots: Optional[set] = None
        self.workspace_query_only: bool = True
        # "sum": combine all writers in a pass; "last": each writer overwrites (program steps).
        self.workspace_write_mode: str = "sum"
        # Fixed per-write-slot input mean; register_head sees centred h_bus.
        self.workspace_in_mu: Optional[dict] = None
        self._workspace_write_in: Optional[torch.Tensor] = None
        # Explicit single-pass compose-intent routing (B2): an early key bank that, when matched,
        # forces the writer cartridge active from position 0 so it computes hop-1 and writes R.
        self.compose_intent_keys: Optional[torch.Tensor] = None
        self.compose_intent_threshold: float = 0.6
        self.compose_writer_id: Optional[str] = None
        self.compose_stage: Optional[int] = None
        self.compose_intent: bool = False
        # Only let a cartridge re-route at stage-2 if it was already open at the entry slot
        # (prompt-level "compose intent"); prevents a reader from firing on unrelated prompts.
        self.cascade_require_entry = cascade_require_entry
        # Union stage-2 gates with the entry gates so stage-1 cartridges keep writing (preserves
        # Solo A); without union, the reroute replaces the active set.
        self.cascade_union = cascade_union

        self.cartridges: Dict[str, Cartridge] = {}
        self.mode: str = "off"          # "off" | "train" | "eval"
        self.train_module_id: Optional[str] = None

        self._hooks = []
        self._pre_hook = None
        self._portable_ffns: List[Tuple[int, object, PortableFFN]] = []
        self._active_gates: Dict[str, torch.Tensor] = {}
        self._active_modes: Dict[str, str] = {}
        self._train_bus_states: Dict[int, torch.Tensor] = {}
        # Optional [B, L, 1] mask selecting which positions receive the delta during training.
        # `None` preserves the legacy single-token behaviour (last position only).
        self._train_token_mask: Optional[torch.Tensor] = None
        # Sticky routing for multi-token generation: once a cartridge fires on the prompt,
        # keep it active for every generated position (matching the training target mask).
        self._forced_modules: set[str] = set()
        self._force_from_pos: Optional[int] = None
        # Per-sample sticky routing for batched / cached decode. ``_forced_batch[mid]`` is a
        # ``[B]`` bool mask of which batch rows keep ``mid`` active from ``_batch_force_from_pos``.
        self._forced_batch: Optional[Dict[str, torch.Tensor]] = None
        self._batch_force_from_pos: Optional[int] = None
        # Deterministic write latch: when set, only these modules may contribute a delta.
        # An empty set is the idle path; ``None`` preserves normal gate routing.
        self.write_latch: Optional[set[str]] = None
        self.last_gates: Dict[str, float] = {}
        self.last_sims: Dict[str, float] = {}
        self.last_prompt_scores: Dict[str, float] = {}
        # Whether the last generation used the KV-cache path (diagnostics / tests).
        self.last_generate_cached: bool = False
        # Shared prompt KV cache + per-turn prefill accounting (v0.8.0 Phase 3).
        self.shared_prefill_cache = SharedPrefillCache()
        self.last_prefill_forwards: int = 0
        self.last_prefill_reused: bool = False
        self.last_prefill_reused_tokens: int = 0
        self._attach_hooks()

    def _attach_hooks(self) -> None:
        self.detach()

        def _reset_forward_state(mod, inp):
            self.register = None
            self.compose_intent = False
            self._active_gates = {}
            self._active_modes = {}
            # The register resets every forward; the workspace does not.
            self._workspace_in = self.workspace
            self._workspace_out = None
            self._workspace_write_in = None

        self._pre_hook = self.model.register_forward_pre_hook(_reset_forward_state)
        layers = get_hidden_layers(self.model)
        layer_to_slot = {sb.layer_idx: s_idx for s_idx, sb in self.profile.slots.items()}
        for l_idx, s_idx in layer_to_slot.items():
            def make_hook(slot_id: int):
                def fn(mod, inp, out):
                    if isinstance(out, tuple):
                        return (self._apply_slot(out[0], slot_id),) + out[1:]
                    return self._apply_slot(out, slot_id)
                return fn
            h = layers[l_idx].register_forward_hook(make_hook(s_idx))
            self._hooks.append(h)

    def detach(self) -> None:
        if self._logit_hook is not None:
            self._logit_hook.remove()
            self._logit_hook = None
        # Persistent workspace + outer loop (opt-in; distinct from the per-forward register).
        # ``workspace`` survives the forward reset; writers stage candidates into
        # ``_workspace_out`` and the outer loop applies the update rule.
        self.workspace: Optional[torch.Tensor] = None
        self.workspace_mode: bool = False
        self._workspace_in: Optional[torch.Tensor] = None
        self._workspace_out: Optional[torch.Tensor] = None
        self.workspace_writers: List[Tuple[int, str]] = []
        self.workspace_read_slots: Optional[set] = None
        self.workspace_query_only: bool = True
        # "sum": combine all writers in a pass; "last": each writer overwrites (program steps).
        self.workspace_write_mode: str = "sum"
        # Fixed per-write-slot input mean; register_head sees centred h_bus.
        self.workspace_in_mu: Optional[dict] = None
        self._workspace_write_in: Optional[torch.Tensor] = None
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def mount(self, cartridge: Cartridge) -> None:
        if cartridge.k_bus != self.profile.k_bus:
            raise ValueError(f"Cartridge k_bus={cartridge.k_bus} != host k_bus={self.profile.k_bus}")
        if cartridge.n_slots != len(self.profile.slots):
            raise ValueError(f"Cartridge n_slots={cartridge.n_slots} != host n_slots={len(self.profile.slots)}")
        rabi = cartridge.manifest.get("register_abi")
        if rabi is not None and not is_supported_register_abi(rabi):
            warnings.warn(
                f"Cartridge '{cartridge.module_id}' declares unsupported register_abi={rabi!r}; "
                f"register support will be ignored."
            )
        cart_canon = cartridge.manifest.get("canon_id")
        if self.profile.canon_id and cart_canon and cart_canon != self.profile.canon_id:
            warnings.warn(
                f"Cartridge '{cartridge.module_id}' canon_id={cart_canon!r} != host canon_id={self.profile.canon_id!r}."
            )
        self._place_cartridge(cartridge)
        self.cartridges[cartridge.module_id] = cartridge
        saved_thr = cartridge.manifest.get("sim_threshold")
        if saved_thr is not None:
            self.sim_thresholds[cartridge.module_id] = float(saved_thr)
        saved_z = cartridge.manifest.get("sim_threshold_z")
        if saved_z is not None:
            self.sim_z_thresholds[cartridge.module_id] = float(saved_z)
        margin = self.contrastive_margin_override
        if margin is None:
            margin = cartridge.manifest.get("contrastive_margin", 0.0)
        if margin:
            self.contrastive_margins[cartridge.module_id] = float(margin)
        else:
            self.contrastive_margins.pop(cartridge.module_id, None)

    @property
    def portable_moe_mounted(self) -> bool:
        return bool(self._portable_ffns)

    def mount_portable_moe(
        self,
        bundle: PortableMoEBundle | str,
        host_fp: Optional[str] = None,
        layer_index: Optional[int] = None,
        freeze: bool = True,
    ) -> PortableFFN:
        """Opt-in: replace one host FFN with a distilled ONB-PortableMoE block.

        This is a **replacement** path, separate from additive ``.nmod`` cartridges.  The
        bundle supplies the shared expert bank/router plus the per-host adapter; the block is
        frozen by default.  Only one portable FFN may be mounted at a time in v0.
        """
        if self._portable_ffns:
            raise RuntimeError("a portable MoE FFN is already mounted; unmount it first")
        if not isinstance(bundle, PortableMoEBundle):
            bundle = PortableMoEBundle.load(str(bundle), device=self.device)
        if host_fp is None:
            host_fp = host_fingerprint(self.model.config)
        layers = get_hidden_layers(self.model)
        index = bundle.config.layer_index if layer_index is None else int(layer_index)
        if not -len(layers) <= index < len(layers):
            raise IndexError(f"layer_index {index} out of range for {len(layers)} layers")
        resolved = index % len(layers)
        layer = layers[resolved]
        if not hasattr(layer, "mlp"):
            raise AttributeError(
                f"{type(layer).__name__} has no .mlp feed-forward block to replace"
            )
        block = bundle.to_block(host_fp=host_fp, device=self.device)
        original = layer.mlp
        ffn = mount_ffn(layer, block, freeze=freeze)
        self._portable_ffns.append((resolved, original, ffn))
        return ffn

    def unmount_portable_moe(self) -> None:
        """Restore the original host FFN(s) replaced by ``mount_portable_moe``."""
        layers = get_hidden_layers(self.model)
        for index, original, ffn in reversed(self._portable_ffns):
            if getattr(layers[index], "mlp", None) is ffn:
                layers[index].mlp = original
        self._portable_ffns.clear()

    def _place_cartridge(self, cart: Cartridge) -> None:
        """Places a mounted cartridge according to the residency policy."""
        cart.keys = {k: v.to(self.device) for k, v in cart.keys.items()}
        if cart.neutral is not None:
            cart.neutral = cart.neutral.to(self.device)
        if cart.register_head is not None:
            cart.register_head = cart.register_head.to(self.device)
        if self.residency == "streamed":
            cart.slot_mlps.to("cpu")
            self._gpu_cache.pop(cart.module_id, None)
        else:
            cart.slot_mlps.to(self.device)

    def _activate(self, module_id: str) -> None:
        """Streamed residency: make a cartridge's slot MLPs resident (bounded LRU)."""
        if self.residency != "streamed":
            return
        cart = self.cartridges.get(module_id)
        if cart is None:
            return
        if module_id in self._gpu_cache:
            self._gpu_cache.move_to_end(module_id)
            return
        cart.slot_mlps.to(self.device)
        self._gpu_cache[module_id] = None
        while len(self._gpu_cache) > self.residency_cache_size:
            evicted, _ = self._gpu_cache.popitem(last=False)
            other = self.cartridges.get(evicted)
            if other is not None:
                other.slot_mlps.to("cpu")

    @property
    def resident_cartridges(self) -> List[str]:
        return list(self._gpu_cache.keys()) if self.residency == "streamed" else list(self.cartridges.keys())

    def unmount(self, module_id: str) -> None:
        cart = self.cartridges.pop(module_id, None)
        self.contrastive_margins.pop(module_id, None)
        self._gpu_cache.pop(module_id, None)
        if cart is not None and self.residency == "streamed":
            cart.slot_mlps.to("cpu")

    def _key_banks_and_centers(self, slot_idx: int = 0):
        banks: Dict[str, torch.Tensor] = {}
        centers: Dict[str, torch.Tensor] = {}
        for mid, cart in self.cartridges.items():
            bank = cart.keys.get(0) if slot_idx == 0 else cart.keys.get(slot_idx)
            if bank is None:
                continue
            banks[mid] = bank
            if self.debias_keys:
                _, centers[mid] = center_key_bank(bank)
        return banks, centers

    def _neutral_banks(self) -> Dict[str, torch.Tensor]:
        return {mid: cart.neutral for mid, cart in self.cartridges.items() if cart.neutral is not None}

    def encode_bus(self, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        sb = self.profile.slots[slot_idx]
        h_f = h.float()
        return (((h_f @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma

    def resolve_read_layer(
        self, slot_idx: int = 0, read_layer: Optional[int] = None
    ) -> int:
        """Resolve the physical layer used to read sensor features.

        Precedence: explicit ``read_layer`` argument > runtime ``self.read_layer``
        > the selected slot's calibrated layer (legacy fallback).
        """
        value = self.read_layer if read_layer is None else read_layer
        if value is None:
            value = self.profile.slots[int(slot_idx)].layer_idx
        return int(value)

    def encode_bus_at_layer(
        self, hidden_states: Sequence[torch.Tensor], read_layer: int,
        slot_idx: int = 0,
    ) -> torch.Tensor:
        """Encode a bus from hidden_states at a 0-based host ``read_layer``."""
        idx = int(read_layer) + 1
        if idx < 0 or idx >= len(hidden_states):
            raise IndexError(
                f"read_layer {read_layer} out of range for hidden_states "
                f"(len={len(hidden_states)})"
            )
        return self.encode_bus(hidden_states[idx], int(slot_idx))

    def decode_bus(self, delta_bus: torch.Tensor, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        sb = self.profile.slots[slot_idx]
        delta_host = (((delta_bus.float() * self.gain) * sb.sigma) @ sb.R_align.T) @ sb.Q_bus.T
        return spherical_cap(delta_host, h.float(), sb.Q_kernel, eps=self.eps).to(h.dtype)

    def _write_register_at(self, slot_idx: int, h_bus: torch.Tensor) -> None:
        """Update the bus register if a scheduled writer fires at ``slot_idx`` (eval only)."""
        if self.mode != "eval":
            return
        if self.register_writers is not None:
            for ws, mid in self.register_writers:
                if int(ws) != int(slot_idx):
                    continue
                cart = self.cartridges.get(mid)
                gate = self._active_gates.get(mid)
                if (cart is not None and cart.register_head is not None
                        and gate is not None and float(gate.detach().max()) > 0):
                    self.register = F.normalize(
                        cart.register_head(h_bus[:, -1, :]).float(), dim=-1)
                elif mid in self.cartridges:
                    self.register = None
            return
        # Legacy single-writer path: write just before the cascade stage (slot 0 if no cascade).
        write_slot = self.cascade_slot - 1 if self.cascade_slot is not None else 0
        if slot_idx == write_slot and self.register_writer_id in self.cartridges:
            writer = self.cartridges[self.register_writer_id]
            gate = self._active_gates.get(self.register_writer_id)
            if writer.register_head is not None and gate is not None and float(gate.detach().max()) > 0:
                self.register = F.normalize(
                    writer.register_head(h_bus[:, -1, :]).float(), dim=-1)
            else:
                self.register = None

    def _register_for_slot(self, slot_idx: int) -> Optional[torch.Tensor]:
        """Return the register visible to reader ports at ``slot_idx`` (or None)."""
        read_from = self.register_read_from_slot
        if read_from is None:
            read_from = self.cascade_slot
        if read_from is None or slot_idx < read_from:
            return None
        return self.register

    def enable_logit_port(self, rank: int = 64) -> None:
        """Attach a low-rank register->vocab bias on the LM head (final token only)."""
        import torch.nn as nn
        if self.logit_port is not None:
            return
        out_emb = self.model.get_output_embeddings()
        vocab = int(getattr(out_emb.weight, "shape", (0, 0))[0])
        k = int(self.profile.k_bus)
        self.logit_port = nn.Sequential(
            nn.Linear(k, rank, bias=False),
            nn.Linear(rank, vocab, bias=False),
        ).to(self.device)
        nn.init.zeros_(self.logit_port[1].weight)

        def _port_hook(mod, inp, out):
            if (not self.logit_port_enabled or self.register is None
                    or not torch.is_tensor(out) or out.dim() != 3):
                return out
            reg = self.register
            if reg.dim() != 2:
                return out
            bias = self.logit_port(reg.float()).to(out.dtype)
            out = out.clone()
            if self.logit_port_replace:
                out[:, -1, :] = bias
            else:
                out[:, -1, :] = out[:, -1, :] + bias
            return out

        self._logit_hook = out_emb.register_forward_hook(_port_hook)

    def _mlp_delta_ws(self, mlp, h_bus: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        """Slot-MLP delta with the workspace as the read signal.

        Query-only (default) leaves the prefix unchanged (KV-cache safe) and injects the register
        only at the final position; ``workspace_query_only=False`` broadcasts it to every token.
        """
        if not self.workspace_query_only:
            r = reg.unsqueeze(1).expand(-1, h_bus.shape[1], -1) if reg.dim() == 2 else reg
            return mlp(h_bus, register=r)
        out = mlp(h_bus)
        reg_last = reg[:, None, :] if reg.dim() == 2 else reg[:, -1:, :]
        out_last = mlp(h_bus[:, -1:, :], register=reg_last)
        return torch.cat([out[:, :-1, :], out_last], dim=1)

    def _write_workspace_at(self, slot_idx: int, h_bus: torch.Tensor) -> None:
        for ws_slot, mid in self.workspace_writers:
            if int(ws_slot) != int(slot_idx):
                continue
            cart = self.cartridges.get(mid)
            gate = self._active_gates.get(mid)
            if (cart is not None and cart.register_head is not None and gate is not None
                    and float(gate.detach().max()) > 0):
                h_in = h_bus[:, -1, :]
                self._workspace_write_in = h_in.detach()
                mu = self.workspace_in_mu.get(int(slot_idx)) if self.workspace_in_mu else None
                if mu is not None:
                    h_in = F.normalize(h_in.float() - mu, dim=-1, eps=1e-6)
                cand = F.normalize(cart.register_head(h_in).float(), dim=-1, eps=1e-6)
                if self.workspace_write_mode == "last":
                    self._workspace_out = cand
                else:
                    self._workspace_out = (cand if self._workspace_out is None
                                           else F.normalize(self._workspace_out + cand, dim=-1))

    def _apply_read_overwrite(self, delta: torch.Tensor, h: torch.Tensor,
                              cart_reg: Optional[torch.Tensor]) -> torch.Tensor:
        """Blend an additive register delta toward a norm-matched *replacement* of ``h``.

        ``b=0`` returns ``delta`` unchanged (legacy additive read). ``b=1`` makes the read output
        ``delta * ||h||/||delta|| - h`` so that ``h + out`` equals the norm-matched register decode,
        i.e. it removes the entity-bearing base state at the read position.
        """
        b = float(self.register_overwrite)
        if cart_reg is None or b <= 0.0:
            return delta
        hf = h.float()
        hn = hf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scaled = delta * (hn / dn)
        return (1.0 - b) * delta + b * (scaled - hf)

    def _apply_slot(self, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        if self.mode == "off" or not self.cartridges:
            return h

        h_bus = self.encode_bus(h, slot_idx)
        if self._capture_slots and slot_idx in self._capture_slots and self.mode == "eval":
            self.captured_slot_buses.setdefault(slot_idx, []).append(h_bus[:, -1, :].detach())
        if slot_idx == 0:
            self.compose_intent = False
            self.register = None
            if self.compose_intent_keys is not None and self.compose_intent_keys.numel() > 0:
                qn = F.normalize(h_bus[:, -1, :].float(), dim=-1)
                kn = F.normalize(self.compose_intent_keys.float(), dim=-1)
                self.compose_intent = bool(float((qn @ kn.T).max().detach()) >= self.compose_intent_threshold)

        if self.mode == "train":
            if self.train_module_id not in self.cartridges:
                raise RuntimeError("Set runtime.train_module_id before training.")
            cart = self.cartridges[self.train_module_id]
            self._activate(self.train_module_id)
            delta_bus = cart.slot_mlps[str(slot_idx)](h_bus)
            delta_safe = self.decode_bus(delta_bus, h, slot_idx)
            if self._train_token_mask is not None:
                mask = self._train_token_mask.to(device=h.device, dtype=h.dtype)
            else:
                mask = torch.zeros_like(h[..., :1])
                mask[:, -1:, :] = 1.0
            h_out = h + mask * delta_safe
            self._train_bus_states[slot_idx] = self.encode_bus(h_out[:, -1, :], slot_idx)
            return h_out

        if self.mode == "eval":
            stage2 = self.cascade_slot is not None and slot_idx == self.cascade_slot
            if self.stage_schedule is not None:
                _active_mods: List[str] = []
                for _from, _mods in self.stage_schedule:
                    if slot_idx >= int(_from):
                        _active_mods = list(_mods)
                _gates = {
                    _m: torch.ones(h_bus.shape[0], h_bus.shape[1],
                                   device=h_bus.device, dtype=h_bus.dtype)
                    for _m in _active_mods
                    if _m in self.cartridges
                    and (self.write_latch is None or _m in self.write_latch)
                }
                self._active_gates = _gates
                self._active_modes = _classify_gate_activity(_gates)
                self.last_gates = {_m: 1.0 for _m in _gates}
                self.last_sims = {}
            elif slot_idx == 0 or stage2:
                key_banks, key_centers = self._key_banks_and_centers(slot_idx)
                if stage2 and self.cascade_require_entry and self._active_gates:
                    key_banks = {
                        m: b for m, b in key_banks.items()
                        if m in self._active_gates and float(self._active_gates[m].max()) > 0
                    }
                    key_centers = {m: c for m, c in key_centers.items() if m in key_banks}
                stage_thr = self.cascade_threshold if (stage2 and self.cascade_threshold is not None) else None
                if self.route_mode == "prompt_proj":
                    gates, sims, prompt_scores = {}, {}, {}
                    for mid, bank in key_banks.items():
                        proj = self.slot0_projections.get(mid)
                        if proj is not None:
                            g, sc = proj.gates(h_bus, soft=self.slot0_soft,
                                               temperature=self.slot0_temperature)
                            gates[mid] = g
                            sims[mid] = proj.token_scores(h_bus)
                            prompt_scores[mid] = sc
                        else:
                            scores, token_scores = prompt_max_scores(
                                h_bus, {mid: bank}, key_centers=key_centers or None,
                                center_input=self.slot0_center_input,
                                input_mu=self.slot0_input_mu)
                            thr = (self.sim_thresholds.get(mid, self.sim_threshold)
                                   if self.sim_thresholds else
                                   (stage_thr if stage_thr is not None else self.sim_threshold))
                            open_ = scores[mid] > thr
                            gates[mid] = open_.to(h_bus.dtype).unsqueeze(1).expand(
                                -1, h_bus.shape[1])
                            sims[mid] = token_scores[mid]
                            prompt_scores[mid] = scores[mid]
                    self.last_prompt_scores = {m: float(v[0]) for m, v in prompt_scores.items()}
                elif self.route_mode == "prompt_max":
                    scores, token_scores = prompt_max_scores(
                        h_bus, key_banks, key_centers=key_centers or None,
                        center_input=self.slot0_center_input, input_mu=self.slot0_input_mu)
                    gates, sims = {}, {}
                    winner = (max(scores, key=lambda m: float(scores[m].max()))
                              if self.winner_take_all and len(scores) > 1 else None)
                    for mid, score in scores.items():
                        if stage_thr is not None:
                            thr = stage_thr
                        elif self.sim_thresholds:
                            thr = self.sim_thresholds.get(mid, self.sim_threshold)
                        else:
                            thr = self.sim_threshold
                        open_ = score > thr
                        if winner is not None:
                            open_ = open_ & (mid == winner)
                        gates[mid] = open_.to(h_bus.dtype).unsqueeze(1).expand(-1, h_bus.shape[1])
                        sims[mid] = token_scores[mid]
                    self.last_prompt_scores = {m: float(v[0]) for m, v in scores.items()}
                else:
                    gates, sims = competitive_route(
                        h_bus,
                        key_banks,
                        sim_threshold=self.sim_threshold if stage_thr is None else stage_thr,
                        sim_thresholds=(self.sim_thresholds or None) if stage_thr is None else None,
                        key_centers=key_centers or None,
                        winner_take_all=self.winner_take_all,
                        neutral_banks=self._neutral_banks() if self.contrastive_margins else None,
                        contrastive_margins=self.contrastive_margins or None,
                    )
                    self.last_prompt_scores = {}
                if self._forced_modules and self._force_from_pos is not None:
                    gates = dict(gates)
                    for mid in self._forced_modules:
                        if mid not in gates:
                            continue
                        g = gates[mid].clone()
                        g[:, : self._force_from_pos] = 0.0
                        g[:, self._force_from_pos :] = 1.0
                        gates[mid] = g
                if self._forced_batch is not None:
                    # Per-sample sticky routing (batched / cached decode). Rows whose mask is set
                    # are forced open from ``_batch_force_from_pos`` onward; other rows are untouched.
                    gates = dict(gates)
                    start = self._batch_force_from_pos or 0
                    for mid, mask in self._forced_batch.items():
                        if mid not in gates:
                            continue
                        g = gates[mid]
                        m = mask.to(device=g.device, dtype=g.dtype).view(-1, 1)
                        forced = torch.ones_like(g)
                        if start > 0:
                            forced[:, :start] = g[:, :start]
                        gates[mid] = g * (1.0 - m) + forced * m
                if self.route_mode == "final_query":
                    gates = _final_query_gates(gates)
                if stage2 and self.cascade_union and self._active_gates:
                    merged = dict(self._active_gates)
                    for mid, g in gates.items():
                        merged[mid] = torch.maximum(merged[mid], g) if mid in merged else g
                    gates = merged
                if self.compose_intent and self.compose_writer_id in gates:
                    g = gates[self.compose_writer_id]
                    if self.compose_stage is not None and slot_idx >= self.compose_stage:
                        # Writer supplied hop-1 already; let the reader produce the final token.
                        gates[self.compose_writer_id] = torch.zeros_like(g)
                    else:
                        gates[self.compose_writer_id] = torch.ones_like(g)
                if self.write_latch is not None:
                    gates = {
                        mid: (g if mid in self.write_latch else torch.zeros_like(g))
                        for mid, g in gates.items()
                    }
                self._active_gates = gates
                self._active_modes = _classify_gate_activity(gates)
                self.last_gates = {mid: float(g[0, -1].item()) for mid, g in gates.items()}
                self.last_sims = {mid: float(s[0, -1].item()) for mid, s in sims.items()}

            if not self.register_write_after_delta:
                self._write_register_at(slot_idx, h_bus)
            read_register = self._register_for_slot(slot_idx)
            ws_read = None
            if self.workspace_mode and self._workspace_in is not None:
                if self.workspace_read_slots is None or slot_idx in self.workspace_read_slots:
                    ws_read = self._workspace_in
            deltas = []
            gates_list = []
            for mid, cart in self.cartridges.items():
                if mid not in self._active_gates:
                    continue
                gate = self._active_gates[mid]
                mode = self._active_modes.get(mid)
                if mode is None:
                    mode = _classify_gate_activity({mid: gate}).get(mid, "skip")
                if mode == "skip" and self.lazy:
                    # Lazy execution: closed gates never touch slot MLP weights.
                    continue
                self._activate(mid)
                expects = getattr(cart, "expects_register", False)
                use_ws = ws_read is not None and expects
                cart_reg = read_register if expects else None
                if use_ws:
                    cart_reg = ws_read
                elif cart_reg is not None and h_bus.dim() == 3 and cart_reg.dim() == 2:
                    # Register is per-sample; broadcast over the token axis so both the full and
                    # partial (active-token) paths see matching leading dims.
                    cart_reg = cart_reg.unsqueeze(1).expand(-1, h_bus.shape[1], -1)
                if mode == "full" or not self.lazy:
                    mlp = cart.slot_mlps[str(slot_idx)]
                    if use_ws:
                        delta_bus = self._mlp_delta_ws(mlp, h_bus, cart_reg)
                    else:
                        delta_bus = mlp(h_bus, register=cart_reg) if cart_reg is not None else mlp(h_bus)
                    delta = self.decode_bus(delta_bus, h, slot_idx).float()
                    deltas.append(self._apply_read_overwrite(delta, h, cart_reg))
                else:
                    # Partial routing: run the MLP only on triggered query positions.
                    active = gate > 0
                    mlp = cart.slot_mlps[str(slot_idx)]
                    if use_ws:
                        delta_bus = self._mlp_delta_ws(mlp, h_bus, cart_reg)
                        delta = torch.zeros_like(h, dtype=torch.float32)
                        d_full = self.decode_bus(delta_bus, h, slot_idx).float()
                        delta[active] = d_full[active]
                        deltas.append(delta)
                    else:
                        reg_active = cart_reg
                        if reg_active is not None and reg_active.dim() == 3:
                            reg_active = reg_active[active]
                        delta_bus = (mlp(h_bus[active], register=reg_active)
                                     if reg_active is not None else mlp(h_bus[active]))
                        delta = torch.zeros_like(h, dtype=torch.float32)
                        d_active = self.decode_bus(delta_bus, h[active], slot_idx).float()
                        delta[active] = self._apply_read_overwrite(d_active, h[active], reg_active).float()
                        deltas.append(delta)
                gates_list.append(gate.unsqueeze(-1))

            if not deltas:
                if self.workspace_mode and self.workspace_writers:
                    self._write_workspace_at(slot_idx, h_bus)
                if self.register_write_after_delta:
                    self._write_register_at(slot_idx, h_bus)
                return h
            h_out = (h.float() + decorrelate_deltas(deltas, gates_list, lam=self.lam)).to(h.dtype)
            if self.workspace_mode and self.workspace_writers:
                self._write_workspace_at(slot_idx, self.encode_bus(h_out, slot_idx))
            if self.register_write_after_delta:
                self._write_register_at(slot_idx, self.encode_bus(h_out, slot_idx))
            return h_out

        return h

    def format_prompt(self, prompt: str) -> str:
        """Apply the optional chat-template formatter to a raw prompt string."""
        if self.prompt_formatter is None:
            return prompt
        return self.prompt_formatter(prompt)

    @torch.no_grad()
    def predict_next_token(self, prompt: str, entropy_thresh: Optional[float] = None) -> Tuple[str, float]:
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        entropy = 99.0
        if entropy_thresh is not None:
            saved_mode = self.mode
            self.mode = "off"
            probs = torch.softmax(self.model(**enc).logits[:, -1, :].float(), dim=-1)
            entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
            self.mode = saved_mode if entropy > entropy_thresh else "off"
            pred_id = self.model(**enc).logits[:, -1, :].argmax(dim=-1).item()
            self.mode = saved_mode
        else:
            pred_id = self.model(**enc).logits[:, -1, :].argmax(dim=-1).item()
        return self.tokenizer.decode([pred_id]), entropy

    @torch.no_grad()
    def compose(
        self,
        prompt: str,
        hop2_template: str = "The vault code for {pred1} is",
        entropy_thresh: Optional[float] = None,
    ) -> Tuple[str, str]:
        """Plug-and-play composition primitive: hop-1 -> inject token -> hop-2, in one call.

        This is the cartridge-agnostic single-call composition contract. Both cartridges stay
        independently trained and are composed through the host (no co-training, no pairwise
        adapter): the first hop predicts an intermediate token, which is written into a clean
        hop-2 prompt, and the second hop predicts the final answer. Returns ``(final, intermediate)``.
        """
        pred1, _ = self.predict_next_token(prompt, entropy_thresh=entropy_thresh)
        hop2_prompt = hop2_template.format(pred1=pred1.strip())
        pred2, _ = self.predict_next_token(hop2_prompt, entropy_thresh=entropy_thresh)
        return pred2, pred1

    @torch.no_grad()
    def generate_ids_batch(
        self,
        prompts,
        max_new_tokens: int = 8,
        entropy_thresh: Optional[float] = None,
        use_cache: bool = True,
        shared_prefill: bool = True,
    ) -> list[list[int]]:
        """Greedy continuation ids for one or many prompts, with optional KV-cache + batching.

        The KV-cache path forwards only the freshly generated token each step
        (``past_key_values``) instead of re-forwarding the whole sequence, and processes a padded
        batch at once. Per-sample sticky routing keeps each row's initially-triggered cartridges
        active across its own completion. Entropy gating forces the fully-recomputed path (a
        mid-stream mode flip is incompatible with a pre-filled cache).

        For single-prompt cached generation, the prompt prefill is recorded in
        :attr:`shared_prefill_cache`: an exact repeat reuses the cached logits/KV
        (``0`` prompt forwards), and a prefix match extends only the new suffix
        (``<= 1`` prompt forward per turn).
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        if not prompts:
            return []
        batch = len(prompts)
        saved_mode = self.mode
        saved_forced, saved_from = self._forced_modules, self._force_from_pos
        saved_fbatch, saved_bfrom = self._forced_batch, self._batch_force_from_pos
        self._forced_modules, self._force_from_pos = set(), None
        self._forced_batch, self._batch_force_from_pos = None, None
        prefill_forwards = 0
        reused = False
        reused_tokens = 0

        # Only real transformers models expose ``config`` / ``past_key_values``; tiny test stubs
        # fall back to the fully-recomputed path (still batched).
        use_cache = bool(use_cache) and hasattr(self.model, "config") and entropy_thresh is None
        tok = self.tokenizer
        prev_padding_side = getattr(tok, "padding_side", "right")
        try:
            if batch > 1:
                if getattr(tok, "pad_token", None) is None:
                    tok.pad_token = tok.eos_token
                tok.padding_side = "left"
                enc = tok(prompts, return_tensors="pt", padding=True)
            else:
                enc = tok(prompts[0], return_tensors="pt")
            ids = enc.input_ids.to(self.device)
            attn = getattr(enc, "attention_mask", None)
            attn = torch.ones_like(ids) if attn is None else attn.to(self.device)
            padded_len = ids.shape[1]

            cache = self.shared_prefill_cache if shared_prefill else None
            state_key = None
            match = None
            if use_cache and batch == 1 and cache is not None:
                latch = sorted(self.write_latch or ())
                state_key = (
                    f"{self.mode}|{','.join(sorted(self._forced_modules))}|"
                    f"{self._force_from_pos}|{','.join(latch)}"
                )
                match = cache.match(
                    ids[0].tolist(),
                    state_key=state_key,
                    allow_prefix=True,
                    require_state_match=True,
                )
                if (
                    match is not None
                    and not match.exact
                    and self.mode != "off"
                ):
                    # Prefix extension re-runs the new suffix through host hooks;
                    # keep it only for host-frozen/passthrough states.
                    match = None

            generated: list[list[int]] = [[] for _ in range(batch)]
            past = None
            next_ids = ids
            for step in range(max_new_tokens):
                if (
                    step == 0
                    and use_cache
                    and batch == 1
                    and match is not None
                    and match.exact
                    and match.logits is not None
                ):
                    # Exact host-frozen prompt hit: no prompt forward needed.
                    logits = match.logits.to(self.device)
                    if logits.dim() == 3:
                        logits = logits[:, -1, :]
                    past = match.past_key_values
                    reused = True
                    reused_tokens = match.reused_tokens
                    if (
                        self.mode != "off"
                        and match.entry.step0_routing is not None
                    ):
                        self._forced_batch = {
                            mid: mask.to(self.device)
                            for mid, mask in match.entry.step0_routing.items()
                        }
                        self._batch_force_from_pos = 0
                else:
                    input_ids = next_ids
                    if step == 0 and match is not None and not match.exact:
                        input_ids = torch.tensor(
                            [match.remaining_ids],
                            dtype=ids.dtype,
                            device=self.device,
                        )
                        past = match.past_key_values
                        reused = True
                        reused_tokens = match.reused_tokens
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attn,
                        past_key_values=past,
                        use_cache=use_cache,
                    )
                    logits = out.logits[:, -1, :]
                    if use_cache and (step == 0 or not reused):
                        prefill_forwards += 1
                    elif not use_cache:
                        prefill_forwards += 1
                    if use_cache:
                        new_past = getattr(out, "past_key_values", None)
                        if new_past is None:
                            use_cache = False
                        else:
                            past = new_past

                    if step == 0 and self.mode != "off" and self._active_gates:
                        self._forced_batch = {
                            mid: (g[:, -1] > 0).to(self.device)
                            for mid, g in self._active_gates.items()
                        }
                        self._batch_force_from_pos = 0 if use_cache else padded_len

                    if (
                        step == 0
                        and use_cache
                        and batch == 1
                        and cache is not None
                        and state_key is not None
                    ):
                        routing_snapshot = None
                        if self._forced_batch is not None:
                            routing_snapshot = {
                                mid: mask.detach().clone()
                                for mid, mask in self._forced_batch.items()
                            }
                        cache.record(
                            ids[0].tolist(),
                            past,
                            logits=logits.detach().clone(),
                            state_key=state_key,
                            host_frozen=(
                                self.mode == "off" and not self._forced_modules
                            ),
                            step0_routing=routing_snapshot,
                            prefill_forwards=prefill_forwards,
                        )

                next_tok = logits.argmax(dim=-1)
                for b in range(batch):
                    generated[b].append(int(next_tok[b]))
                attn = torch.cat(
                    [attn, torch.ones((batch, 1), dtype=attn.dtype, device=attn.device)], dim=1
                )
                if use_cache:
                    next_ids = next_tok.unsqueeze(-1)
                else:
                    ids = torch.cat([ids, next_tok.unsqueeze(-1)], dim=1)
                    next_ids = ids
            self.last_generate_cached = use_cache
            self.last_prefill_forwards = prefill_forwards
            self.last_prefill_reused = reused
            self.last_prefill_reused_tokens = reused_tokens
            return generated
        finally:
            self.last_prefill_forwards = prefill_forwards
            self.mode = saved_mode
            self._forced_modules, self._force_from_pos = saved_forced, saved_from
            self._forced_batch, self._batch_force_from_pos = saved_fbatch, saved_bfrom
            if batch > 1:
                tok.padding_side = prev_padding_side

    @torch.no_grad()
    def generate_ids(
        self,
        prompt: str,
        max_new_tokens: int = 8,
        entropy_thresh: Optional[float] = None,
        use_cache: bool = True,
    ) -> list[int]:
        """Greedy continuation ids for a single prompt.

        Uses the cached single-token decode path by default (``past_key_values``); entropy-gated
        calls keep the legacy fully-recomputed path since a mid-stream mode flip would invalidate
        a pre-filled cache.
        """
        if entropy_thresh is None:
            return self.generate_ids_batch(
                [prompt], max_new_tokens=max_new_tokens, entropy_thresh=None, use_cache=use_cache
            )[0]

        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        saved_mode = self.mode
        saved_forced, saved_from = self._forced_modules, self._force_from_pos
        self._forced_modules, self._force_from_pos = set(), None
        generated: list[int] = []
        try:
            for step in range(max_new_tokens):
                self.mode = "off"
                probs = torch.softmax(self.model(input_ids=ids).logits[:, -1, :].float(), dim=-1)
                entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
                self.mode = saved_mode if entropy > entropy_thresh else "off"
                use_cart = self.mode != "off"
                next_id = int(self.model(input_ids=ids).logits[:, -1, :].argmax(dim=-1).item())
                self.mode = saved_mode
                if step == 0 and use_cart:
                    active = {mid for mid, gate in self.last_gates.items() if gate > 0}
                    if active:
                        self._forced_modules = active
                        self._force_from_pos = ids.shape[1] - 1
                generated.append(next_id)
                ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=1)
        finally:
            self.mode = saved_mode
            self._forced_modules, self._force_from_pos = saved_forced, saved_from
        return generated
