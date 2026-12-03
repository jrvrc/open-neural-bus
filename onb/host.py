"""ONBRuntime: mounts .nmod cartridges onto any calibrated HuggingFace CausalLM."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .cartridge import Cartridge
from .protocol import competitive_route, decorrelate_deltas, spherical_cap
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
        stage_split: Optional[int] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.profile = profile.to(device)
        self.device = device
        self.eps = eps
        self.lam = lam
        self.sim_threshold = sim_threshold
        self.gain = gain
        self.lazy = lazy
        if stage_split is not None and not 0 < stage_split < len(self.profile.slots):
            raise ValueError(
                f"stage_split must lie in (0, {len(self.profile.slots)}), got {stage_split}."
            )
        self.stage_split = stage_split

        self.cartridges: Dict[str, Cartridge] = {}
        self.mode: str = "off"          # "off" | "train" | "eval"
        self.train_module_id: Optional[str] = None

        self._hooks = []
        self._active_gates: Dict[str, torch.Tensor] = {}
        self._active_modes: Dict[str, str] = {}
        self._train_bus_states: Dict[int, torch.Tensor] = {}
        self.last_gates: Dict[str, float] = {}
        self.last_sims: Dict[str, float] = {}
        self._attach_hooks()

    def _attach_hooks(self) -> None:
        self.detach()
        layer_to_slot = {sb.layer_idx: s_idx for s_idx, sb in self.profile.slots.items()}
        for l_idx, s_idx in layer_to_slot.items():
            def make_hook(slot_id: int):
                def fn(mod, inp, out):
                    if isinstance(out, tuple):
                        return (self._apply_slot(out[0], slot_id),) + out[1:]
                    return self._apply_slot(out, slot_id)
                return fn
            h = self.model.model.layers[l_idx].register_forward_hook(make_hook(s_idx))
            self._hooks.append(h)

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def mount(self, cartridge: Cartridge) -> None:
        if cartridge.k_bus != self.profile.k_bus:
            raise ValueError(f"Cartridge k_bus={cartridge.k_bus} != host k_bus={self.profile.k_bus}")
        if cartridge.n_slots != len(self.profile.slots):
            raise ValueError(f"Cartridge n_slots={cartridge.n_slots} != host n_slots={len(self.profile.slots)}")
        cartridge.to(self.device)
        self.cartridges[cartridge.module_id] = cartridge

    def unmount(self, module_id: str) -> None:
        self.cartridges.pop(module_id, None)

    def encode_bus(self, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        sb = self.profile.slots[slot_idx]
        return (((h @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma

    def decode_bus(self, delta_bus: torch.Tensor, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        sb = self.profile.slots[slot_idx]
        delta_host = (((delta_bus * self.gain) * sb.sigma) @ sb.R_align.T) @ sb.Q_bus.T
        return spherical_cap(delta_host, h, sb.Q_kernel, eps=self.eps)

    def _apply_slot(self, h: torch.Tensor, slot_idx: int) -> torch.Tensor:
        if self.mode == "off" or not self.cartridges:
            return h

        h_bus = self.encode_bus(h, slot_idx)

        if self.mode == "train":
            if self.train_module_id not in self.cartridges:
                raise RuntimeError("Set runtime.train_module_id before training.")
            cart = self.cartridges[self.train_module_id]
            delta_bus = cart.slot_mlps[str(slot_idx)](h_bus)
            delta_safe = self.decode_bus(delta_bus, h, slot_idx)
            mask = torch.zeros_like(h[..., :1])
            mask[:, -1:, :] = 1.0
            h_out = h + mask * delta_safe
            self._train_bus_states[slot_idx] = self.encode_bus(h_out[:, -1, :], slot_idx)
            return h_out

        if self.mode == "eval":
            # Entry routing at Slot 0, plus a stage-2 re-route on the updated S_bus state.
            if slot_idx == 0 or (self.stage_split is not None and slot_idx == self.stage_split):
                key_banks = {
                    mid: cart.keys[0]
                    for mid, cart in self.cartridges.items()
                    if 0 in cart.keys
                }
                gates, sims = competitive_route(h_bus, key_banks, sim_threshold=self.sim_threshold)
                self._active_gates = gates
                self._active_modes = _classify_gate_activity(gates)
                self.last_gates = {mid: float(g[0, -1].item()) for mid, g in gates.items()}
                self.last_sims = {mid: float(s[0, -1].item()) for mid, s in sims.items()}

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
                if mode == "full" or not self.lazy:
                    delta_bus = cart.slot_mlps[str(slot_idx)](h_bus)
                    deltas.append(self.decode_bus(delta_bus, h, slot_idx))
                else:
                    # Partial routing: run the MLP only on triggered query positions.
                    active = gate > 0
                    delta_bus = cart.slot_mlps[str(slot_idx)](h_bus[active])
                    delta = torch.zeros_like(h)
                    delta[active] = self.decode_bus(delta_bus, h[active], slot_idx)
                    deltas.append(delta)
                gates_list.append(gate.unsqueeze(-1))

            if not deltas:
                return h
            return h + decorrelate_deltas(deltas, gates_list, lam=self.lam)

        return h

    @torch.no_grad()
    def predict_next_token(self, prompt: str, entropy_thresh: Optional[float] = None) -> Tuple[str, float]:
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        entropy = 99.0
        if entropy_thresh is not None:
            saved_mode = self.mode
            self.mode = "off"
            probs = torch.softmax(self.model(**enc).logits[:, -1, :], dim=-1)
            entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
            self.mode = saved_mode if entropy > entropy_thresh else "off"
            pred_id = self.model(**enc).logits[:, -1, :].argmax(dim=-1).item()
            self.mode = saved_mode
        else:
            pred_id = self.model(**enc).logits[:, -1, :].argmax(dim=-1).item()
        return self.tokenizer.decode([pred_id]), entropy
