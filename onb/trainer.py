"""Context-invariant, query-aligned trainer and key registrar for .nmod cartridges."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .anchors import CALIBRATION_TEXTS, PREFIX_POOL
from .arch import get_hidden_layers
from .cartridge import Cartridge
from .host import ONBRuntime
from .protocol import cluster_key_bank


@torch.no_grad()
def _collect_target_bus_vectors(
    runtime: ONBRuntime,
    dataset: List[Tuple[str, str]],
    slot_idx: int,
) -> Dict[str, torch.Tensor]:
    """Optional helper: extracts each target token's canonical S_bus vector at slot_idx."""
    saved_mode = runtime.mode
    runtime.mode = "off"
    layer_idx = runtime.profile.slots[slot_idx].layer_idx
    captured = []

    def hook_fn(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(runtime.encode_bus(h[:, -1, :].detach(), slot_idx))

    handle = get_hidden_layers(runtime.model)[layer_idx].register_forward_hook(hook_fn)
    target_vecs: Dict[str, torch.Tensor] = {}
    for _, target in dataset:
        if target in target_vecs:
            continue
        captured.clear()
        enc = runtime.tokenizer(f"It is{target}", return_tensors="pt").to(runtime.device)
        runtime.model(**enc)
        target_vecs[target] = F.normalize(captured[0].squeeze(0), dim=-1)
    handle.remove()
    runtime.mode = saved_mode
    return target_vecs


@dataclass
class TrainingVariant:
    """One prompt/target pair, with prefix-augmented prompt tokenizations."""

    prompt_variants: List[torch.Tensor]
    target_ids: torch.Tensor
    target: str

    @property
    def single_token(self) -> bool:
        return self.target_ids.numel() == 1


def _build_training_variants(
    runtime: ONBRuntime,
    dataset: List[Tuple[str, str]],
    prefixes: Sequence[str] = PREFIX_POOL,
) -> List[TrainingVariant]:
    """Tokenizes targets verbatim (single- or multi-token).

    Targets MUST be written as they appear **in context** -- include the leading space for a word
    that follows a prompt (``" France"``, not ``"France"``). Otherwise training fits the
    prefix/subword token instead of the token the model emits at inference.
    """
    variants: List[TrainingVariant] = []
    for prompt, target in dataset:
        t_ids = runtime.tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            raise ValueError(f"Target '{target}' tokenizes to an empty sequence.")
        p_variants = [
            runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
            for pref in prefixes
        ]
        variants.append(
            TrainingVariant(
                prompt_variants=p_variants,
                target_ids=torch.tensor(t_ids, device=runtime.device, dtype=torch.long),
                target=target,
            )
        )
    return variants


def _sequence_example(p_ids: torch.Tensor, target_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds teacher-forced input ids and labels for a (possibly multi-token) target.

    ``p_ids`` is ``[1, P]``; ``target_ids`` is ``[T]``. The returned ids are ``[1, P + T - 1]``
    and labels are ``[P + T - 1]`` with ``-100`` on every prompt position, so the loss covers
    exactly the target tokens (the same positions that receive the cartridge delta).
    """
    ids = p_ids if target_ids.numel() == 1 else torch.cat([p_ids, target_ids[:-1].unsqueeze(0)], dim=1)
    labels = torch.cat(
        [
            torch.full((p_ids.shape[1] - 1,), -100, dtype=torch.long, device=p_ids.device),
            target_ids,
        ]
    )
    return ids, labels


def _sequence_loss(runtime: ONBRuntime, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over target positions, with the cartridge delta masked to those positions."""
    runtime._train_token_mask = (labels != -100).view(1, -1, 1)
    try:
        logits = runtime.model(input_ids=ids).logits
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels,
            ignore_index=-100,
        )
    finally:
        runtime._train_token_mask = None


def freeze_for_adaptation(cartridge: Cartridge) -> List[torch.Tensor]:
    """Freezes keys/down and returns the only trainable tensors: slot `up.weight`."""
    up_params: List[torch.Tensor] = []
    for module in cartridge.slot_mlps.values():
        for param in module.parameters():
            param.requires_grad_(False)
        module.up.weight.requires_grad_(True)
        up_params.append(module.up.weight)
    return up_params


def train_cartridge(
    runtime: ONBRuntime,
    module_id: str,
    dataset: List[Tuple[str, str]],
    rank: int = 64,
    steps: int = 250,
    lr: float = 3e-3,
    concept_weight: float = 0.0,
    canonical_codes: Optional[Dict[str, torch.Tensor]] = None,
    canonical_weight: float = 1.0,
    host_ce_weight: float = 1.0,
    prefixes: Sequence[str] = PREFIX_POOL,
    key_prompts: Optional[Sequence[str]] = None,
    key_prefixes: Sequence[str] = PREFIX_POOL,
    key_prototypes: Optional[int] = None,
    verbose: bool = True,
    batch_size: Optional[int] = None,
    seed: int = 0,
    contrastive_margin: float = 0.0,
    neutral_texts: Optional[Sequence[str]] = None,
    key_slots: Optional[Sequence[int]] = None,
) -> Cartridge:
    """Trains a host-agnostic .nmod cartridge inside the canonical K_bus space.

    ``key_prompts`` optionally registers routing keys from paraphrase prompts (no labels),
    and ``key_prototypes`` clusters them into a compact spherical-prototype bank. ``batch_size``
    samples a random subset of the prompt/target variants each step (keeping the optimiser
    step count fixed while scaling to ``N`` facts), which is required for the capacity test.

    Set ``contrastive_margin > 0`` to also register a neutral key bank (defaults to
    ``CALIBRATION_TEXTS[:12]``, override with ``neutral_texts``) and store the margin in the
    manifest, so the gate uses ``max cos(q, keys) - margin * max cos(q, neutral)``.

    ``canonical_codes`` adds a host-independent emission loss: the post-delta bus at the last slot
    is pulled toward a fixed code vector for each (single-token) target, so the cartridge can be
    decoded by nearest code without touching the host unembedding. ``host_ce_weight=0`` trains the
    emission code only; ``1.0`` trains host CE plus the code.
    """
    n_slots = len(runtime.profile.slots)
    last_slot = n_slots - 1
    target_vecs = _collect_target_bus_vectors(runtime, dataset, last_slot) if concept_weight > 0 else {}

    cart = Cartridge.create(
        module_id=module_id,
        k_bus=runtime.profile.k_bus,
        rank=rank,
        n_slots=n_slots,
    ).to(runtime.device)
    if runtime.profile.canon_id is not None:
        cart.manifest["canon_id"] = runtime.profile.canon_id

    runtime.mount(cart)
    runtime.train_module_id = module_id
    runtime.mode = "train"

    params = list(cart.slot_mlps.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    variants = _build_training_variants(runtime, dataset, prefixes=prefixes)
    if canonical_codes is not None:
        missing = [target for _, target in dataset if target not in canonical_codes]
        if missing:
            raise ValueError(f"Missing canonical codes for targets: {missing}")
    if host_ce_weight == 0 and canonical_codes is None:
        raise ValueError("host_ce_weight=0 requires canonical_codes.")
    rng = random.Random(seed)

    for step in range(1, steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        if batch_size is None or batch_size >= len(variants):
            step_variants = variants
        else:
            step_variants = rng.sample(variants, batch_size)
        for variant in step_variants:
            p_ids = random.choice(variant.prompt_variants)
            if host_ce_weight > 0:
                ids, labels = _sequence_example(p_ids, variant.target_ids)
                loss = host_ce_weight * _sequence_loss(runtime, ids, labels)
            else:
                runtime.model(input_ids=p_ids)
                loss = torch.zeros((), device=runtime.device)
            t_vec = target_vecs.get(variant.target)
            if t_vec is not None and concept_weight > 0:
                bus_pred = F.normalize(runtime._train_bus_states[last_slot].squeeze(0), dim=-1)
                loss = loss + concept_weight * (1.0 - (bus_pred * t_vec).sum())
            if canonical_codes is not None:
                if not variant.single_token:
                    raise ValueError(
                        f"canonical_codes supports single-token targets only; got {variant.target!r}"
                    )
                bus_pred = F.normalize(runtime._train_bus_states[last_slot].squeeze(0), dim=-1)
                code = F.normalize(
                    canonical_codes[variant.target].to(bus_pred.device).float(), dim=-1
                )
                loss = loss + canonical_weight * (1.0 - (bus_pred * code).sum())
            total_loss = total_loss + loss
        total_loss = total_loss / len(step_variants)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 50 == 0 or step == steps):
            print(f"[{module_id}] step {step:3d}/{steps} | loss={total_loss.item():.4f}")

    register_cartridge_keys(
        runtime,
        cart,
        dataset,
        prefixes=key_prefixes,
        prompts=key_prompts,
        n_prototypes=key_prototypes,
        neutral_texts=(neutral_texts if neutral_texts is not None
                       else (CALIBRATION_TEXTS[:12] if contrastive_margin > 0 else None)),
        key_slots=key_slots,
    )
    if contrastive_margin > 0:
        cart.manifest["contrastive_margin"] = float(contrastive_margin)
    if canonical_codes is not None:
        cart.manifest["canonical_readout"] = True
        cart.manifest["canonical_weight"] = float(canonical_weight)
        cart.manifest["host_ce_weight"] = float(host_ce_weight)
    runtime.mode = "off"
    runtime.train_module_id = None
    return cart


def adapt_cartridge(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    dataset: List[Tuple[str, str]],
    steps: int = 30,
    lr: float = 5e-3,
    verbose: bool = True,
) -> Cartridge:
    """1-shot cross-host re-seating: keys and `down.weight` stay frozen, only `up.weight` adapts."""
    runtime.mount(cartridge)
    runtime.train_module_id = cartridge.module_id
    runtime.mode = "train"

    up_params = freeze_for_adaptation(cartridge)
    opt = torch.optim.AdamW(up_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    variants = _build_training_variants(runtime, dataset)
    for step in range(1, steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        for variant in variants:
            p_ids = random.choice(variant.prompt_variants)
            ids, labels = _sequence_example(p_ids, variant.target_ids)
            total_loss = total_loss + _sequence_loss(runtime, ids, labels)
        total_loss = total_loss / len(variants)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(up_params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 10 == 0 or step == steps):
            print(f"[adapt {cartridge.module_id}] step {step:3d}/{steps} | loss={total_loss.item():.4f}")

    runtime.mode = "off"
    runtime.train_module_id = None
    return cartridge


def _soft_kl_loss(student_logits: torch.Tensor, teacher_ids: torch.Tensor,
                  teacher_logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """KL(teacher || student) over the teacher's top-k ids, with temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    ids = teacher_ids.to(student_logits.device).long()
    t = teacher_logits.to(student_logits.device).float() / temperature
    s = student_logits.float()[ids] / temperature
    logp_t = F.log_softmax(t, dim=-1)
    logp_s = F.log_softmax(s, dim=-1)
    return (logp_t.exp() * (logp_t - logp_s)).sum()


@torch.no_grad()
def collect_teacher_topk(
    runtime: ONBRuntime,
    prompts: Sequence[str],
    top_k: int = 20,
    prefixes: Sequence[str] = PREFIX_POOL,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Host A teacher logits over the top-k next-token ids for each prompt/prefix variant.

    Same-tokenizer re-seating only: the returned ids index the student's vocabulary directly.
    Returns ``(input_ids, top_ids, top_logits)`` CPU tensors.
    """
    if len(runtime.cartridges) != 1:
        raise ValueError("Soft-KL distillation requires exactly one teacher cartridge mounted.")
    module_id = next(iter(runtime.cartridges))
    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.train_module_id = module_id
    out: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    try:
        runtime.mode = "train"
        for prompt in prompts:
            for pref in prefixes:
                p_ids = runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
                logits = runtime.model(input_ids=p_ids).logits[0, -1, :].float()
                k = min(int(top_k), logits.numel())
                vals, idx = torch.topk(logits, k)
                out.append((p_ids.cpu(), idx.cpu(), vals.cpu()))
    finally:
        runtime.mode, runtime.train_module_id = saved_mode, saved_train
    return out


def adapt_cartridge_soft_kl(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    teacher_data: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int = 30,
    lr: float = 5e-3,
    temperature: float = 2.0,
    ce_weight: float = 0.0,
    verbose: bool = True,
) -> Cartridge:
    """Soft-label (top-k KL) re-seating: freeze keys/down, adapt `up.weight` to Host A logits.

    Use for same-tokenizer upgrades (e.g. Qwen 0.5B -> 1.5B). ``teacher_data`` comes from
    :func:`collect_teacher_topk`. ``ce_weight`` optionally adds hard CE on the teacher argmax.
    """
    runtime.mount(cartridge)
    runtime.train_module_id = cartridge.module_id
    up_params = freeze_for_adaptation(cartridge)
    opt = torch.optim.AdamW(up_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for step in range(1, steps + 1):
        opt.zero_grad()
        runtime.mode = "train"
        total = 0.0
        for p_ids, t_ids, t_logits in teacher_data:
            p_ids = p_ids.to(runtime.device)
            logits = runtime.model(input_ids=p_ids).logits[0, -1, :]
            loss = _soft_kl_loss(logits, t_ids, t_logits, temperature=temperature)
            if ce_weight > 0:
                loss = loss + ce_weight * F.cross_entropy(logits, t_ids[0].to(runtime.device).long())
            total = total + loss
        loss = total / max(1, len(teacher_data))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(up_params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 10 == 0 or step == steps):
            print(f"[soft-kl {cartridge.module_id}] step {step:3d}/{steps} | kl={loss.item():.4f}")

    runtime.mode = "off"
    runtime.train_module_id = None
    return cartridge


@torch.no_grad()
def collect_anchor_teacher_deltas(
    runtime: ONBRuntime,
    probes: Sequence[str],
    max_probes: Optional[int] = 256,
):
    """Captures a cartridge's unconditional logit delta on public anchor probes (Host A teacher).

    The cartridge is applied to the last token of each probe in ``train`` mode (gate-independent),
    and the bare-host logits are subtracted. The returned ``(probes_used, deltas)`` tensor is the
    teacher signal for data-free re-seating on another host with the same tokenizer.
    """
    if len(runtime.cartridges) != 1:
        raise ValueError("Anchor distillation requires exactly one teacher cartridge mounted.")
    module_id = next(iter(runtime.cartridges))
    probe_list = list(probes)
    if max_probes is not None:
        probe_list = probe_list[:max_probes]

    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.train_module_id = module_id
    kept: List[str] = []
    deltas: List[torch.Tensor] = []
    try:
        for prompt in probe_list:
            enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
            runtime.mode = "off"
            base = runtime.model(**enc).logits[:, -1, :].float()
            runtime.mode = "train"
            on = runtime.model(**enc).logits[:, -1, :].float()
            deltas.append((on - base)[0].cpu())
            kept.append(prompt)
    finally:
        runtime.mode, runtime.train_module_id = saved_mode, saved_train

    if not deltas:
        raise ValueError("No anchor probes supplied.")
    return kept, torch.stack(deltas)


def adapt_cartridge_anchor_only(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    probes: Sequence[str],
    teacher_deltas: torch.Tensor,
    steps: int = 100,
    lr: float = 5e-3,
    batch_size: int = 8,
    loss_type: str = "mse",
    top_k: int = 64,
    verbose: bool = True,
) -> Cartridge:
    """Data-free re-seating: match Host A's anchor logit deltas using only ``up.weight``.

    ``keys.safetensors`` and ``down.weight`` are frozen, exactly as in labeled ``onb adapt``.
    Teacher and student must share a tokenizer (same vocabulary), e.g. the `Qwen2.5 0.5B -> 1.5B`
    motherboard upgrade path.
    """
    if len(probes) != teacher_deltas.shape[0]:
        raise ValueError(
            f"probes ({len(probes)}) and teacher_deltas ({teacher_deltas.shape[0]}) must align."
        )
    if loss_type not in {"mse", "cosine", "topk"}:
        raise ValueError(f"loss_type must be one of mse/cosine/topk, got {loss_type!r}.")

    runtime.mount(cartridge)
    runtime.train_module_id = cartridge.module_id
    up_params = freeze_for_adaptation(cartridge)
    opt = torch.optim.AdamW(up_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    with torch.no_grad():
        runtime.mode = "off"
        base_logits = []
        for prompt in probes:
            enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
            base_logits.append(runtime.model(**enc).logits[:, -1, :].float()[0].cpu())
        base_logits = torch.stack(base_logits)

    teacher = teacher_deltas.detach().float().cpu()
    if base_logits.shape[-1] != teacher.shape[-1]:
        raise ValueError(
            f"Teacher/student vocab mismatch: {teacher.shape[-1]} vs {base_logits.shape[-1]}. "
            "Anchor-only distillation requires a shared tokenizer; align unembeddings first."
        )

    rng = random.Random(0)
    n = len(probes)
    for step in range(1, steps + 1):
        opt.zero_grad()
        idx = rng.sample(range(n), min(batch_size, n))
        runtime.mode = "train"
        total_loss = 0.0
        for i in idx:
            enc = runtime.tokenizer(probes[i], return_tensors="pt").to(runtime.device)
            logits = runtime.model(**enc).logits[:, -1, :].float()
            delta = logits[0] - base_logits[i].to(logits.device)
            target = teacher[i].to(logits.device)
            if loss_type == "cosine":
                batch_loss = 1.0 - F.cosine_similarity(delta, target, dim=0, eps=1e-8)
            elif loss_type == "topk":
                k = min(top_k, target.numel())
                idx_k = target.abs().topk(k).indices
                batch_loss = F.mse_loss(delta[idx_k], target[idx_k])
            else:
                batch_loss = F.mse_loss(delta, target)
            total_loss = total_loss + batch_loss
        loss = total_loss / len(idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(up_params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 10 == 0 or step == steps):
            print(f"[anchor-adapt {cartridge.module_id}] step {step:3d}/{steps} | delta_mse={loss.item():.6f}")

    runtime.mode = "off"
    runtime.train_module_id = None
    return cartridge


@torch.no_grad()
def collect_prompt_teacher_targets(runtime: ONBRuntime, prompts: Sequence[str]) -> List[int]:
    """Runs the teacher cartridge on prompts and returns its arg-max token ids (pseudo-labels)."""
    if len(runtime.cartridges) != 1:
        raise ValueError("Prompt-only distillation requires exactly one teacher cartridge mounted.")
    module_id = next(iter(runtime.cartridges))
    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.train_module_id = module_id
    targets: List[int] = []
    try:
        runtime.mode = "train"
        for prompt in prompts:
            enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
            logits = runtime.model(**enc).logits[:, -1, :]
            targets.append(int(logits.argmax(dim=-1).item()))
    finally:
        runtime.mode, runtime.train_module_id = saved_mode, saved_train
    return targets


@torch.no_grad()
def collect_prompt_teacher_completions(
    runtime: ONBRuntime,
    prompts: Sequence[str],
    max_new_tokens: int = 1,
    entropy_thresh: Optional[float] = None,
) -> List[str]:
    """Runs the teacher cartridge on prompts and returns decoded greedy completions (strings).

    Unlike ``collect_prompt_teacher_targets`` (a single arg-max *id*), this emits a decoded string
    so the student can re-tokenize it under a *different* tokenizer (cross-tokenizer re-seating);
    the student then trains the full token sequence via ``_sequence_loss``. ``max_new_tokens > 1``
    captures multi-token skills.
    """
    if len(runtime.cartridges) != 1:
        raise ValueError("Prompt-only distillation requires exactly one teacher cartridge mounted.")
    module_id = next(iter(runtime.cartridges))
    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.train_module_id = module_id
    completions: List[str] = []
    try:
        runtime.mode = "train"
        for prompt in prompts:
            ids = runtime.generate_ids(
                prompt, max_new_tokens=max_new_tokens, entropy_thresh=entropy_thresh
            )
            text = runtime.tokenizer.decode(ids, skip_special_tokens=True)
            if not text.strip():
                text = runtime.tokenizer.decode(ids, skip_special_tokens=False)
            # Keep the decoded string byte-faithful (do NOT strip): leading spaces are part of
            # many tokenizers' single-token words (e.g. " France"), and stripping re-splits them
            # into multiple student tokens, breaking cross-tokenizer exact match.
            completions.append(text)
    finally:
        runtime.mode, runtime.train_module_id = saved_mode, saved_train
    return completions


def _encode_prompt_only_target(runtime: ONBRuntime, target) -> torch.Tensor:
    """Maps a teacher pseudo-label to a student-tokenized target sequence.

    A ``str`` is re-tokenized on the student tokenizer (arbitrary length, cross-tokenizer safe);
    an ``int`` is kept as a legacy single-token id.
    """
    if isinstance(target, str):
        t_ids = runtime.tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            raise ValueError(f"Teacher completion {target!r} tokenizes to an empty sequence.")
    else:
        t_ids = [int(target)]
    return torch.tensor(t_ids, device=runtime.device, dtype=torch.long)


def adapt_cartridge_prompt_only(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    prompts: Sequence[str],
    target_ids: Sequence,
    steps: int = 30,
    lr: float = 5e-3,
    prefixes: Sequence[str] = PREFIX_POOL,
    verbose: bool = True,
) -> Cartridge:
    """Prompt-only re-seating: train only ``up.weight`` against teacher pseudo-labels.

    The caller supplies prompts (no targets); ``collect_prompt_teacher_targets`` produces single
    token ids or ``collect_prompt_teacher_completions`` produces decoded strings. String targets
    are re-tokenized on the student and trained through the multi-token ``_sequence_loss`` path, so
    re-seating works across mismatched tokenizers and for multi-token skills. ``keys.safetensors``
    and ``down.weight`` stay frozen.
    """
    if len(prompts) != len(target_ids):
        raise ValueError(f"prompts ({len(prompts)}) and target_ids ({len(target_ids)}) must align.")

    runtime.mount(cartridge)
    runtime.train_module_id = cartridge.module_id
    up_params = freeze_for_adaptation(cartridge)
    opt = torch.optim.AdamW(up_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    variants = []
    for prompt, target in zip(prompts, target_ids):
        t_ids = _encode_prompt_only_target(runtime, target)
        for pref in prefixes:
            p_ids = runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
            variants.append((p_ids, t_ids))

    for step in range(1, steps + 1):
        opt.zero_grad()
        runtime.mode = "train"
        total_loss = 0.0
        for p_ids, t_ids in variants:
            ids, labels = _sequence_example(p_ids, t_ids)
            total_loss = total_loss + _sequence_loss(runtime, ids, labels)
        loss = total_loss / len(variants)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(up_params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 10 == 0 or step == steps):
            print(f"[prompt-adapt {cartridge.module_id}] step {step:3d}/{steps} | loss={loss.item():.4f}")

    runtime.mode = "off"
    runtime.train_module_id = None
    return cartridge


@torch.no_grad()
def register_cartridge_keys(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    dataset: Optional[List[Tuple[str, str]]] = None,
    prefixes: Sequence[str] = PREFIX_POOL,
    prompts: Optional[Sequence[str]] = None,
    n_prototypes: Optional[int] = None,
    seed: int = 0,
    neutral_texts: Optional[Sequence[str]] = None,
    key_slots: Optional[Sequence[int]] = None,
) -> None:
    """Records normalized entry-slot canonical S_bus keys across prompt prefixes.

    Pass ``prompts`` to register additional paraphrase templates (no target labels needed),
    and ``n_prototypes`` to store a compact spherical-cluster prototype bank instead of the
    raw keys. ``dataset`` remains the default prompt source for backward compatibility.
    Pass ``neutral_texts`` to also store a neutral key bank (all tokens) that the contrastive
    neutral-margin gate subtracts at routing time.
    Pass ``key_slots`` (e.g. ``[0, 3]``) to additionally register per-slot key banks for the
    single-pass two-stage cascade; slot ``0`` always gets the routing bank.
    """
    if prompts is None:
        if dataset is None:
            raise ValueError("register_cartridge_keys requires `dataset` or `prompts`.")
        prompts = [prompt for prompt, _ in dataset]

    slots = list(key_slots) if key_slots is not None else [0]
    if 0 not in slots:
        slots = [0] + slots

    saved_mode = runtime.mode
    runtime.mode = "off"
    entry_layer = runtime.profile.slots[0].layer_idx
    captured_by_slot: Dict[int, List[torch.Tensor]] = {s: [] for s in slots}

    for s in slots:
        layer = runtime.profile.slots[s].layer_idx

        def cap_hook(mod, inp, out, _s=s):
            h = out[0] if isinstance(out, tuple) else out
            h_bus = runtime.encode_bus(h[:, -1, :].detach(), slot_idx=_s)
            captured_by_slot[_s].append(F.normalize(h_bus, dim=-1))

        handle = get_hidden_layers(runtime.model)[layer].register_forward_hook(cap_hook)
        for prompt in prompts:
            for pref in prefixes:
                ids = runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
                runtime.model(input_ids=ids)
        handle.remove()

    banks = {s: torch.cat(v, dim=0) for s, v in captured_by_slot.items()}
    bank = banks[0]
    if n_prototypes is not None:
        bank = cluster_key_bank(bank, n_prototypes, seed=seed)
        cartridge.manifest["key_prototypes"] = int(bank.shape[0])
    cartridge.keys[0] = bank
    for s, b in banks.items():
        if s != 0:
            cartridge.keys[s] = b
    cartridge.manifest["n_keys"] = int(bank.shape[0])
    cartridge.manifest["n_key_prompts"] = int(len(prompts))
    cartridge.manifest["key_slots"] = [int(s) for s in slots]

    if neutral_texts:
        neutral_caps = []

        def cap_neutral(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h_flat = h.reshape(-1, h.shape[-1]).detach()
            h_bus = runtime.encode_bus(h_flat, slot_idx=0)
            neutral_caps.append(F.normalize(h_bus, dim=-1))

        n_handle = get_hidden_layers(runtime.model)[entry_layer].register_forward_hook(cap_neutral)
        try:
            for txt in neutral_texts:
                enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
                runtime.model(**enc)
        finally:
            n_handle.remove()
        neutral_bank = torch.cat(neutral_caps, dim=0)
        cartridge.neutral = neutral_bank
        cartridge.manifest["n_neutral_keys"] = int(neutral_bank.shape[0])

    runtime.mode = saved_mode


def adapt_cascade_cartridge(
    runtime: ONBRuntime,
    target_id: str,
    dataset: List[Tuple[str, str]],
    stage2_slot: int,
    steps: int = 80,
    lr: float = 5e-3,
    batch_size: int = 4,
    verbose: bool = True,
    seed: int = 0,
    train_slots: Optional[Sequence[int]] = None,
) -> Cartridge:
    """Trains the hop-2 cartridge's slot ``up.weight`` on the *post-hop-1* state.

    Stage-1 cartridges stay mounted and write their hop-1 answer (frozen); at ``stage2_slot`` the
    target cartridge re-routes (its cascade keys) and writes its trained delta. Gradients flow only
    into the target's ``up.weight``. This is the "trained cascade adapter": keys alone can fire the
    gate, but the MLP must learn to map the post-hop-1 bus to the hop-2 target.
    """
    if target_id not in runtime.cartridges:
        raise ValueError(f"{target_id} is not mounted.")
    target = runtime.cartridges[target_id]
    for mid, cart in runtime.cartridges.items():
        if mid != target_id:
            for p in cart.slot_mlps.parameters():
                p.requires_grad_(False)
    params = freeze_for_adaptation(target)
    if train_slots is not None:
        keep = {int(s) for s in train_slots}
        for key, module in target.slot_mlps.items():
            module.up.weight.requires_grad_(int(key) in keep)
        params = [target.slot_mlps[str(s)].up.weight for s in sorted(keep)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    saved_mode = runtime.mode
    saved_slot = runtime.cascade_slot
    saved_thr = runtime.cascade_threshold
    runtime.mode = "eval"
    runtime.cascade_slot = int(stage2_slot)
    runtime.cascade_threshold = 0.0
    rng = random.Random(seed)
    try:
        for step in range(1, steps + 1):
            chosen = rng.sample(dataset, min(batch_size, len(dataset)))
            opt.zero_grad()
            total = 0.0
            for prompt, target_text in chosen:
                enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
                logits = runtime.model(**enc).logits[0, -1, :]
                tid = runtime.tokenizer.encode(target_text, add_special_tokens=False)[0]
                total = total + F.cross_entropy(logits, torch.tensor(tid, device=runtime.device))
            loss = total / len(chosen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if verbose and (step % 20 == 0 or step == steps):
                print(f"[cascade-adapt {target_id}] step {step:3d}/{steps} loss={loss.item():.4f}")
    finally:
        runtime.mode = saved_mode
        runtime.cascade_slot = saved_slot
        runtime.cascade_threshold = saved_thr
    return target


@torch.no_grad()
def register_cascade_keys(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    prompts: Sequence[str],
    slots: Sequence[int],
    prefixes: Sequence[str] = PREFIX_POOL,
) -> None:
    """Register stage-2 keys from the *post-stage-1* bus state.

    Run ``prompts`` with only the stage-1 cartridge mounted (so it writes its hop-1 answer), while
    capturing the exact per-slot ``S_bus`` that routing sees. The captured banks become the target
    cartridge's ``keys[slot]``, so a single-pass cascade at ``slot`` fires on the state that actually
    occurs after hop 1 — unlike keys registered from hop-2 prompts, whose cosines collapse.
    """
    slots = [int(s) for s in slots]
    saved_mode = runtime.mode
    prev_capture = runtime._capture_slots
    runtime.cascade_slot = None
    runtime.mode = "eval"
    runtime._capture_slots = set(slots)
    runtime.captured_slot_buses = {}
    banks: Dict[int, torch.Tensor] = {}
    try:
        for prompt in prompts:
            for pref in prefixes:
                ids = runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
                runtime.model(input_ids=ids)
        for s in slots:
            captured = runtime.captured_slot_buses.get(s)
            if not captured:
                continue
            bank = torch.cat([t.reshape(-1, t.shape[-1]) for t in captured], dim=0)
            banks[s] = F.normalize(bank.float(), dim=-1).to(runtime.device)
            cartridge.keys[s] = banks[s]
        cartridge.manifest["cascade_key_slots"] = slots
        cartridge.manifest["n_cascade_keys"] = int(
            sum(cartridge.keys[s].shape[0] for s in slots if s in cartridge.keys)
        )
    finally:
        runtime._capture_slots = prev_capture
        runtime.captured_slot_buses = {}
        runtime.mode = saved_mode
    return banks


def _adaptive_threshold(
    sims: torch.Tensor,
    margin: float = 0.25,
    floor: float = 0.50,
    ceiling: float = 0.75,
) -> float:
    """Maps a neutral-similarity sample to a gate threshold above its 95th percentile."""
    p95 = float(torch.quantile(sims.reshape(-1), 0.95).item())
    return min(ceiling, max(floor, p95 + margin))


def _relative_threshold(
    sims: torch.Tensor,
    margin_z: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Standardizes a neutral-similarity sample into a portable z-score gate.

    Returns ``(raw_threshold, mu, sigma, z_threshold)``. The raw threshold is host-specific
    (``mu + z_threshold * sigma``) and is what routing compares against, while ``z_threshold``
    is portable: a new host only needs its own *unlabeled* neutral sample to recompute the raw
    floor. This is the whole point of relative calibration — it removes the host-specific
    similarity scale/offset that breaks absolute floors on transfer.
    """
    flat = sims.reshape(-1).float()
    mu = float(flat.mean().item())
    sigma = float(flat.std(unbiased=False).clamp_min(1e-6).item())
    z = (flat - mu) / sigma
    z_thr = float(torch.quantile(z, 0.95).item()) + float(margin_z)
    raw = min(0.99, max(0.0, mu + z_thr * sigma))
    return raw, mu, sigma, z_thr


@torch.no_grad()
def _collect_neutral_sim_samples(
    runtime: ONBRuntime,
    texts: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Per-cartridge max-key similarities over neutral texts (no labels)."""
    saved_mode = runtime.mode
    runtime.mode = "off"
    entry_layer = runtime.profile.slots[0].layer_idx
    key_banks, key_centers = runtime._key_banks_and_centers()
    neutral_banks = runtime._neutral_banks()
    margins = runtime.contrastive_margins
    sims_per: Dict[str, List[torch.Tensor]] = {mid: [] for mid in key_banks}
    try:
        if not key_banks:
            return {}

        def sim_hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            query_base = F.normalize(runtime.encode_bus(h, slot_idx=0), dim=-1)
            for mid, k_mat in key_banks.items():
                query = query_base
                bank = F.normalize(k_mat, dim=-1)
                center = key_centers.get(mid)
                if center is not None:
                    query = query - center
                    bank = bank - center
                query = F.normalize(query, dim=-1)
                sim = torch.matmul(query, F.normalize(bank, dim=-1).T).max(dim=-1).values
                lam = margins.get(mid, 0.0)
                if lam and mid in neutral_banks:
                    nb = F.normalize(neutral_banks[mid], dim=-1)
                    if center is not None:
                        nb = nb - center
                    nb = F.normalize(nb, dim=-1)
                    sim = sim - float(lam) * torch.matmul(query, nb.T).max(dim=-1).values
                sims_per[mid].append(sim.reshape(-1))

        h_handle = get_hidden_layers(runtime.model)[entry_layer].register_forward_hook(sim_hook)
        try:
            for txt in (texts or CALIBRATION_TEXTS[:12]):
                enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
                runtime.model(**enc)
        finally:
            h_handle.remove()
        return {mid: torch.cat(v) for mid, v in sims_per.items() if v}
    finally:
        runtime.mode = saved_mode


@torch.no_grad()
def measure_sim_stats(
    runtime: ONBRuntime,
    texts: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Measures each cartridge's neutral-similarity ``(mu, sigma)`` on the *current* host."""
    sims_per = _collect_neutral_sim_samples(runtime, texts=texts)
    stats: Dict[str, Tuple[float, float]] = {}
    for mid, sims in sims_per.items():
        flat = sims.reshape(-1).float()
        stats[mid] = (
            float(flat.mean().item()),
            float(flat.std(unbiased=False).clamp_min(1e-6).item()),
        )
    runtime.sim_stats = stats
    return stats


@torch.no_grad()
def apply_relative_thresholds(
    runtime: ONBRuntime,
    texts: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Re-applies portable z-score thresholds using the current host's neutral statistics.

    Each cartridge carries ``manifest['sim_threshold_z']`` from its calibration host. On a new
    host we only need an unlabeled neutral sample to recompute the raw floor
    (``mu_new + z_threshold * sigma_new``), which is the zero-label cross-host calibration path.
    """
    stats = measure_sim_stats(runtime, texts=texts)
    thresholds: Dict[str, float] = {}
    for mid, (mu, sigma) in stats.items():
        z_thr = runtime.sim_z_thresholds.get(mid)
        if z_thr is None and mid in runtime.cartridges:
            z_thr = runtime.cartridges[mid].manifest.get("sim_threshold_z")
        if z_thr is None:
            continue
        thresholds[mid] = min(0.99, max(0.0, mu + float(z_thr) * sigma))
    runtime.sim_thresholds = thresholds
    return thresholds


@torch.no_grad()
def auto_calibrate_threshold(
    runtime: ONBRuntime,
    per_cartridge: bool = False,
    margin: float = 0.25,
    floor: Optional[float] = None,
    ceiling: float = 0.75,
    relative: bool = False,
    margin_z: float = 1.0,
):
    """Calibrates a gate floor from neutral S_bus similarities.

    With ``per_cartridge=True`` each cartridge receives its own threshold (stored on the
    runtime and in ``manifest.json``), so a cartridge whose keys are a poor absolute match
    on a new host is not silently disabled by a shared global floor.

    With ``relative=True`` the gate is placed in *z-score* space per cartridge
    (``z = (sim - mu) / sigma``) and the portable ``sim_threshold_z`` is stored in the
    manifest. The returned/raw thresholds are still ``mu + z * sigma`` so routing is unchanged;
    call :func:`apply_relative_thresholds` on a new host to reuse the portable z floor with only
    an unlabeled neutral sample.
    """
    saved_mode = runtime.mode
    sims_per = _collect_neutral_sim_samples(runtime)

    if relative:
        thresholds: Dict[str, float] = {}
        runtime.sim_stats = {}
        runtime.sim_z_thresholds = {}
        for mid, sims in sims_per.items():
            raw, mu, sigma, z_thr = _relative_threshold(sims, margin_z=margin_z)
            thresholds[mid] = raw
            runtime.sim_stats[mid] = (mu, sigma)
            runtime.sim_z_thresholds[mid] = z_thr
            if mid in runtime.cartridges:
                runtime.cartridges[mid].manifest["sim_threshold"] = round(raw, 4)
                runtime.cartridges[mid].manifest["sim_threshold_z"] = round(z_thr, 4)
        runtime.sim_thresholds = thresholds
        runtime.mode = saved_mode
        return thresholds

    if not sims_per:
        return {} if per_cartridge else runtime.sim_threshold

    if per_cartridge:
        lo = 0.50 if floor is None else floor
        thresholds = {
            mid: _adaptive_threshold(sims, margin=margin, floor=lo, ceiling=ceiling)
            for mid, sims in sims_per.items()
        }
        runtime.sim_thresholds = thresholds
        for mid, thr in thresholds.items():
            if mid in runtime.cartridges:
                runtime.cartridges[mid].manifest["sim_threshold"] = round(thr, 4)
        runtime.mode = saved_mode
        return thresholds

    lo = 0.60 if floor is None else floor
    all_sims = torch.cat(list(sims_per.values()))
    runtime.sim_threshold = _adaptive_threshold(all_sims, margin=margin, floor=lo, ceiling=ceiling)
    runtime.sim_thresholds = {}
    runtime.mode = saved_mode
    return runtime.sim_threshold
