"""Decisive 3-hop register-chain experiment: generalization vs memorization.

Question: does the canonical register ABI compose across *three* hops and generalize to HELD-OUT
combinations, or is it a per-example lookup?

Design
------
* Three solo cartridges (all facts): h1 entity->country, h2 country->code, h3 code->key.
* Orchestrated single-pass chain (n_slots=6): h1 @ slots 0..2 writes reg1 (post-delta) at slot 2;
  h2 @ slots 3..4 reads reg1 and writes reg2 at slot 4; h3 @ slot 5 reads reg2 and emits the key.
* All *composition* parameters (writer1, h2 reader, writer2, h3 reader) are trained on a TRAIN
  split of composed prompts only, then evaluated on TRAIN vs HELD-OUT prompts.
    - TRAIN high + HELD-OUT ~0  => memorization (lookup table).
    - TRAIN high + HELD-OUT high => genuine compositional generalization.
* ``ONB_READER_MODE=linear`` uses the rank-limited ``reg_down`` port; ``codebook`` uses the
  indexed key/value table (``onb/codebook.py``), whose address space is ``ONB_CODEBOOK_SIZE``.
* ``ONB_SECOND_HOST`` re-seats the same cartridges on a second host (e.g. 0.5B -> 1.5B) and repeats
  the train/held-out fit, measuring cross-host portability.

Env: ONB_N, ONB_SPLIT, ONB_STEPS_{A,B,C}, ONB_CE_STEPS, ONB_WRITER_STEPS, ONB_READER_STEPS,
ONB_READER_LR, ONB_READER_MODE, ONB_CODEBOOK_SIZE, ONB_SECOND_HOST.
"""

import faulthandler
import importlib.util
import os
import random

import torch
import torch.nn.functional as F

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import composed_two_hop_accuracy
from onb.trainer import (
    adapt_cartridge,
    auto_calibrate_threshold,
    register_cartridge_keys,
)

_ABI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_register_abi.py")
_s = importlib.util.spec_from_file_location("abi_helpers", _ABI)
abi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(abi)
pp = abi.pp

ENTITIES = [
    'Vaelor', 'Kaelen', 'Zorath', 'Lyris', 'Draven', 'Nyssa',
    'Torin', 'Selene', 'Galen', 'Mirek', 'Astrid', 'Corvus',
    'Riven', 'Thalia', 'Oberon', 'Isolde', 'Magnus', 'Seraph',
    'Valen', 'Orin', 'Kael', 'Dax', 'Nova', 'Eira',
    'Fable', 'Oren', 'Yara', 'Bram', 'Caelum', 'Darian',
    'Elara', 'Fenris', 'Garrick', 'Helena', 'Ivar', 'Jorah',
    'Kira', 'Lucian', 'Maeve', 'Nadir', 'Orla', 'Percival',
    'Quinn', 'Rowan', 'Soren', 'Tessa', 'Ulric', 'Vesper',
    'Wren', 'Xander', 'Yvonne', 'Zane', 'Alaric', 'Briar',
    'Cato', 'Della',
]
KEY_WORDS = [
    ' Iron', ' Steel', ' Glass', ' Sand', ' Dust', ' Ash',
    ' Snow', ' Rain', ' Stone', ' River', ' Cloud', ' Storm',
    ' Flame', ' Frost', ' Light', ' Shadow', ' Thorn', ' Spark',
    ' Ember', ' Coral', ' Pearl', ' Amber', ' Slate', ' Copper',
    ' Bronze', ' Cream', ' Peach', ' Plum', ' Rose', ' Mint',
    ' Jade', ' Ruby', ' Coal', ' Clay', ' Moss', ' Reed',
    ' Vine', ' Fern', ' Pine', ' Oak', ' Birch', ' Maple',
    ' Flint', ' Granite', ' Marble', ' Quartz', ' Onyx', ' Opal',
    ' Topaz', ' Garnet', ' Cobalt', ' Cinder', ' Dusk', ' Dawn',
    ' Tide', ' Gale',
]

H1, H2, H3 = "org.onb.homeland", "org.onb.vaultcode", "org.onb.keyring"
S1W, S2W, H2_START, H3_START = 2, 4, 3, 5


def _env(name, default):
    return os.environ.get(name, str(default))


def _batched(tok, prompts, device):
    old = tok.padding_side
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    pos = enc["attention_mask"].cumsum(-1) - 1
    pos.masked_fill_(enc["attention_mask"] == 0, 0)
    enc["position_ids"] = pos
    tok.padding_side = old
    return enc


def _ce_solo(rt, cart, facts, steps, lr, device):
    rt.stage_schedule = None
    rt.register_writers = None
    rt.register_write_after_delta = False
    rt.cascade_slot = None
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = -1.0, {}
    for p in cart.slot_mlps.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(list(cart.slot_mlps.parameters()), lr=lr)
    tids = [rt.tokenizer.encode(t, add_special_tokens=False)[0] for _, t in facts]
    for step in range(1, steps + 1):
        opt.zero_grad()
        total = 0.0
        for (prompt, _), tid in zip(facts, tids):
            enc = rt.tokenizer(prompt, return_tensors="pt").to(device)
            logits = rt.model(**enc).logits[0, -1, :]
            total = total + F.cross_entropy(logits, torch.tensor(tid, device=device))
        loss = total / len(facts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(cart.slot_mlps.parameters()), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps:
            print(f"  [ce-solo {cart.module_id}] step {step:3d} loss={loss.item():.4f}")
    for p in cart.slot_mlps.parameters():
        p.requires_grad_(False)


def _orchestrate(rt, two_hop=False):
    rt.register_write_after_delta = True
    rt.register_read_from_slot = H2_START
    rt.mode = "eval"
    if two_hop:
        rt.stage_schedule = [(0, [H1]), (H2_START, [H2])]
        rt.register_writers = [(S1W, H1)]
    else:
        rt.stage_schedule = [(0, [H1]), (H2_START, [H2]), (H3_START, [H3])]
        rt.register_writers = [(S1W, H1), (S2W, H2)]


def _train_writer(rt, head, prompts, specs, steps, lr):
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    enc = _batched(rt.tokenizer, prompts, rt.device)
    for step in range(1, steps + 1):
        opt.zero_grad()
        rt.model(**enc)
        reg = rt.register
        assert reg is not None, "writer did not fire; check stage schedule/gates"
        loss = 1.0 - F.cosine_similarity(reg.float(), specs.float(), dim=-1).mean()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps:
            cos = F.cosine_similarity(reg.detach().float(), specs.float(), dim=-1).mean().item()
            print(f"    [writer] step {step:3d} cos={cos:.3f}")
    for p in head.parameters():
        p.requires_grad_(False)


def _train_reader(rt, cart, params, prompts, targets, steps, lr):
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    enc = _batched(rt.tokenizer, prompts, rt.device)
    tgt = torch.tensor(targets, device=rt.device)
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = F.cross_entropy(rt.model(**enc).logits[:, -1, :], tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0 or step == steps:
            print(f"    [reader] step {step:3d} loss={loss.item():.4f}")
    for p in params:
        p.requires_grad_(False)


def _acc(rt, cases):
    ok = 0
    for prompt, target in cases:
        pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(cases))


def _reset_routing(rt):
    rt.stage_schedule = None
    rt.register_writers = None
    rt.register_write_after_delta = False
    rt.cascade_slot = None
    rt.cascade_union = rt.cascade_require_entry = False
    rt.register_writer_id = rt.compose_writer_id = None
    rt._active_gates, rt._active_modes = {}, {}


def _build_prefix(rt, train, steps_w, steps_r, reader_lr):
    """Fit writer1 -> h2 reader -> writer2 on the TRAIN split only (host reuse across readers)."""
    h1, h2, h3 = rt.cartridges[H1], rt.cartridges[H2], rt.cartridges[H3]
    for cart in (h1, h2, h3):
        for p in cart.slot_mlps.parameters():
            p.requires_grad_(False)
        if cart.register_head is not None:
            for p in cart.register_head.parameters():
                p.requires_grad_(False)
    prompts3 = [p for p, _ in train["composed3"]]
    prompts2 = [p for p, _ in train["composed2"]]
    country_specs = torch.cat(
        [abi.spec_register(rt, f" {c}", S1W) for _, c, _, _ in train["triples"]], dim=0)
    code_specs = torch.cat(
        [abi.spec_register(rt, cd, S2W) for _, _, cd, _ in train["triples"]], dim=0)

    # 1) writer1: h1 publishes the country register at slot S1W (schedule h1 only so it is not
    # overwritten by writer2 later in the same forward).
    _orchestrate(rt, two_hop=True)
    _train_writer(rt, h1.register_head, prompts3, country_specs, steps_w, 1e-2)

    # 2) h2 reader: consume reg1 and reproduce the country->code hop (CE on 2-hop prompts).
    _orchestrate(rt, two_hop=True)
    h2_reader = [h2.slot_mlps[str(s)].reg_down.weight for s in range(H2_START, 6)
                 if h2.slot_mlps[str(s)].reg_down is not None]
    h2_tgt = [rt.tokenizer.encode(cd, add_special_tokens=False)[0] for _, _, cd, _ in train["triples"]]
    _train_reader(rt, h2, h2_reader, prompts2, h2_tgt, steps_r, reader_lr)

    # 3) writer2: h2 publishes the code register at slot S2W from its post-delta state.
    _orchestrate(rt, two_hop=False)
    _train_writer(rt, h2.register_head, prompts3, code_specs, steps_w, 1e-2)


def _reader_params(h3, mode, scope):
    if scope == "full":
        params = []
        for s in range(H3_START, 6):
            params += [p for p in h3.slot_mlps[str(s)].parameters()]
        return params
    if mode == "codebook":
        params = []
        for s in range(H3_START, 6):
            cb = h3.slot_mlps[str(s)].codebook
            if cb is not None:
                params += [cb.keys, cb.values]
        return params
    return [h3.slot_mlps[str(s)].reg_down.weight for s in range(H3_START, 6)
            if h3.slot_mlps[str(s)].reg_down is not None]


def _init_codebook_from_registers(rt, h3, train):
    """Seed the codebook addresses with the TRAIN reg2 vectors (a fair lookup-table baseline)."""
    _orchestrate(rt, two_hop=False)
    prompts = [p for p, _ in train["composed3"]]
    enc = _batched(rt.tokenizer, prompts, rt.device)
    with torch.no_grad():
        rt.model(**enc)
        reg = rt.register
    cb = h3.slot_mlps[str(H3_START)].codebook
    n = min(cb.size, reg.shape[0])
    with torch.no_grad():
        cb.keys[:n].copy_(F.normalize(reg.float(), dim=-1)[:n])


def _train_h3(rt, mode, train, steps_r, reader_lr, scope="port"):
    """Fit the final (h3) reader on the TRAIN split; caller has enabled the desired port."""
    h3 = rt.cartridges[H3]
    for p in h3.slot_mlps.parameters():
        p.requires_grad_(False)
    _orchestrate(rt, two_hop=False)
    prompts3 = [p for p, _ in train["composed3"]]
    if mode == "codebook":
        _init_codebook_from_registers(rt, h3, train)
    h3_params = _reader_params(h3, mode, scope)
    h3_tgt = [rt.tokenizer.encode(k, add_special_tokens=False)[0] for _, _, _, k in train["triples"]]
    print(f"    [h3 {mode} scope={scope}] trainable tensors={len(h3_params)}", flush=True)
    _train_reader(rt, h3, h3_params, prompts3, h3_tgt, steps_r, reader_lr)


def evaluate(rt, train, held, label):
    _orchestrate(rt, two_hop=False)
    tr = _acc(rt, train["composed3"])
    ho = _acc(rt, held["composed3"])
    print(f"[{label}] 3-hop composed: TRAIN={tr*100:5.1f}% | HELD-OUT={ho*100:5.1f}%")
    return tr, ho


def main():
    faulthandler.dump_traceback_later(600, repeat=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)

    countries = [c for c in abi.COUNTRIES if len(tok.encode(" " + c, add_special_tokens=False)) == 1]
    codes = [c for c in abi.CODES if len(tok.encode(c, add_special_tokens=False)) == 1]
    keys = [k for k in KEY_WORDS if len(tok.encode(k, add_special_tokens=False)) == 1]
    split_mode = _env("ONB_SPLIT_MODE", "shared")

    if split_mode == "shared":
        # Held-out = a NEW entity over the SAME country/code/key atoms (isolates pair
        # generalization from unseen-atom difficulty).
        n_chains = min(int(_env("ONB_CHAINS", 16)), len(countries), len(codes), len(keys),
                       len(ENTITIES) // 2)
        chains = [(countries[i], codes[i], keys[i]) for i in range(n_chains)]
        all_triples = []
        for i, (c, cd, k) in enumerate(chains):
            all_triples.append((ENTITIES[2 * i], c, cd, k))
            all_triples.append((ENTITIES[2 * i + 1], c, cd, k))
        facts1 = [(f"The homeland of {e} is", f" {c}") for e, c, _, _ in all_triples]
        facts2 = [(f"The vault code for {c} is", cd) for c, cd, _ in chains]
        facts3 = [(f"The key for {cd} is", k) for _, cd, k in chains]
        tr_triples = [t for j, t in enumerate(all_triples) if j % 2 == 0]
        ho_triples = [t for j, t in enumerate(all_triples) if j % 2 == 1]

        def pack(ts):
            return {
                "triples": ts,
                "composed2": [(f"The homeland of {e} has vault code", cd) for e, _, cd, _ in ts],
                "composed3": [(f"The homeland of {e} has vault code with key", k) for e, _, _, k in ts],
            }

        train, held = pack(tr_triples), pack(ho_triples)
        print(f"=== 3-hop chain (shared atoms): {n_chains} chains x 2 entities, device={device} ===")
        print(f"    split: train={len(tr_triples)} heldout={len(ho_triples)} (same atoms, new entity)")
    else:
        n = min(int(_env("ONB_N", 24)), len(ENTITIES), len(countries), len(codes), len(keys))
        triples = [(ENTITIES[i], countries[i], codes[i], keys[i]) for i in range(n)]
        facts1 = [(f"The homeland of {e} is", f" {c}") for e, c, _, _ in triples]
        facts2 = [(f"The vault code for {c} is", cd) for _, c, cd, _ in triples]
        facts3 = [(f"The key for {cd} is", k) for _, _, cd, k in triples]
        idx = list(range(n))
        random.Random(0).shuffle(idx)
        n_train = max(1, min(n - 1, int(round(float(_env("ONB_SPLIT", 0.7)) * n)))) if n > 1 else n
        tr_idx, ho_idx = sorted(idx[:n_train]), sorted(idx[n_train:])

        def subset(idxs):
            ts = [triples[i] for i in idxs]
            return {
                "triples": ts,
                "composed2": [(f"The homeland of {e} has vault code", cd) for e, _, cd, _ in ts],
                "composed3": [(f"The homeland of {e} has vault code with key", k) for e, _, _, k in ts],
            }

        train, held = subset(tr_idx), subset(ho_idx)
        print(f"=== 3-hop chain: N={n}, device={device} ===")
        print(f"    split: train={len(tr_idx)} heldout={len(ho_idx)} (held-out atoms)")

    k_kernel = int(_env("ONB_K", 64))
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=k_kernel, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    steps_a = int(_env("ONB_STEPS_A", 200))
    steps_b = int(_env("ONB_STEPS_B", 200))
    steps_c = int(_env("ONB_STEPS_C", 200))
    ce_steps = int(_env("ONB_CE_STEPS", 100))
    ce_lr = float(_env("ONB_CE_LR", 1e-3))
    mode = _env("ONB_READER_MODE", "linear")
    cb_size = int(_env("ONB_CODEBOOK_SIZE", 0)) or max(1, len(train["triples"]))
    steps_w = int(_env("ONB_WRITER_STEPS", 150))
    steps_r = int(_env("ONB_READER_STEPS", 200))
    reader_lr = float(_env("ONB_READER_LR", 2e-3))
    reader_scope = _env("ONB_READER_SCOPE", "port")

    h1 = train_cartridge(rt, H1, facts1, rank=128, steps=steps_a, lr=3e-3, verbose=False)
    rt.unmount(H1)
    h2 = train_cartridge(rt, H2, facts2, rank=128, steps=steps_b, lr=3e-3, verbose=False)
    rt.unmount(H2)
    h3 = train_cartridge(rt, H3, facts3, rank=128, steps=steps_c, lr=3e-3, verbose=False)
    rt.unmount(H3)

    print("[phase] solo CE fine-tune", flush=True)
    for cart, facts in ((h1, facts1), (h2, facts2), (h3, facts3)):
        rt.mount(cart)
        _ce_solo(rt, cart, facts, ce_steps, ce_lr, device)
        rt.unmount(cart.module_id)

    print("[phase] registering keys", flush=True)
    for cart, facts in ((h1, facts1), (h2, facts2), (h3, facts3)):
        rt.mount(cart)
        register_cartridge_keys(rt, cart, facts)
    print("[phase] calibrating thresholds", flush=True)
    auto_calibrate_threshold(rt)
    _reset_routing(rt)
    for cart, facts, name in ((h1, facts1, "A"), (h2, facts2, "B"), (h3, facts3, "C")):
        for mid in (H1, H2, H3):
            if mid != cart.module_id:
                rt.unmount(mid)
        if cart.module_id not in rt.cartridges:
            rt.mount(cart)
        rt.sim_threshold, rt.sim_thresholds = -1.0, {}
        print(f"[solo {name}] {_acc(rt, facts)*100:5.1f}%")
    # re-mount everything for composition
    for cart in (h1, h2, h3):
        if cart.module_id not in rt.cartridges:
            rt.mount(cart)
    print("[phase] solo eval done", flush=True)

    h1.enable_register_writer()
    h2.enable_register_writer()
    h2.enable_register_reader()
    auto_calibrate_threshold(rt)

    def run_readers(rt, tag):
        print(f"[phase] {tag}: fitting writer1/h2-reader/writer2", flush=True)
        _build_prefix(rt, train, steps_w, steps_r, reader_lr)
        out = {}
        if mode in ("linear", "both"):
            print(f"[phase] {tag}: fitting linear h3 reader", flush=True)
            h3.enable_register_reader()
            _train_h3(rt, "linear", train, steps_r, reader_lr, reader_scope)
            out["linear"] = evaluate(rt, train, held, f"{tag} linear")
        if mode in ("codebook", "both"):
            print(f"[phase] {tag}: fitting codebook h3 reader", flush=True)
            h3.enable_register_reader(codebook_size=cb_size)
            _train_h3(rt, "codebook", train, steps_r, reader_lr, reader_scope)
            out["codebook"] = evaluate(rt, train, held, f"{tag} codebook")
        return out

    res_a = run_readers(rt, "hostA")

    res_b = {}
    second = os.environ.get("ONB_SECOND_HOST")
    if second:
        ref = {k: v.detach().float().cpu() for k, v in prof.reference_anchors.items()}
        rt.detach()
        del rt, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tok_b, model_b = pp.load_frozen(second, device)
        prof_b = calibrate_host(model_b, tok_b, device, "second-host", k_kernel=k_kernel,
                                k_bus=256, n_slots=6, reference_anchors=ref)
        print(f"=== cross-host {second} alignment_cos={prof_b.alignment_cos} ===")
        rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25)
        facts_by_mid = {H1: facts1, H2: facts2, H3: facts3}
        for cart in (h1, h2, h3):
            rt_b.mount(cart)
            register_cartridge_keys(rt_b, cart, facts_by_mid[cart.module_id])
            adapt_cartridge(rt_b, cart, facts_by_mid[cart.module_id],
                            steps=30, lr=5e-3, verbose=False)
        auto_calibrate_threshold(rt_b, per_cartridge=True)
        res_b = run_readers(rt_b, "hostB")

    print("\n=== summary ===")
    for tag, res in (("hostA", res_a), ("hostB", res_b)):
        for m, (tr, ho) in res.items():
            print(f"{tag} {m}: TRAIN={tr*100:.1f}% HELD-OUT={ho*100:.1f}%")
    print("HELD-OUT >> 0 => compositional generalization; HELD-OUT ~ 0 => lookup/memorization.")
    faulthandler.cancel_dump_traceback_later()

if __name__ == "__main__":
    main()
