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
* ``ONB_VARIANTS``/``ONB_TRAIN_VARIANTS`` give each atom several surface entities: composition
  heads see ``train_variants`` of them (invariance pressure) and are tested on a never-composed
  entity. ``ONB_CONSISTENCY`` adds a within-atom variance penalty on the writer.
* kNN controls: ``kNN(register)`` shows the composed register is content-addressed (not a
  surface shortcut); ``kNN(entity)`` is the surface-only baseline (expect ~chance).

Env: ONB_N, ONB_SPLIT, ONB_SPLIT_MODE, ONB_CHAINS, ONB_VARIANTS, ONB_TRAIN_VARIANTS,
ONB_CONSISTENCY, ONB_STEPS_{A,B,C}, ONB_CE_STEPS, ONB_WRITER_STEPS, ONB_READER_STEPS,
ONB_READER_LR, ONB_READER_MODE, ONB_READER_SCOPE, ONB_CODEBOOK_SIZE, ONB_SECOND_HOST.
"""

import faulthandler
import gc
import importlib.util
import os
import random

import torch
import torch.nn.functional as F

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.workspace import (
    train_program_port, program_predict, train_halt, reason_program,
    train_step_spec, program_diagnostics, program_with_swap,
)
from onb.cartridge import load_nmod, save_nmod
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


def _train_writer(rt, head, prompts, specs, steps, lr, groups=None, consistency=0.0, tag="writer"):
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
        pen = reg.new_zeros(())
        if consistency and groups is not None:
            uniq = torch.unique(groups)
            for g in uniq:
                z = reg[groups == g]
                if z.shape[0] > 1:
                    pen = pen + z.var(dim=0, unbiased=False).mean()
            pen = pen / max(1, uniq.numel())
            loss = loss + consistency * pen
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps:
            cos = F.cosine_similarity(reg.detach().float(), specs.float(), dim=-1).mean().item()
            extra = f" var={pen.item():.4f}" if consistency else ""
            print(f"    [{tag}] step {step:3d} cos={cos:.3f}{extra}")
    for p in head.parameters():
        p.requires_grad_(False)


def _train_reader(rt, cart, params, prompts, targets, steps, lr, prompts_alt=None):
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    enc = _batched(rt.tokenizer, prompts, rt.device)
    enc_alt = _batched(rt.tokenizer, prompts_alt, rt.device) if prompts_alt else None
    tgt = torch.tensor(targets, device=rt.device)
    for step in range(1, steps + 1):
        opt.zero_grad()
        batch = enc_alt if (enc_alt is not None and step % 2 == 1) else enc
        loss = F.cross_entropy(rt.model(**batch).logits[:, -1, :], tgt)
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
    rt.mode = "eval"
    rt.stage_schedule = None
    rt.register_writers = None
    rt.register_write_after_delta = False
    rt.cascade_slot = None
    rt.cascade_union = rt.cascade_require_entry = False
    rt.register_writer_id = rt.compose_writer_id = None
    rt._active_gates, rt._active_modes = {}, {}


def _build_prefix(rt, train, steps_w, steps_r, reader_lr, consistency=0.0, mask_entity=False):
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
    alt2 = alt3 = None
    if mask_entity:
        # Entity-masked variants: the answer can only come from the register, not the surface entity.
        alt2 = ["The homeland of it has vault code"] * len(train["triples"])
        alt3 = ["The homeland of it has vault code with key"] * len(train["triples"])
    groups = None if train.get("groups") is None else torch.tensor(train["groups"], device=rt.device)
    country_specs = torch.cat(
        [abi.spec_register(rt, f" {c}", S1W) for _, c, _, _ in train["triples"]], dim=0)
    code_specs = torch.cat(
        [abi.spec_register(rt, cd, S2W) for _, _, cd, _ in train["triples"]], dim=0)

    # 1) writer1: h1 publishes the country register at slot S1W (schedule h1 only so it is not
    # overwritten by writer2 later in the same forward).
    _orchestrate(rt, two_hop=True)
    _train_writer(rt, h1.register_head, prompts3, country_specs, steps_w, 1e-2,
                  groups=groups, consistency=consistency, tag="writer1")

    # 2) h2 reader: consume reg1 and reproduce the country->code hop (CE on 2-hop prompts).
    _orchestrate(rt, two_hop=True)
    h2_reader = [h2.slot_mlps[str(s)].reg_down.weight for s in range(H2_START, 6)
                 if h2.slot_mlps[str(s)].reg_down is not None]
    h2_tgt = [rt.tokenizer.encode(cd, add_special_tokens=False)[0] for _, _, cd, _ in train["triples"]]
    _train_reader(rt, h2, h2_reader, prompts2, h2_tgt, steps_r, reader_lr, prompts_alt=alt2)

    # 3) writer2: h2 publishes the code register at slot S2W from its post-delta state.
    _orchestrate(rt, two_hop=False)
    _train_writer(rt, h2.register_head, prompts3, code_specs, steps_w, 1e-2,
                  groups=groups, consistency=consistency, tag="writer2")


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


def _train_h3(rt, mode, train, steps_r, reader_lr, scope="port", mask_entity=False):
    """Fit the final (h3) reader on the TRAIN split; caller has enabled the desired port."""
    h3 = rt.cartridges[H3]
    for p in h3.slot_mlps.parameters():
        p.requires_grad_(False)
    _orchestrate(rt, two_hop=False)
    prompts3 = [p for p, _ in train["composed3"]]
    alt3 = (["The homeland of it has vault code with key"] * len(train["triples"])
            if mask_entity else None)
    if mode == "codebook":
        _init_codebook_from_registers(rt, h3, train)
    if mode == "logit":
        h3_params = list(rt.logit_port.parameters())
    else:
        h3_params = _reader_params(h3, mode, scope)
    h3_tgt = [rt.tokenizer.encode(k, add_special_tokens=False)[0] for _, _, _, k in train["triples"]]
    print(f"    [h3 {mode} scope={scope}] trainable tensors={len(h3_params)}", flush=True)
    _train_reader(rt, h3, h3_params, prompts3, h3_tgt, steps_r, reader_lr, prompts_alt=alt3)


def evaluate(rt, train, held, label):
    _orchestrate(rt, two_hop=False)
    tr = _acc(rt, train["composed3"])
    ho = _acc(rt, held["composed3"])
    print(f"[{label}] 3-hop composed: TRAIN={tr*100:5.1f}% | HELD-OUT={ho*100:5.1f}%")
    return tr, ho


def _register_matrix(rt, cases):
    _orchestrate(rt, two_hop=False)
    enc = _batched(rt.tokenizer, [p for p, _ in cases], rt.device)
    with torch.no_grad():
        rt.model(**enc)
        reg = rt.register
    return F.normalize(reg.float(), dim=-1)


def _entity_matrix(rt, cases):
    ids = [rt.tokenizer.encode(e, add_special_tokens=False)[0] for e, _, _, _ in cases]
    with torch.no_grad():
        emb = rt.model.get_input_embeddings().weight[torch.tensor(ids, device=rt.device)].float()
    return F.normalize(emb, dim=-1)


def knn_controls(rt, train, held, label):
    """Content-address control + surface-only baseline.

    kNN(register): the composition works iff held-out reg2 lands on the same atom's train reg2
    (content addressing).  kNN(entity): nearest train *entity* token embedding is a surface-only
    shortcut; if the chain were exploiting surface similarity this would succeed instead.
    """
    def knn(tr_x, ho_x):
        idx = (ho_x @ tr_x.T).argmax(-1).tolist()
        keys_tr = [k for *_, k in train["triples"]]
        keys_ho = [k for *_, k in held["triples"]]
        return sum(keys_tr[i] == kh for i, kh in zip(idx, keys_ho)) / max(1, len(keys_ho))

    acc_reg = knn(_register_matrix(rt, train["composed3"]), _register_matrix(rt, held["composed3"]))
    acc_ent = knn(_entity_matrix(rt, train["triples"]), _entity_matrix(rt, held["triples"]))
    print(f"[control {label}] kNN(register)={acc_reg*100:5.1f}% | kNN(entity)={acc_ent*100:5.1f}%")
    return acc_reg, acc_ent


def _reg_cos(rt, split, slot, text_of):
    _orchestrate(rt, two_hop=(slot == S1W))
    enc = _batched(rt.tokenizer, [p for p, _ in split["composed3"]], rt.device)
    with torch.no_grad():
        rt.model(**enc)
        reg = rt.register.float()
    specs = torch.cat([abi.spec_register(rt, text_of(t), slot) for t in split["triples"]], 0).float()
    cos = F.cosine_similarity(F.normalize(reg, dim=-1), F.normalize(specs, dim=-1), dim=-1)
    return cos


def stage_diagnostics(rt, split, label):
    """Localize where held-out entity identity leaks: reg1, h2 read, reg2, h3 read."""
    c1 = _reg_cos(rt, split, S1W, lambda t: f" {t[1]}")
    code_acc = _acc(rt, split["composed2"])
    c2 = _reg_cos(rt, split, S2W, lambda t: t[2])
    key_acc = _acc(rt, split["composed3"])
    print(f"[diag {label}] reg1_cos={c1.mean():.3f} (>0.9={100*(c1>0.9).float().mean():4.0f}%) | "
          f"h2 code={code_acc*100:5.1f}% | reg2_cos={c2.mean():.3f} "
          f"(>0.9={100*(c2>0.9).float().mean():4.0f}%) | h3 key={key_acc*100:5.1f}%")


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
        # generalization from unseen-atom difficulty). With ONB_VARIANTS>2 the composition heads
        # see the atom with several surface entities (invariance pressure) and are tested on an
        # entity never used for composition; the solo h1 still stores *all* entities.
        variants = max(2, int(_env("ONB_VARIANTS", 2)))
        train_variants = max(1, min(variants - 1, int(_env("ONB_TRAIN_VARIANTS", variants - 1))))
        n_chains = min(int(_env("ONB_CHAINS", 16)), len(countries), len(codes), len(keys),
                       len(ENTITIES) // variants)
        chains = [(countries[i], codes[i], keys[i]) for i in range(n_chains)]
        all_triples, atom_groups = [], []
        for v in range(variants):
            for i, (c, cd, k) in enumerate(chains):
                all_triples.append((ENTITIES[v * n_chains + i], c, cd, k))
                atom_groups.append(i)
        facts1 = [(f"The homeland of {e} is", f" {c}") for e, c, _, _ in all_triples]
        facts2 = [(f"The vault code for {c} is", cd) for c, cd, _ in chains]
        facts3 = [(f"The key for {cd} is", k) for _, cd, k in chains]
        tr_mask = [(j // n_chains) < train_variants for j in range(len(all_triples))]
        tr_triples = [t for t, m in zip(all_triples, tr_mask) if m]
        ho_triples = [t for t, m in zip(all_triples, tr_mask) if not m]
        tr_groups = [g for g, m in zip(atom_groups, tr_mask) if m]

        def pack(ts, groups):
            return {
                "triples": ts,
                "groups": groups,
                "composed2": [(f"The homeland of {e} has vault code", cd) for e, _, cd, _ in ts],
                "composed3": [(f"The homeland of {e} has vault code with key", k) for e, _, _, k in ts],
            }

        train, held = pack(tr_triples, tr_groups), pack(ho_triples, None)
        print(f"=== 3-hop chain (shared atoms): {n_chains} chains x {variants} entities "
              f"(train {train_variants}, held-out {variants - train_variants}), device={device} ===")
        print(f"    split: train={len(tr_triples)} heldout={len(ho_triples)} "
              f"(same atoms, new entity)")
        assert not ({e for e, *_ in tr_triples} & {e for e, *_ in ho_triples}), "entity leak"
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
                "groups": None,
                "composed2": [(f"The homeland of {e} has vault code", cd) for e, _, cd, _ in ts],
                "composed3": [(f"The homeland of {e} has vault code with key", k) for e, _, _, k in ts],
            }

        train, held = subset(tr_idx), subset(ho_idx)
        print(f"=== 3-hop chain: N={n}, device={device} ===")
        print(f"    split: train={len(tr_idx)} heldout={len(ho_idx)} (held-out atoms)")

    k_kernel = int(_env("ONB_K", 64))
    _cart_dir0 = _env("ONB_CART_DIR", "/out/carts")
    _skip0 = _env("ONB_SKIP_TRAIN", "0") not in ("0", "", "false", "False")
    _prof_path = os.path.join(_cart_dir0, "host_profile.pt")
    if _skip0 and os.path.exists(_prof_path):
        prof = torch.load(_prof_path, map_location=device, weights_only=False)
        print(f"[phase] loaded host profile <- {_prof_path}", flush=True)
    else:
        prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=k_kernel,
                              k_bus=256, n_slots=6)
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
    logit_rank = int(_env("ONB_LOGIT_RANK", 64))
    logit_replace = _env("ONB_LOGIT_REPLACE", "0") not in ("0", "", "false", "False")
    ws_on = _env("ONB_WORKSPACE", "0") not in ("0", "", "false", "False")
    ws_rule = _env("ONB_WS_RULE", "addnorm")
    ws_alpha = float(_env("ONB_WS_ALPHA", 0.5))
    ws_steps = int(_env("ONB_WS_STEPS", 200))
    ws_rank = int(_env("ONB_WS_RANK", 64))
    ws_T = [int(x) for x in _env("ONB_WS_T", "1,2,4,8").split(",") if x.strip()]
    consistency = float(_env("ONB_CONSISTENCY", 0.0))
    overwrite = float(_env("ONB_READ_OVERWRITE", 0.0))
    mask_entity = _env("ONB_MASK_ENTITY", "0") not in ("0", "", "false", "False")
    skip_train = _env("ONB_SKIP_TRAIN", "0") not in ("0", "", "false", "False")
    cart_dir = _env("ONB_CART_DIR", "/out/carts")
    rt.register_overwrite = overwrite

    def _ensure_cart(mid, facts, steps, name):
        d = os.path.join(cart_dir, name)
        if skip_train and os.path.exists(os.path.join(d, "manifest.json")):
            cart = load_nmod(d, device)
            print(f"[phase] cache hit {name} <- {d}", flush=True)
            marker = os.path.join(d, "adapted")
            if (_env("ONB_ADAPT_LOADED", "0") not in ("0", "", "false", "False")
                    and not os.path.exists(marker)):
                st = int(_env("ONB_ADAPT_STEPS", "20"))
                rt.mount(cart)
                adapt_cartridge(rt, cart, facts, steps=st, lr=5e-3, verbose=False)
                rt.unmount(cart.module_id)
                save_nmod(cart, d)
                with open(marker, "w") as fh:
                    fh.write("1")
                print(f"[phase] adapted+saved {name} ({st} steps)", flush=True)
            return cart
        print(f"[phase] training {name} (base + ce-solo)", flush=True)
        cart = train_cartridge(rt, mid, facts, rank=128, steps=steps, lr=3e-3, verbose=False)
        rt.unmount(mid)
        rt.mount(cart)
        _ce_solo(rt, cart, facts, ce_steps, ce_lr, device)
        rt.unmount(cart.module_id)
        os.makedirs(d, exist_ok=True)
        save_nmod(cart, d)
        print(f"[phase] saved {name} -> {d}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cart

    h1 = _ensure_cart(H1, facts1, steps_a, "h1")
    h2 = _ensure_cart(H2, facts2, steps_b, "h2")
    h3 = _ensure_cart(H3, facts3, steps_c, "h3")
    if not skip_train:
        os.makedirs(cart_dir, exist_ok=True)
        try:
            torch.save(prof, os.path.join(cart_dir, "host_profile.pt"))
            print(f"[phase] saved host profile -> {cart_dir}/host_profile.pt", flush=True)
        except Exception as e:
            print(f"[phase] profile save skipped: {e}", flush=True)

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
        if os.environ.get("ONB_SOLO_DEBUG") and name == "A":
            for _p, _t in facts[:3]:
                _pred, _ = rt.predict_next_token(_p)
                print(f"  [dbg solo] {_p!r} -> {_pred!r} tgt={_t!r} "
                      f"gates={rt.last_gates} mode={rt.mode}", flush=True)
    # the held-out entity fact IS stored; only the composition heads never saw it
    for mid in (H2, H3):
        rt.unmount(mid)
    if H1 not in rt.cartridges:
        rt.mount(h1)
    rt.sim_threshold, rt.sim_thresholds = -1.0, {}
    ho_facts1 = [(f"The homeland of {e} is", f" {c}") for e, c, _, _ in ho_triples]
    print(f"[solo A held-out] {_acc(rt, ho_facts1)*100:5.1f}%")
    # re-mount everything for composition
    for cart in (h1, h2, h3):
        if cart.module_id not in rt.cartridges:
            rt.mount(cart)
    print("[phase] solo eval done", flush=True)

    h1.enable_register_writer()
    h2.enable_register_writer()
    h2.enable_register_reader(register_only=overwrite > 0)
    auto_calibrate_threshold(rt)

    def run_readers(rt, tag):
        print(f"[phase] {tag}: fitting writer1/h2-reader/writer2", flush=True)
        _build_prefix(rt, train, steps_w, steps_r, reader_lr, consistency, mask_entity)
        knn_controls(rt, train, held, tag)
        stage_diagnostics(rt, train, f"{tag} train")
        stage_diagnostics(rt, held, f"{tag} held")
        out = {}
        if mode in ("linear", "both"):
            print(f"[phase] {tag}: fitting linear h3 reader", flush=True)
            h3.enable_register_reader(register_only=overwrite > 0)
            _train_h3(rt, "linear", train, steps_r, reader_lr, reader_scope, mask_entity)
            out["linear"] = evaluate(rt, train, held, f"{tag} linear")
        if mode in ("codebook", "both"):
            print(f"[phase] {tag}: fitting codebook h3 reader", flush=True)
            h3.enable_register_reader(codebook_size=cb_size, register_only=overwrite > 0)
            _train_h3(rt, "codebook", train, steps_r, reader_lr, reader_scope, mask_entity)
            out["codebook"] = evaluate(rt, train, held, f"{tag} codebook")
        if mode in ("logit", "all"):
            print(f"[phase] {tag}: fitting register->vocab logit port", flush=True)
            rt.enable_logit_port(rank=logit_rank)
            rt.logit_port_replace = logit_replace
            rt.logit_port_enabled = True
            _train_h3(rt, "logit", train, steps_r, reader_lr, reader_scope, mask_entity)
            out["logit"] = evaluate(rt, train, held, f"{tag} logit")
            rt.logit_port_enabled = False
        return out

    def _ids(split):
        return _batched(rt.tokenizer, [p for p, _ in split["composed3"]], rt.device)["input_ids"]

    def _tgt(split):
        return [rt.tokenizer.encode(k, add_special_tokens=False)[0] for _, _, _, k in split["triples"]]

    def _specs(split):
        return [
            torch.cat([abi.spec_register(rt, f" {c}", S1W) for _, c, _, _ in split["triples"]], 0),
            torch.cat([abi.spec_register(rt, cd, S2W) for _, _, cd, _ in split["triples"]], 0),
            torch.cat([abi.spec_register(rt, k, H3_START) for _, _, _, k in split["triples"]], 0),
        ]

    def _alt(split, col, mu):
        triples = split["triples"]
        vals = [t[col] for t in triples]
        uniq = sorted(set(vals))
        nxt = {v: uniq[(uniq.index(v) + 1) % len(uniq)] for v in uniq}
        assert all(nxt[v] != v for v in uniq), "swap must map to a different chain"
        slot = (S1W, S2W, H3_START)[col]
        raw = torch.cat([abi.spec_register(
            rt, (f" {nxt[t[col]]}" if col == 0 else nxt[t[col]]), slot) for t in triples], 0)
        spec = F.normalize(raw - mu, dim=-1)
        key_of = {t[col]: t[3] for t in triples}
        follows = [rt.tokenizer.encode(key_of[nxt[t[col]]], add_special_tokens=False)[0]
                   for t in triples]
        return spec, follows

    def run_workspace(rt, tag):
        ids_tr, ids_ho = _ids(train), _ids(held)

        def _blind_ids(split):
            prompts = [p.replace(e, "it") for (e, _, _, _), (p, _) in
                       zip(split["triples"], split["composed3"])]
            return _batched(rt.tokenizer, prompts, rt.device)["input_ids"]

        ids_tr_blind, ids_ho_blind = _blind_ids(train), _blind_ids(held)
        tgt_tr, tgt_ho = _tgt(train), _tgt(held)
        specs_tr, specs_ho = _specs(train), _specs(held)
        prog = [
            {"module": H1, "schedule": [(0, [H1]), (H2_START, [])],
             "write_slot": S1W, "read_slots": None},
            {"module": H2, "schedule": [(0, []), (H2_START, [H2]), (H3_START, [])],
             "write_slot": S2W, "read_slots": {H2_START, 4}},
            {"module": H3, "schedule": [(0, []), (H3_START, [H3])],
             "write_slot": H3_START, "read_slots": {H3_START}},
        ]
        prog[1]["blind"] = True
        prog[2]["blind"] = True
        mus = [sp.mean(0, keepdim=True) for sp in specs_tr]
        specs_tr = [F.normalize(sp - mu, dim=-1, eps=1e-6) for sp, mu in zip(specs_tr, mus)]
        specs_ho = [F.normalize(sp - mu, dim=-1, eps=1e-6) for sp, mu in zip(specs_ho, mus)]
        for si, sp in enumerate(specs_tr):
            G = sp @ sp.T
            off = G[~torch.eye(len(G), dtype=torch.bool, device=G.device)]
            print(f"[specs {si}] n={len(sp)} centered offdiag mean={off.mean():.3f} "
                  f"max={off.max():.3f}", flush=True)

        rt.workspace_query_only = True
        rt.logit_port_replace = True
        rt.workspace_write_mode = "last"
        rt.register_writers = None
        rt.workspace_in_mu = {}
        unfreeze = os.environ.get("ONB_WS_UNFREEZE", "0") == "1"

        h1.enable_register_writer()
        h2.enable_register_reader(); h2.enable_register_writer()
        h3.enable_register_reader(); h3.enable_register_writer()

        def _post(ids, on):
            prev = (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                    rt.workspace_writers, rt.workspace_in_mu, rt._capture_slots,
                    rt.captured_slot_buses)
            try:
                rt.register_writers = None; rt.mode = "eval"; rt.workspace_in_mu = {}
                if on:
                    rt.workspace_mode = True; rt.workspace_writers = [(S1W, H1)]
                    rt.stage_schedule = [(0, [H1]), (H2_START, [])]
                    with torch.no_grad():
                        rt.model(input_ids=ids)
                    return rt._workspace_write_in.float()
                rt.workspace_mode = False; rt.workspace_writers = []
                rt.stage_schedule = [(0, []), (H2_START, [])]
                rt._capture_slots = {S1W}; rt.captured_slot_buses = {}
                with torch.no_grad():
                    rt.model(input_ids=ids)
                return rt.captured_slot_buses[S1W][-1].float()
            finally:
                (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                 rt.workspace_writers, rt.workspace_in_mu, rt._capture_slots,
                 rt.captured_slot_buses) = prev

        c_tr = [t[1] for t in train["triples"]]
        c_ho = [t[1] for t in held["triples"]]

        def _inv(a_tr, a_ho):
            A = torch.cat([a_tr, a_ho])
            A = F.normalize(A - A.mean(0, keepdim=True), dim=-1, eps=1e-6)
            atr, aho = A[:len(a_tr)], A[len(a_tr):]
            ss = []
            for i, c in enumerate(c_ho):
                idx = [j for j, cc in enumerate(c_tr) if cc == c]
                if idx:
                    ss.append((aho[i] @ atr[idx].T).mean())
            return torch.stack(ss).mean().item()

        def _capture_late(ids):
            prev = (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                    rt._capture_slots, rt.captured_slot_buses)
            try:
                rt.mode = "eval"; rt.workspace_mode = False; rt.register_writers = None
                rt.stage_schedule = [(0, [H1]), (H2_START, [])]
                rt._capture_slots = {S1W, 4, 5}; rt.captured_slot_buses = {}
                with torch.no_grad():
                    out = rt.model(input_ids=ids, output_hidden_states=True)
                buses = {s: rt.captured_slot_buses[s][-1].float()
                         for s in (S1W, 4, 5) if s in rt.captured_slot_buses}
                return buses, out.hidden_states[-1][:, -1, :].float()
            finally:
                (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                 rt._capture_slots, rt.captured_slot_buses) = prev

        late_tr, fin_tr = _capture_late(ids_tr)
        late_ho, fin_ho = _capture_late(ids_ho)
        for _s in (4, 5):
            if _s in late_tr and _s in late_ho:
                print(f"[inv] slot{_s} held-vs-train cos={_inv(late_tr[_s], late_ho[_s]):.3f}",
                      flush=True)
        print(f"[inv] final_hidden cos={_inv(fin_tr, fin_ho):.3f}", flush=True)
        _sol_tr = [f"The homeland of {e} is" for e, _, _, _ in train["triples"]]
        _sol_ho = [f"The homeland of {e} is" for e, _, _, _ in held["triples"]]
        with torch.no_grad():
            lg_tr = rt.model(input_ids=_batched(rt.tokenizer, _sol_tr, rt.device)["input_ids"]).logits[:, -1, :].float()
            lg_ho = rt.model(input_ids=_batched(rt.tokenizer, _sol_ho, rt.device)["input_ids"]).logits[:, -1, :].float()
        print(f"[inv] h1 solo logits cos={_inv(lg_tr, lg_ho):.3f}", flush=True)

        full_tr, full_ho = _post(ids_tr, True), _post(ids_ho, True)
        off_tr, off_ho = _post(ids_tr, False), _post(ids_ho, False)
        print(f"[delta] full_h1 held-vs-train cos={_inv(full_tr, full_ho):.3f} | "
              f"delta_h1={_inv(full_tr - off_tr, full_ho - off_ho):.3f}", flush=True)

        print(f"[phase] {tag}: spec step0 (h1 country)", flush=True)
        train_step_spec(rt, ids_tr, prog, 0, specs_tr[0],
                        list(h1.register_head.parameters()), ws_steps, 1e-2, tag="h1")

        p1 = ([h2.slot_mlps[str(s)].reg_down.weight for s in range(H2_START, H3_START)]
              + list(h2.register_head.parameters()))
        if unfreeze:
            for s in range(H2_START, H3_START):
                p1 += list(h2.slot_mlps[str(s)].parameters())
        print(f"[phase] {tag}: spec step1 (h2 code via w1, unfreeze={unfreeze})", flush=True)
        train_step_spec(rt, ids_tr, prog, 1, specs_tr[1], p1, ws_steps, 5e-3,
                        tag="h2", ids_blind=ids_tr_blind)

        p2 = ([h3.slot_mlps[str(s)].reg_down.weight for s in range(H3_START, 6)]
              + list(h3.register_head.parameters()))
        if unfreeze:
            for s in range(H3_START, 6):
                p2 += list(h3.slot_mlps[str(s)].parameters())
        print(f"[phase] {tag}: spec step2 (h3 key via w2, unfreeze={unfreeze})", flush=True)
        train_step_spec(rt, ids_tr, prog, 2, specs_tr[2], p2, ws_steps, 5e-3,
                        tag="h3", ids_blind=ids_tr_blind)

        rt.enable_logit_port(rank=ws_rank)
        for p in rt.logit_port.parameters():
            p.requires_grad_(True)
        o = torch.optim.AdamW(rt.logit_port.parameters(), lr=3e-3)
        tg = torch.tensor(tgt_tr, device=rt.device)
        S2 = specs_tr[2].detach()
        for _ in range(200):
            o.zero_grad(); l = F.cross_entropy(rt.logit_port(S2), tg); l.backward(); o.step()
        print(f"[recipe specs2-centered] loss={l.item():.4f} "
              f"acc={(rt.logit_port(S2).argmax(-1) == tg).float().mean().item()*100:.1f}%", flush=True)

        train_program_port(rt, ids_tr, tgt_tr, prog, steps=ws_steps, lr=3e-3, rank=ws_rank,
                           ids_blind=ids_tr_blind)
        tr = torch.tensor(tgt_tr, device=rt.device); ho = torch.tensor(tgt_ho, device=rt.device)
        ptr = program_predict(rt, ids_tr, prog, ids_blind=ids_tr_blind)
        pho = program_predict(rt, ids_ho, prog, ids_blind=ids_ho_blind)
        print(f"[{tag} program T=3] TRAIN={(ptr == tr).float().mean().item()*100:5.1f}% "
              f"| HELD-OUT={(pho == ho).float().mean().item()*100:5.1f}%")

        for name, ids, sp, ibl in (("train", ids_tr, specs_tr, ids_tr_blind),
                                   ("held", ids_ho, specs_ho, ids_ho_blind)):
            rows = program_diagnostics(rt, ids, prog, sp, ids_blind=ibl)
            print(f"[{tag} diag {name}] " + " | ".join(
                f"step{r['step']}: gate={r['gate']:.2f} cos={r['cos']:.3f}" for r in rows), flush=True)

        def _perm(chains):
            B = len(chains); nvar = B // len(set(chains))
            p = [(i + nvar) % B for i in range(B)]
            assert all(chains[i] != chains[p[i]] for i in range(B))
            return torch.tensor(p, device=rt.device)

        perm_tr = _perm([t[1] for t in train["triples"]])
        perm_ho = _perm([t[1] for t in held["triples"]])
        _, _, wpath_tr = reason_program(rt, ids_tr, prog, ids_blind=ids_tr_blind)
        _, _, wpath_ho = reason_program(rt, ids_ho, prog, ids_blind=ids_ho_blind)

        for name, ids, split, ibl, wpath, perm in (
                ("train", ids_tr, train, ids_tr_blind, wpath_tr, perm_tr),
                ("held", ids_ho, held, ids_ho_blind, wpath_ho, perm_ho)):
            tgt = torch.tensor(_tgt(split), device=rt.device)
            base = program_with_swap(rt, ids, prog, -1, ids_blind=ibl)
            a1, f1 = _alt(split, 0, mus[0])
            a2, f2 = _alt(split, 1, mus[1])
            sw1 = program_with_swap(rt, ids, prog, 0, a1, ids_blind=ibl)
            sw2 = program_with_swap(rt, ids, prog, 1, a2, ids_blind=ibl)
            sw2p = program_with_swap(rt, ids, prog, 1, wpath[1][perm], ids_blind=ibl)
            z2 = program_with_swap(rt, ids, prog, 1, None, ids_blind=ibl)
            tp = tgt[perm]
            f1 = torch.tensor(f1, device=rt.device)
            f2 = torch.tensor(f2, device=rt.device)
            acc = lambda p, t=tgt: (p == t).float().mean().item() * 100
            fol = lambda p, f: (p == f).float().mean().item() * 100
            print(f"[{tag} swap {name}] base={acc(base):.1f}% | "
                  f"swap w1: follows={fol(sw1, f1):.0f}% | "
                  f"swap w2(spec): follows={fol(sw2, f2):.0f}% | "
                  f"swap w2(=w2[perm]): follows={fol(sw2p, tp):.0f}% | "
                  f"zero w2: acc={acc(z2):.1f}%", flush=True)
        if os.environ.get("ONB_WS_HANDOFF", "0") not in ("0", "", "false", "False"):
            prev = (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                    rt.sim_threshold)
            try:
                rt.mode = "eval"; rt.workspace_mode = False; rt.register_writers = None
                rt.stage_schedule = [(0, [H1]), (H2_START, [])]
                rt.sim_threshold, rt.sim_thresholds = -1.0, {}
                for name, ids, split, ibl in (("train", ids_tr, train, ids_tr_blind),
                                              ("held", ids_ho, held, ids_ho_blind)):
                    prompts = [f"The homeland of {e} is" for e, _, _, _ in split["triples"]]
                    rt.workspace_mode, rt.workspace = False, None
                    preds = [rt.predict_next_token(pp)[0].strip() or "it" for pp in prompts]
                    truth = [c.strip() for _, c, _, _ in split["triples"]]
                    cacc = sum(a == b for a, b in zip(preds, truth)) / max(1, len(truth))
                    w0 = torch.cat([abi.spec_register(rt, f" {c}", S1W) for c in preds], 0)
                    w0 = F.normalize(w0 - mus[0], dim=-1, eps=1e-6)
                    _, w3, _ = reason_program(rt, ids, prog[1:], init=w0, ids_blind=ibl)
                    pk = rt.logit_port(w3.float()).argmax(-1)
                    tgt = torch.tensor(_tgt(split), device=rt.device)
                    print(f"[handoff {name}] country={cacc*100:.0f}% | key="
                          f"{(pk == tgt).float().mean().item()*100:.1f}%", flush=True)
            finally:
                (rt.stage_schedule, rt.register_writers, rt.mode, rt.workspace_mode,
                 rt.sim_threshold) = prev

        rt.workspace_mode = False

    res_a = {} if skip_train else run_readers(rt, "hostA")
    if ws_on:
        run_workspace(rt, "hostA")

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
        rt_b.register_overwrite = overwrite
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
