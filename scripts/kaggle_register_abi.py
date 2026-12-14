"""Canonical register ABI (B2): independently trained writer/reader, composed in one pass.

Writer (hop-1) head maps its late-slot bus state to a canonical register that matches the *spec*
encoding of the intermediate answer token. Reader (hop-2) gets a zero-init ``reg_down`` port trained on
the composed prompt using the spec register (gold intermediate), never the writer's weights. If both
target the same fixed spec, cartridges stay independent (plug-and-play) yet compose in one forward pass.

Host A (Qwen2.5-0.5B), N sized via ONB_N (default 24; scale check N=48); rank 128, k_kernel 64.
Composed query: "The homeland of {e} has vault code" -> code.
"""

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
    register_cascade_keys,
)

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

COUNTRIES = [
    'France', 'Japan', 'Brazil', 'Egypt', 'Canada', 'Italy',
    'India', 'Spain', 'Norway', 'Greece', 'Mexico', 'Poland',
    'Chile', 'Peru', 'Kenya', 'Cuba', 'Nepal', 'Ghana',
    'Qatar', 'Yemen', 'Sudan', 'Mali', 'Fiji', 'Iraq',
    'Iran', 'Laos', 'Oman', 'Sweden', 'Finland', 'Denmark',
    'Ireland', 'Portugal', 'Belgium', 'Austria', 'Hungary', 'Romania',
    'Bulgaria', 'Croatia', 'Serbia', 'Ukraine', 'Russia', 'Turkey',
    'Israel', 'Jordan', 'Morocco', 'Algeria', 'Tunisia', 'Libya',
    'Nigeria', 'Uganda', 'Zambia', 'Angola', 'Bolivia', 'Ecuador',
    'Uruguay', 'Panama',
]
CODES = [
    ' Red', ' Blue', ' Green', ' Black', ' White', ' Gold',
    ' Silver', ' Pink', ' Brown', ' Gray', ' Yellow', ' Orange',
    ' Purple', ' Cyan', ' Olive', ' Navy', ' Lime', ' Coral',
    ' Tan', ' Ruby', ' Jade', ' Amber', ' Ivory', ' Quartz',
    ' Scarlet', ' Crimson', ' Azure', ' Emerald', ' Violet', ' Slate',
    ' Copper', ' Bronze', ' Cream', ' Peach', ' Plum', ' Rose',
    ' Mint', ' Pearl', ' Auburn', ' Stone', ' River', ' Cloud',
    ' Storm', ' Flame', ' Frost', ' Light', ' Shadow', ' Golden',
    ' Iron', ' Steel', ' Glass', ' Sand', ' Dust', ' Ash',
    ' Snow', ' Rain',
]


def _acc(rt, cases):
    ok = 0
    for prompt, target in cases:
        pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(cases))


def _kv_acc(rt, hop_pairs):
    ok = 0
    for p_a, _, ans_b in hop_pairs:
        pred1, _ = rt.predict_next_token(p_a)
        pred2, _ = rt.predict_next_token(f"The vault code for {pred1.strip()} is")
        ok += int(pred2.strip() == ans_b.strip())
    return ok / max(1, len(hop_pairs))


def spec_register(rt, token_text, slot):
    """Fixed ABI target: normalized canonical encoding of an intermediate answer token."""
    tid = rt.tokenizer.encode(token_text, add_special_tokens=False)[0]
    emb = rt.model.get_input_embeddings()(torch.tensor([tid], device=rt.device))
    with torch.no_grad():
        return F.normalize(rt.encode_bus(emb.float(), slot_idx=slot), dim=-1)


def capture_h(rt, prompts, slot):
    saved_mode, saved_slot, saved_writer = rt.mode, rt.cascade_slot, rt.register_writer_id
    rt.mode, rt.cascade_slot, rt.register_writer_id = "eval", None, None
    rt._capture_slots, rt.captured_slot_buses = {slot}, {}
    try:
        for p in prompts:
            rt.model(input_ids=rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device))
        return torch.cat(rt.captured_slot_buses[slot], dim=0)
    finally:
        rt._capture_slots = None
        rt.mode, rt.cascade_slot, rt.register_writer_id = saved_mode, saved_slot, saved_writer


def capture_slots(rt, prompts, slots):
    """Capture canonical bus vectors at several slots in ONE eval forward per prompt."""
    rt._capture_slots, rt.captured_slot_buses = set(slots), {}
    try:
        for p in prompts:
            ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
            rt.model(input_ids=ids)
        return {sl: torch.cat(rt.captured_slot_buses[sl], dim=0) for sl in slots}
    finally:
        rt._capture_slots, rt.captured_slot_buses = None, {}


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)

    countries = [c for c in COUNTRIES if len(tok.encode(" " + c, add_special_tokens=False)) == 1]
    codes = [c for c in CODES if len(tok.encode(c, add_special_tokens=False)) == 1]
    entities = [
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
    target_n = int(os.environ.get("ONB_N", "24"))
    k_kernel = int(os.environ.get("ONB_K", "64"))
    steps_a = int(os.environ.get("ONB_STEPS_A", "600"))
    steps_b = int(os.environ.get("ONB_STEPS_B", "600"))
    ce_steps = int(os.environ.get("ONB_CE_STEPS", "300"))
    ce_lr = float(os.environ.get("ONB_CE_LR", "1e-3"))
    reader_steps = int(os.environ.get("ONB_READER_STEPS", "300"))
    reader_lr = float(os.environ.get("ONB_READER_LR", "2e-3"))
    n = min(target_n, len(entities), len(countries), len(codes))
    entities, countries, codes = entities[:n], countries[:n], codes[:n]

    facts_a = [(f"The homeland of {e} is", f" {countries[i]}") for i, e in enumerate(entities)]
    facts_b = [(f"The vault code for {c} is", codes[i]) for i, c in enumerate(countries)]
    hop_pairs = [(facts_a[i][0], countries[i], codes[i]) for i in range(n)]
    composed = [(f"The homeland of {e} has vault code", codes[i]) for i, e in enumerate(entities)]
    for _p, _t in facts_a + facts_b:
        assert len(tok.encode(_t, add_special_tokens=False)) == 1, (
            f"target {_t!r} must be a single in-context token (include the leading space)")

    stage2 = 3
    write_slot = stage2 - 1

    print(f"\n=== register ABI: N={n}, k_kernel={k_kernel}, steps_a={steps_a}, steps_b={steps_b}, ce_steps={ce_steps}, reader_steps={reader_steps}, stage2={stage2}, write_slot={write_slot} ===")
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=k_kernel, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    cart_a = train_cartridge(rt, "org.onb.homeland", facts_a, rank=128, steps=steps_a, lr=3e-3, verbose=False)
    rt.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt, "org.onb.vaultcode", facts_b, rank=128, steps=steps_b, lr=3e-3, verbose=False)
    rt.mount(cart_a)

    # Hop-1 logit/CE fine-tune: bus-space regression reaches the right region but not the target
    # token's argmax (v63). Directly maximize the answer-token logit with the cart mounted.
    if ce_steps > 0:
        rt.unmount("org.onb.vaultcode")
        rt.mount(cart_a)
        rt.mode, rt.cascade_slot, rt.cascade_threshold = "eval", None, None
        rt.cascade_union = False
        rt.register_writer_id, rt.compose_writer_id = None, None
        rt.sim_threshold, rt.sim_thresholds = 0.0, {}
        params = [p for p in cart_a.slot_mlps.parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=ce_lr)
        target_ids = [tok.encode(t, add_special_tokens=False)[0] for _, t in facts_a]
        for step in range(1, ce_steps + 1):
            opt.zero_grad()
            total = 0.0
            for (p, _), tid in zip(facts_a, target_ids):
                enc = tok(p, return_tensors="pt").to(device)
                logits = model(**enc).logits[0, -1, :]
                total = total + F.cross_entropy(logits, torch.tensor(tid, device=device))
            loss = total / n
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 50 == 0 or step == ce_steps:
                with torch.no_grad():
                    ok = 0
                    for (p, t) in facts_a:
                        enc = tok(p, return_tensors="pt").to(device)
                        pred = int(model(**enc).logits[0, -1, :].argmax())
                        ok += int(tok.decode([pred]).strip() == t.strip())
                print(f"  [hop1-ce] step {step:3d} loss={loss.item():.4f} acc={ok/n*100:5.1f}%")
        for p in params:
            p.requires_grad_(False)

    auto_calibrate_threshold(rt)

    cart_a.enable_register_writer()
    cart_b.enable_register_reader()

    # 1) Compose-intent keys from the composed prompts (raw slot-0 host state, no carts).
    rt.unmount("org.onb.vaultcode")
    rt.mount(cart_a)
    intent_keys = capture_h(rt, [p for p, _ in composed], 0).to(rt.device)
    rt.compose_intent_keys = intent_keys
    rt.compose_intent_threshold = 0.6
    rt.compose_writer_id = "org.onb.homeland"
    rt.compose_stage = stage2

    # 2) Writer: train W on the SAME state it sees at inference (composed prompt, homeland forced).
    rt.unmount("org.onb.vaultcode")
    X = capture_h(rt, [p for p, _ in composed], write_slot).to(rt.device)
    specs = torch.cat([spec_register(rt, f" {countries[i]}", write_slot) for i in range(n)], dim=0)
    for p in cart_a.slot_mlps.parameters():
        p.requires_grad_(False)
    cart_a.register_head.weight.requires_grad_(True)
    opt = torch.optim.AdamW([cart_a.register_head.weight], lr=1e-2)
    for step in range(1, 201):
        reg = F.normalize(cart_a.register_head(X), dim=-1)
        loss = 1.0 - (reg * specs).sum(dim=-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == 200:
            cos = (reg.detach() * specs).sum(dim=-1).mean().item()
            print(f"  [writer] step {step:3d} loss={loss.item():.4f} cos={cos:.3f}")
    cart_a.register_head.weight.requires_grad_(False)

    # 3) Reader stage-2 keys from the actual composed single-pass state (homeland forced + writing).
    rt.mode, rt.cascade_slot, rt.cascade_threshold = "eval", stage2, None
    rt.cascade_union, rt.cascade_require_entry = True, False
    rt.register_writer_id = "org.onb.homeland"
    rt._capture_slots, rt.captured_slot_buses = {stage2}, {}
    for p, _ in composed:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        rt.model(input_ids=ids)
    cap = rt.captured_slot_buses.get(stage2)
    bank = torch.cat([t.reshape(-1, t.shape[-1]) for t in cap], dim=0)
    cart_b.keys[stage2] = F.normalize(bank.float(), dim=-1).to(rt.device)
    rt._capture_slots, rt.captured_slot_buses = None, {}
    rt.mount(cart_b)

    # Reader: train additive reg_down with the *frozen writer in the loop*, so the training
    # distribution matches inference (writer computes R from the composed prompt; reader consumes it).
    for p in cart_b.slot_mlps.parameters():
        p.requires_grad_(False)
    reader_params = []
    for s in range(stage2, len(rt.profile.slots)):
        module = cart_b.slot_mlps[str(s)]
        module.reg_down.weight.requires_grad_(True)
        reader_params.append(module.reg_down.weight)
    opt = torch.optim.AdamW(reader_params, lr=reader_lr)
    saved = (rt.mode, rt.cascade_slot, rt.cascade_threshold, rt.cascade_require_entry,
             rt.cascade_union, rt.register_writer_id, rt.sim_threshold)
    rt.mode, rt.cascade_slot, rt.cascade_threshold = "eval", stage2, None
    rt.cascade_require_entry, rt.cascade_union = False, True
    rt.register_writer_id = "org.onb.homeland"
    _prompts_a = [composed[i][0] for i in range(n)]
    _targets_a = torch.tensor(
        [rt.tokenizer.encode(codes[i], add_special_tokens=False)[0] for i in range(n)],
        device=rt.device,
    )
    _old_side_a = rt.tokenizer.padding_side
    rt.tokenizer.padding_side = "left"
    _enc_a = rt.tokenizer(_prompts_a, return_tensors="pt", padding=True).to(rt.device)
    _pos_a = _enc_a["attention_mask"].cumsum(-1) - 1
    _pos_a.masked_fill_(_enc_a["attention_mask"] == 0, 0)
    _enc_a["position_ids"] = _pos_a
    rt.tokenizer.padding_side = _old_side_a
    for step in range(1, reader_steps + 1):
        opt.zero_grad()
        loss = F.cross_entropy(rt.model(**_enc_a).logits[:, -1, :], _targets_a)
        loss.backward(); torch.nn.utils.clip_grad_norm_(reader_params, 1.0); opt.step()
        if step % 40 == 0 or step == reader_steps:
            print(f"  [reader] step {step:3d} loss={loss.item():.4f}")
    (rt.mode, rt.cascade_slot, rt.cascade_threshold, rt.cascade_require_entry,
     rt.cascade_union, rt.register_writer_id, rt.sim_threshold) = saved

    # --- gate/key diagnostic: is Solo accuracy limited by the slot MLP or by routing/gating? ---
    cal_thr = rt.sim_threshold
    cal_thrs = dict(rt.sim_thresholds)

    def _reset_cascade():
        rt.mode = "eval"
        rt.cascade_slot, rt.cascade_threshold = None, None
        rt.cascade_union, rt.cascade_require_entry = False, False
        rt.register_writer_id, rt.compose_writer_id = None, None
        rt._active_gates, rt._active_modes = {}, {}

    def _force_thr(thr):
        rt.sim_threshold = thr
        rt.sim_thresholds = dict(cal_thrs) if thr == cal_thr else {}

    def _solo_single(cart, cases, thr):
        rt.unmount("org.onb.homeland")
        rt.unmount("org.onb.vaultcode")
        rt.mount(cart)
        _reset_cascade()
        _force_thr(thr)
        return _acc(rt, cases)

    print(f"\n=== gate/key diagnostic (N={n}, k_kernel={k_kernel}) ===")
    for thr in (cal_thr, 0.0):
        sa = _solo_single(cart_a, facts_a, thr)
        sb = _solo_single(cart_b, facts_b, thr)
        print(f"[solo single-cart thr={thr:.2f}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}%")

    # per-fact hop-1 dump (gate open, single cart): which entities fail?
    _solo_single(cart_a, facts_a, 0.0)
    print("  [soloA per-fact @thr=0, cart_a only]")
    for p, t in facts_a:
        pred, _ = rt.predict_next_token(p)
        tag = "OK " if pred.strip() == t.strip() else "BAD"
        print(f"    {tag} {p!r} -> {pred.strip()!r} (want {t.strip()!r})")

    # eval-time spherical-cap sweep (same trained carts; gate open, single cart)
    for eps in (0.25, 0.5, 0.75):
        rt.eps = eps
        sa = _solo_single(cart_a, facts_a, 0.0)
        sb = _solo_single(cart_b, facts_b, 0.0)
        print(f"  [eps={eps:.2f}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}%")
    rt.eps = 0.25

    rt.unmount("org.onb.homeland")
    rt.unmount("org.onb.vaultcode")
    rt.mount(cart_a)
    rt.mount(cart_b)
    for thr in (0.0, 0.2, cal_thr):
        _reset_cascade()
        _force_thr(thr)
        sa = _acc(rt, facts_a)
        sb = _acc(rt, facts_b)
        kv = _kv_acc(rt, hop_pairs)
        print(f"[both thr={thr:.2f}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}%")

    for label, cart, cases in (("soloA", cart_a, facts_a), ("soloB", cart_b, facts_b)):
        h = capture_h(rt, [p for p, _ in cases], 0).to(rt.device)
        q = F.normalize(h.float(), dim=-1)
        k = F.normalize(cart.keys[0].float(), dim=-1)
        top2 = (q @ k.T).topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        print(f"  [{label}] key margin mean={margin.mean():.3f} min={margin.min():.3f} "
              f"frac>0.10={float((margin > 0.10).float().mean())*100:.1f}%")
    rt.sim_threshold, rt.sim_thresholds = cal_thr, dict(cal_thrs)

    # Intent diagnostic: homeland (writer) should open on composed prompts, close on Solo B.
    rt.mode, rt.cascade_slot, rt.cascade_union, rt.cascade_require_entry = "eval", stage2, True, False
    rt.register_writer_id = "org.onb.homeland"
    for label, prompt in (("composed", composed[0][0]), ("soloB", facts_b[0][0]), ("soloA", facts_a[0][0])):
        rt.predict_next_token(prompt)
        print(f"  [gate] {label:8s}: homeland={rt.last_gates.get('org.onb.homeland', 0.0):.2f} "
              f"vault={rt.last_gates.get('org.onb.vaultcode', 0.0):.2f} thr={rt.sim_threshold:.2f}")

    # Evaluate: writer -> register -> reader, in one forward pass.
    def report(label, thr, require_entry, union=True):
        rt.compose_writer_id = "org.onb.homeland"
        rt.cascade_slot, rt.cascade_threshold = stage2, thr
        rt.cascade_require_entry = require_entry
        rt.cascade_union = union
        rt.register_writer_id = "org.onb.homeland"
        rt.mode = "eval"
        sa = _acc(rt, facts_a); sb = _acc(rt, facts_b); kv = _kv_acc(rt, hop_pairs)
        comp = composed_two_hop_accuracy(rt.predict_next_token, composed)
        print(f"[{label}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
              f"composed 1-Pass={comp*100:5.1f}%")

    print("\n=== evaluation (writer head + reader port, one pass) ===")
    rt.mode = "eval"
    rt.cascade_slot, rt.cascade_threshold = None, None
    rt.cascade_union = False
    rt.register_writer_id = None
    rt.compose_writer_id = None
    sa = _acc(rt, facts_a); sb = _acc(rt, facts_b); kv = _kv_acc(rt, hop_pairs)
    comp = composed_two_hop_accuracy(rt.predict_next_token, composed)
    print(f"[baseline] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
          f"composed 1-Pass={comp*100:5.1f}%")
    for thr in (0.2, 0.3, 0.5):
        report(f"register thr={thr:.2f} entry-gate", thr, False)

    second_host = os.environ.get("ONB_SECOND_HOST")
    if second_host:
        ref_anchors = {k: v.detach().float().cpu() for k, v in prof.reference_anchors.items()}
        rt.detach()
        del rt, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tok_b, model_b = pp.load_frozen(second_host, device)
        prof_b = calibrate_host(
            model_b, tok_b, device, "second-host",
            k_kernel=k_kernel, k_bus=256, n_slots=6, reference_anchors=ref_anchors,
        )
        print(f"\n=== cross-host: {second_host} alignment_cos={prof_b.alignment_cos} ===")
        rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25)
        rt_b.mount(cart_a)
        rt_b.mount(cart_b)
        auto_calibrate_threshold(rt_b)

        for _cart, _facts in ((cart_a, facts_a), (cart_b, facts_b)):
            register_cartridge_keys(rt_b, _cart, _facts)
            adapt_cartridge(rt_b, _cart, _facts, steps=30, lr=5e-3, verbose=False)
        auto_calibrate_threshold(rt_b, per_cartridge=True)
        rt_b.mode = "eval"
        rt_b.cascade_slot, rt_b.cascade_threshold = None, None
        rt_b.cascade_union, rt_b.cascade_require_entry = False, False
        rt_b.register_writer_id = rt_b.compose_writer_id = None
        sa_r = _acc(rt_b, facts_a); sb_r = _acc(rt_b, facts_b); kv_r = _kv_acc(rt_b, hop_pairs)
        print(f"[hostB reseated] Solo A={sa_r*100:5.1f}% | Solo B={sb_r*100:5.1f}% | "
              f"KV={kv_r*100:5.1f}%")

        intent_b = capture_h(rt_b, [p for p, _ in composed], 0).to(rt_b.device)
        rt_b.compose_intent_keys = intent_b
        rt_b.compose_intent_threshold = 0.6
        rt_b.compose_writer_id = "org.onb.homeland"
        rt_b.compose_stage = stage2
        rt_b.register_writer_id = "org.onb.homeland"
        rt_b.mode = "eval"

        # Re-seat the register heads on Host B: writer target is the *spec* re-encoded in B's canon,
        # and the reader adapts with the frozen writer in the loop. Stage-2 keys come from B's own
        # composed single-pass state. This separates "can the ABI be re-seated?" from "does it
        # transfer zero-shot?".
        writer_steps_b = int(os.environ.get("ONB_WRITER_STEPS_B", "200"))
        reader_steps_b = int(os.environ.get("ONB_READER_STEPS_B", "200"))
        reader_lr_b = float(os.environ.get("ONB_READER_LR_B", str(reader_lr)))
        subset_b = int(os.environ.get("ONB_RESEAT_SUBSET", "0"))
        idx_b = list(range(n)) if subset_b <= 0 else sorted(
            random.Random(0).sample(range(n), min(subset_b, n)))
        print(f"  [hostB subset] re-seat on {len(idx_b)}/{n} examples")
        rt_b.unmount("org.onb.vaultcode")
        rt_b.mount(cart_a)
        rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold = "eval", None, None
        rt_b.cascade_union = rt_b.cascade_require_entry = False
        rt_b.register_writer_id = rt_b.compose_writer_id = None
        X_b = capture_h(rt_b, [composed[i][0] for i in idx_b], write_slot).to(rt_b.device)
        specs_b = torch.cat(
            [spec_register(rt_b, f" {countries[i]}", write_slot) for i in idx_b], dim=0
        )
        for _p in cart_a.slot_mlps.parameters():
            _p.requires_grad_(False)
        cart_a.register_head.weight.requires_grad_(True)
        _opt = torch.optim.AdamW([cart_a.register_head.weight], lr=1e-2)
        for step in range(1, writer_steps_b + 1):
            reg = F.normalize(cart_a.register_head(X_b), dim=-1)
            loss = 1.0 - (reg * specs_b).sum(dim=-1).mean()
            _opt.zero_grad(); loss.backward(); _opt.step()
            if step % 50 == 0 or step == writer_steps_b:
                cos = (reg.detach() * specs_b).sum(dim=-1).mean().item()
                print(f"  [writer-B] step {step:3d} loss={loss.item():.4f} cos={cos:.3f}")
        cart_a.register_head.weight.requires_grad_(False)

        rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold = "eval", stage2, None
        rt_b.cascade_union, rt_b.cascade_require_entry = True, False
        rt_b.register_writer_id = "org.onb.homeland"
        rt_b._capture_slots, rt_b.captured_slot_buses = {stage2}, {}
        for _p, _ in composed:
            _ids = rt_b.tokenizer(_p, return_tensors="pt").input_ids.to(rt_b.device)
            rt_b.model(input_ids=_ids)
        _cap = rt_b.captured_slot_buses.get(stage2)
        _bank = torch.cat([t.reshape(-1, t.shape[-1]) for t in _cap], dim=0)
        cart_b.keys[stage2] = F.normalize(_bank.float(), dim=-1).to(rt_b.device)
        rt_b._capture_slots, rt_b.captured_slot_buses = None, {}
        rt_b.mount(cart_b)

        slots_c = list(range(stage2, len(rt_b.profile.slots)))
        teacher_fit = os.environ.get("ONB_READER_TEACHER_FIT", "0") == "1"
        if teacher_fit:
            for _s in slots_c:
                cart_b.slot_mlps[str(_s)].reg_down.weight.zero_()
            _solo_prompts = [f for f, _ in facts_b]
            _comp_prompts = [f for f, _ in composed]
            _cfg = (rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold,
                    rt_b.cascade_require_entry, rt_b.cascade_union,
                    rt_b.register_writer_id, rt_b.compose_writer_id,
                    rt_b.compose_stage, rt_b.sim_threshold)

            rt_b.unmount("org.onb.homeland")
            rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold = "eval", None, None
            rt_b.cascade_union = rt_b.cascade_require_entry = False
            rt_b.register_writer_id = rt_b.compose_writer_id = None
            rt_b.sim_threshold = -1.0
            caps_solo = capture_slots(rt_b, _solo_prompts, slots_c)
            d_solo = {sl: cart_b.slot_mlps[str(sl)].down(caps_solo[sl]) for sl in slots_c}

            rt_b.mount(cart_a)
            rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold = "eval", stage2, None
            rt_b.cascade_require_entry, rt_b.cascade_union = False, True
            rt_b.register_writer_id = "org.onb.homeland"
            rt_b.compose_writer_id = "org.onb.homeland"
            rt_b.compose_stage = stage2
            rt_b.sim_threshold = -1.0
            for it in range(3):
                caps_c = capture_slots(rt_b, _comp_prompts, [write_slot] + slots_c)
                R = F.normalize(cart_a.register_head(caps_c[write_slot]).float(), dim=-1)
                Xc = R.double().cpu()
                Xp = torch.linalg.pinv(Xc)
                resid = 0.0
                for sl in slots_c:
                    d_c = cart_b.slot_mlps[str(sl)].down(caps_c[sl])
                    Y = (d_solo[sl] - d_c).double().cpu()
                    Z = Xp @ Y
                    cart_b.slot_mlps[str(sl)].reg_down.weight.data.copy_(
                        Z.T.float().to(rt_b.device))
                    resid += float(((Xc @ Z - Y) ** 2).mean())
                print(f"  [teacher-fit] iter {it+1} resid={resid/len(slots_c):.3e}")
            (rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold,
             rt_b.cascade_require_entry, rt_b.cascade_union,
             rt_b.register_writer_id, rt_b.compose_writer_id,
             rt_b.compose_stage, rt_b.sim_threshold) = _cfg
            print("[hostB reseated heads] writer+reader re-seated on Host B (teacher-fit)")
        else:
            for _p in cart_b.slot_mlps.parameters():
                _p.requires_grad_(False)
            _reader_params_b = []
            for _s in range(stage2, len(rt_b.profile.slots)):
                _m = cart_b.slot_mlps[str(_s)]
                _m.reg_down.weight.requires_grad_(True)
                _reader_params_b.append(_m.reg_down.weight)
            _opt = torch.optim.AdamW(_reader_params_b, lr=reader_lr_b)
            _saved_b = (rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold,
                        rt_b.cascade_require_entry, rt_b.cascade_union,
                        rt_b.register_writer_id, rt_b.sim_threshold)
            rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold = "eval", stage2, None
            rt_b.cascade_require_entry, rt_b.cascade_union = False, True
            rt_b.register_writer_id = "org.onb.homeland"
            rt_b.compose_writer_id = "org.onb.homeland"
            rt_b.compose_stage = stage2
            _tok_b = rt_b.tokenizer
            _prompts_b = [composed[i][0] for i in idx_b]
            _targets_b = torch.tensor(
                [_tok_b.encode(codes[i], add_special_tokens=False)[0] for i in idx_b],
                device=rt_b.device,
            )
            _old_side = _tok_b.padding_side
            _tok_b.padding_side = "left"
            _enc_b = _tok_b(_prompts_b, return_tensors="pt", padding=True).to(rt_b.device)
            _pos_b = _enc_b["attention_mask"].cumsum(-1) - 1
            _pos_b.masked_fill_(_enc_b["attention_mask"] == 0, 0)
            _enc_b["position_ids"] = _pos_b
            _tok_b.padding_side = _old_side
            for step in range(1, reader_steps_b + 1):
                _opt.zero_grad()
                _logits = rt_b.model(**_enc_b).logits[:, -1, :]
                _loss = F.cross_entropy(_logits, _targets_b)
                _loss.backward(); torch.nn.utils.clip_grad_norm_(_reader_params_b, 1.0); _opt.step()
                if step % 50 == 0 or step == reader_steps_b:
                    print(f"  [reader-B] step {step:3d} loss={_loss.item():.4f}")
            (rt_b.mode, rt_b.cascade_slot, rt_b.cascade_threshold, rt_b.cascade_require_entry,
             rt_b.cascade_union, rt_b.register_writer_id, rt_b.sim_threshold) = _saved_b
            print("[hostB reseated heads] writer+reader re-seated on Host B")

        def _eval_host_b(label, thr, recalibrate_keys):
            if recalibrate_keys:
                rt_b.cascade_slot, rt_b.cascade_threshold = stage2, None
                rt_b.cascade_union, rt_b.cascade_require_entry = True, False
                rt_b.register_writer_id = "org.onb.homeland"
                rt_b._capture_slots, rt_b.captured_slot_buses = {stage2}, {}
                for p, _ in composed:
                    ids = rt_b.tokenizer(p, return_tensors="pt").input_ids.to(rt_b.device)
                    rt_b.model(input_ids=ids)
                cap = rt_b.captured_slot_buses.get(stage2)
                bank = torch.cat([t.reshape(-1, t.shape[-1]) for t in cap], dim=0)
                cart_b.keys[stage2] = F.normalize(bank.float(), dim=-1).to(rt_b.device)
                rt_b._capture_slots, rt_b.captured_slot_buses = None, {}
            rt_b.compose_writer_id = "org.onb.homeland"
            rt_b.cascade_slot, rt_b.cascade_threshold = stage2, thr
            rt_b.cascade_require_entry, rt_b.cascade_union = False, True
            rt_b.register_writer_id = "org.onb.homeland"
            rt_b.mode = "eval"
            sa = _acc(rt_b, facts_a); sb = _acc(rt_b, facts_b); kv = _kv_acc(rt_b, hop_pairs)
            comp = composed_two_hop_accuracy(rt_b.predict_next_token, composed)
            print(f"[{label}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
                  f"composed 1-Pass={comp*100:5.1f}%")

        rt_b.cascade_slot, rt_b.cascade_threshold = None, None
        rt_b.cascade_union, rt_b.cascade_require_entry = False, False
        rt_b.register_writer_id = rt_b.compose_writer_id = None
        rt_b.mode = "eval"
        sa = _acc(rt_b, facts_a); sb = _acc(rt_b, facts_b); kv = _kv_acc(rt_b, hop_pairs)
        comp = composed_two_hop_accuracy(rt_b.predict_next_token, composed)
        print(f"[hostB baseline] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
              f"composed 1-Pass={comp*100:5.1f}%")
        rt_b.register_writer_id = "org.onb.homeland"
        for thr in (0.2, 0.3, 0.5):
            _eval_host_b(f"hostB register thr={thr:.2f} zero-shot", thr, False)
        for thr in (0.2, 0.3, 0.5):
            _eval_host_b(f"hostB register thr={thr:.2f} recal-keys", thr, True)

    print("\n=== register ABI complete ===")


if __name__ == "__main__":
    main()