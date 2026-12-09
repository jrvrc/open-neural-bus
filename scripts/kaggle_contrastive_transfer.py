"""#2 contrastive neutral margin: does subtracting neutral-similarity break the 77.1% ceiling?

The remaining paraphrase gate gap is paraphrase/neutral *distribution overlap*. Instead of adding
more paraphrase anchors (v37 showed that saturates at `77.1% @0% FP`), this scores each query as:

    s(q) = max_j cos(q, key_j) - lambda * max_n cos(q, neutral_n)

so tokens that look like *both* the cartridge and generic neutral text are penalized. Keys and the
neutral bank are canonical-`S_bus`, so the score transfers cross-host. The z-floor is recomputed from
Host B's own unlabeled neutral texts (portable), and `lambda x margin_z` is swept. `lambda=0` is the
baseline that should reproduce the ~77.1% frontier.

Eval templates are held out from the key-registration templates (no labels, no test prompts used for
calibration).
"""

import glob
import importlib.util
import os

import torch
import torch.nn.functional as F

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from onb.arch import get_hidden_layers

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def contrastive_margin_scores(query, bank, neutral_bank, center=None, lam=0.0):
    """``max cos(q, bank) - lam * max cos(q, neutral_bank)``.

    ``query``: ``(M, D)``; ``bank``/``neutral_bank``: ``(J, D)``/``(N, D)``. All are canonical
    ``S_bus`` vectors. ``center`` defaults to ``None`` (raw cosine, matching the router's default
    ``debias_keys=False``); pass a vector to center (template-debiased mode). Returns ``(M,)``.
    """
    qf = query.float()
    bf = bank.float()
    nf = neutral_bank.float()
    if center is not None:
        qf = qf - center
        bf = bf - center
        nf = nf - center
    qc = F.normalize(qf, dim=-1)
    bc = F.normalize(bf, dim=-1)
    nc = F.normalize(nf, dim=-1)
    s_pp = torch.matmul(qc, bc.t()).max(dim=-1).values
    s_neu = torch.matmul(qc, nc.t()).max(dim=-1).values
    return s_pp - float(lam) * s_neu


def z_threshold(scores, margin_z):
    """Portable z-floor: 95th-percentile standardized neutral score + ``margin_z``."""
    flat = scores.float().reshape(-1)
    mu = flat.mean()
    sd = flat.std(unbiased=False).clamp_min(1e-6)
    z = (flat - mu) / sd
    return float(mu + (torch.quantile(z, 0.95) + float(margin_z)) * sd)


@torch.no_grad()
def capture_bus(rt, prompts, last_only=True):
    """Entry-slot canonical ``S_bus``, L2-normalized.

    ``last_only=True`` keeps the final token per prompt (what the gate scores at eval);
    ``last_only=False`` flattens all tokens (what the runtime's neutral calibration samples).
    """
    saved = rt.mode
    rt.mode = "off"
    layer = rt.profile.slots[0].layer_idx
    out = []

    def hook(mod, inp, o):
        h = o[0] if isinstance(o, tuple) else o
        h = h[:, -1, :] if last_only else h.reshape(-1, h.shape[-1])
        out.append(F.normalize(rt.encode_bus(h.detach(), slot_idx=0), dim=-1))

    hd = get_hidden_layers(rt.model)[layer].register_forward_hook(hook)
    try:
        for p in prompts:
            ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
            rt.model(input_ids=ids)
    finally:
        hd.remove()
        rt.mode = saved
    return torch.cat(out, dim=0)


def rate(scores, thr):
    return float((scores > thr).float().mean().item())


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    values = pp.single_token_values(tok_a, pp.VALUE_WORDS)
    entities = pp.gen_entities(12)
    facts = [(f"The secret code for {e} is", values[i % len(values)]) for i, e in enumerate(entities)]
    mid = "org.onb.cm"
    eval_prompts = [t.format(e=e) for e in entities for t in pp.EVAL_TEMPLATES]
    dev_key_prompts = [t.format(e=e) for e in entities for t in pp.DEV_TEMPLATES]
    neutral_train = CALIBRATION_TEXTS[:12]
    neutral_eval = CALIBRATION_TEXTS[12:]

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)
    print("\n=== #2 contrastive margin: train paraphrase-key cartridge (Host A) ===")
    cart = train_cartridge(
        rt_a, mid, facts, rank=64, steps=200, lr=3e-3, verbose=False,
        key_prompts=dev_key_prompts,
    )
    bank = cart.keys[0].detach().cpu()
    neutral_bank = capture_bus(rt_a, neutral_train, last_only=False).detach().cpu()
    print(f"  keys={bank.shape[0]} neutral_bank={neutral_bank.shape[0]}")

    print("  training contrastive cart (contrastive_margin=0.5, stores neutral bank)...")
    cont_cart = train_cartridge(
        rt_a, mid + ".cm", facts, rank=64, steps=200, lr=3e-3, verbose=False,
        key_prompts=dev_key_prompts, contrastive_margin=0.5, neutral_texts=neutral_train,
    )
    print(f"  contrastive cart neutral={None if cont_cart.neutral is None else tuple(cont_cart.neutral.shape)} "
          f"margin={cont_cart.manifest.get('contrastive_margin')}")

    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== #2 transfer to Host B (1.5B): lambda x margin_z sweep ===")
    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
                            reference_anchors=prof_a.reference_anchors)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    rt_b.mount(cart)

    q_eval = capture_bus(rt_b, eval_prompts, last_only=True).detach().cpu()
    q_calib = capture_bus(rt_b, neutral_train, last_only=False).detach().cpu()
    q_fp = capture_bus(rt_b, neutral_eval, last_only=True).detach().cpu()
    print("\n  lambda  margin_z  paraphrase  NeuFP")
    for lam in (0.0, 0.25, 0.5, 1.0):
        s_calib = contrastive_margin_scores(q_calib, bank, neutral_bank, None, lam)
        s_eval = contrastive_margin_scores(q_eval, bank, neutral_bank, None, lam)
        s_fp = contrastive_margin_scores(q_fp, bank, neutral_bank, None, lam)
        for mz in (0.75, 1.0, 1.25, 1.5):
            thr = z_threshold(s_calib, mz)
            print(f"  {lam:5.2f}   {mz:5.2f}     {rate(s_eval, thr)*100:6.1f}%   {rate(s_fp, thr)*100:5.1f}%")

    print("\n=== #2 end-to-end via ONBRuntime (contrastive_margin from manifest) ===")
    rt_b.unmount(cart.module_id)
    e2e_cases = [(p, cont_cart.module_id) for p in eval_prompts]
    rt_b.mount(cont_cart)
    print(f"  mounted margin={rt_b.contrastive_margins.get(cont_cart.module_id)} "
          f"neutral={cont_cart.neutral is not None}")
    for mz in (0.5, 0.75, 1.0, 1.25):
        pp.auto_calibrate_threshold(rt_b, relative=True, margin_z=mz)
        r, t1 = pp.route_stats(rt_b, e2e_cases)
        fp = pp.neutral_fp(rt_b, neutral_eval)
        print(f"  e2e z(m={mz:.2f}) route={r*100:6.1f}% top1={t1*100:5.1f}% NeuFP={fp*100:5.1f}%")

    print("\n=== #2 contrastive margin complete ===")


if __name__ == "__main__":
    main()