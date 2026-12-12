"""CPU tests for sequence-level (multi-token) cartridge training."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis
from onb.protocol import cluster_key_bank
from onb.trainer import (
    _build_training_variants,
    _sequence_example,
    _sequence_loss,
    adapt_cartridge,
    adapt_cartridge_prompt_only,
    collect_prompt_teacher_completions,
    register_cartridge_keys,
    train_cartridge,
)


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 8, d_model: int = 8, n_layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.model = _Inner(n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids=None, **kwargs):
        h = self.tok_emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcdefg ")}

    def __call__(self, text, return_tensors="pt"):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def encode(self, text, add_special_tokens=False):
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        inv = {i: c for c, i in self.stoi.items()}
        return "".join(inv.get(int(i), "?") for i in ids)


def _make_runtime(n_slots: int = 2, d_host: int = 8, k_bus: int = 4) -> ONBRuntime:
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {
        i: SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :2],
            Q_bus=Q[:, 2 : 2 + k_bus],
            mu_bus=torch.zeros(k_bus),
            R_align=torch.eye(k_bus),
            sigma=1.0,
        )
        for i in range(n_slots)
    }
    profile = HostProfile(
        model_name="stub",
        d_model=d_host,
        num_layers=n_slots,
        k_kernel=2,
        k_bus=k_bus,
        slot_layers=list(range(n_slots)),
        slots=slots,
        reference_anchors={},
        alignment_cos={},
    )
    return ONBRuntime(_TinyCausalLM(d_model=d_host, n_layers=n_slots), _CharTokenizer(), profile, device="cpu")


def _make_cartridge(k_bus: int = 4, rank: int = 2, n_slots: int = 2) -> Cartridge:
    cart = Cartridge.create("org.test.multi", k_bus=k_bus, rank=rank, n_slots=n_slots)
    for module in cart.slot_mlps.values():
        nn.init.normal_(module.up.weight, std=0.1)
    return cart


def test_build_training_variants_accepts_multi_token_targets():
    runtime = _make_runtime()
    variants = _build_training_variants(runtime, [("a b", "cd")])

    assert len(variants) == 1
    variant = variants[0]
    assert variant.single_token is False
    assert variant.target_ids.tolist() == [2, 3]
    assert len(variant.prompt_variants) == 6
    assert all(ids.shape[0] == 1 for ids in variant.prompt_variants)


def test_sequence_example_aligns_labels_and_ignores_prompt_positions():
    p_ids = torch.tensor([[1, 2, 3]])
    target_ids = torch.tensor([4, 5])

    ids, labels = _sequence_example(p_ids, target_ids)

    assert ids.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [-100, -100, 4, 5]
    assert labels.shape == ids.shape[1:]


def test_sequence_example_single_token_matches_legacy_last_position():
    p_ids = torch.tensor([[1, 2, 3]])
    ids, labels = _sequence_example(p_ids, torch.tensor([4]))

    assert ids.tolist() == [[1, 2, 3]]
    assert labels.tolist() == [-100, -100, 4]


def test_train_mask_restricts_delta_to_selected_positions():
    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)
    runtime.train_module_id = cart.module_id
    ids = torch.tensor([[1, 2, 3]])

    runtime.mode = "off"
    off = runtime.model(input_ids=ids).logits.detach()
    runtime.mode = "train"
    runtime._train_token_mask = torch.tensor([[[0.0], [1.0], [0.0]]])
    try:
        on = runtime.model(input_ids=ids).logits.detach()
    finally:
        runtime._train_token_mask = None

    assert torch.allclose(off[0, 0], on[0, 0])
    assert not torch.allclose(off[0, 1], on[0, 1])
    assert torch.allclose(off[0, 2], on[0, 2])


def test_train_cartridge_multi_token_updates_up_and_registers_keys():
    runtime = _make_runtime()
    dataset = [("a b", "cd"), ("b a", "de")]
    cart = train_cartridge(runtime, "org.test.multi", dataset, rank=2, steps=2, lr=1e-2, verbose=False)

    assert runtime.mode == "off"
    assert runtime.train_module_id is None
    assert runtime._train_token_mask is None
    assert 0 in cart.keys
    assert any(m.up.weight.grad is not None for m in cart.slot_mlps.values())


def test_adapt_cartridge_multi_token_freezes_down_and_keys():
    runtime = _make_runtime()
    cart = _make_cartridge()
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, cart.k_bus), dim=-1)
    down0 = {k: m.down.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    up0 = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    keys0 = cart.keys[0].clone()

    adapt_cartridge(runtime, cart, [("a b", "cd"), ("b a", "de")], steps=3, lr=1e-2, verbose=False)

    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0)

def test_sequence_loss_matches_legacy_single_token_last_position():
    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)
    runtime.train_module_id = cart.module_id
    runtime.mode = "train"
    ids = torch.tensor([[1, 2, 3]])
    labels = torch.tensor([-100, -100, 4])

    runtime._train_token_mask = (labels != -100).view(1, -1, 1)
    try:
        logits = runtime.model(input_ids=ids).logits
    finally:
        runtime._train_token_mask = None
    expected = torch.nn.functional.cross_entropy(logits[:, -1, :], torch.tensor([4]))

    actual = _sequence_loss(runtime, ids, labels)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_generate_ids_greedy_length_and_determinism():
    runtime = _make_runtime()
    runtime.mode = "off"
    a = runtime.generate_ids("a b", max_new_tokens=3)
    b = runtime.generate_ids("a b", max_new_tokens=3)
    assert len(a) == 3 and a == b


def test_forced_sticky_routing_applies_delta_only_from_force_position():
    runtime = _make_runtime()
    cart = _make_cartridge()
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, cart.k_bus), dim=-1)
    runtime.mount(cart)
    ids = torch.tensor([[1, 2, 3, 4]])

    runtime.mode = "off"
    off = runtime.model(input_ids=ids).logits.detach()
    runtime.mode = "eval"
    runtime.sim_threshold = 2.0
    runtime._forced_modules = {cart.module_id}
    runtime._force_from_pos = 2
    try:
        on = runtime.model(input_ids=ids).logits.detach()
    finally:
        runtime._forced_modules, runtime._force_from_pos = set(), None

    assert torch.allclose(off[0, 0], on[0, 0])
    assert torch.allclose(off[0, 1], on[0, 1])
    assert not torch.allclose(off[0, 2], on[0, 2])
    assert not torch.allclose(off[0, 3], on[0, 3])


def test_sequence_loss_gradients_match_legacy_single_token_path():
    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)
    runtime.train_module_id = cart.module_id
    runtime.mode = "train"
    ids = torch.tensor([[1, 2, 3]])
    labels = torch.tensor([-100, -100, 4])
    params = list(cart.slot_mlps.parameters())

    for p in params:
        p.grad = None
    loss_new = _sequence_loss(runtime, ids, labels)
    loss_new.backward()
    grads_new = [p.grad.detach().clone() for p in params]

    for p in params:
        p.grad = None
    runtime._train_token_mask = None
    logits = runtime.model(input_ids=ids).logits[:, -1, :]
    loss_old = torch.nn.functional.cross_entropy(logits, torch.tensor([4]))
    loss_old.backward()
    grads_old = [p.grad.detach().clone() for p in params]

    assert torch.allclose(loss_new, loss_old, atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads_new, grads_old))


def test_cluster_key_bank_returns_requested_unit_prototypes():
    keys = torch.nn.functional.normalize(torch.randn(24, 8), dim=-1)
    protos = cluster_key_bank(keys, 5, iters=10)

    assert protos.shape == (5, 8)
    assert torch.allclose(protos.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_register_cartridge_keys_accepts_paraphrases_and_prototypes():
    runtime = _make_runtime()
    cart = _make_cartridge()
    register_cartridge_keys(
        runtime, cart, prompts=["a b", "b a"], prefixes=[""], n_prototypes=1
    )

    assert cart.keys[0].shape == (1, cart.k_bus)
    assert cart.manifest["n_keys"] == 1
    assert cart.manifest["key_prototypes"] == 1
    assert cart.manifest["n_key_prompts"] == 2


def test_train_cartridge_registers_paraphrase_prototypes():
    runtime = _make_runtime()
    cart = train_cartridge(
        runtime,
        "org.test.multi",
        [("a b", "cd")],
        rank=2,
        steps=1,
        lr=1e-2,
        key_prompts=["a b", "b a"],
        key_prototypes=1,
        verbose=False,
    )

    assert cart.manifest["n_key_prompts"] == 2
    assert cart.manifest["key_prototypes"] == 1
    assert cart.keys[0].shape == (1, cart.k_bus)


def test_mount_loads_per_cartridge_threshold_from_manifest():
    runtime = _make_runtime()
    cart = _make_cartridge()
    cart.manifest["sim_threshold"] = 0.55
    runtime.mount(cart)
    assert runtime.sim_thresholds[cart.module_id] == 0.55


def test_collect_prompt_teacher_completions_returns_strings_and_restores_mode():
    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)

    completions = collect_prompt_teacher_completions(runtime, ["a b", "c d"], max_new_tokens=2)

    assert len(completions) == 2
    assert all(isinstance(c, str) and c for c in completions)
    assert runtime.mode == "off"
    assert runtime.train_module_id is None


def test_adapt_cartridge_prompt_only_accepts_string_targets_and_freezes_keys_down():
    runtime = _make_runtime()
    cart = _make_cartridge()
    down0 = {k: m.down.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    up0 = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, cart.k_bus), dim=-1)
    keys0 = cart.keys[0].clone()

    adapt_cartridge_prompt_only(
        runtime, cart, ["a b", "c d"], ["cd", "de"], steps=3, lr=1e-2, verbose=False,
    )

    assert runtime.mode == "off"
    assert runtime.train_module_id is None
    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0)


def test_adapt_cartridge_prompt_only_legacy_int_targets_still_train():
    runtime = _make_runtime()
    cart = _make_cartridge()
    up0 = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}

    adapt_cartridge_prompt_only(
        runtime, cart, ["a b", "c d"], [2, 3], steps=2, lr=1e-2, verbose=False,
    )

    assert any(not torch.equal(m.up.weight, up0[k]) for k, m in cart.slot_mlps.items())


def test_prompt_only_bypasses_shared_vocab_requirement():
    from onb.cli import _data_free_requires_shared_vocab

    assert _data_free_requires_shared_vocab(
        anchor_only=False, unembed_align=False, prompt_only=True
    ) is False
    assert _data_free_requires_shared_vocab(
        anchor_only=True, unembed_align=False, prompt_only=False
    ) is True
    assert _data_free_requires_shared_vocab(
        anchor_only=False, unembed_align=True, prompt_only=False
    ) is True


def test_adapt_parser_exposes_max_new_tokens_default():
    from onb.cli import build_parser

    args = build_parser().parse_args([
        "adapt", "--cartridge", "c.nmod", "--host", "profiles/qwen05b",
        "--prompt-only", "--teacher-host", "profiles/qwen05b", "--prompts-file", "p.txt",
    ])
    assert args.max_new_tokens == 1


class _PadCharTokenizer:
    """Char tokenizer that supports batching/padding, for exercising generate_ids_batch."""

    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcdefg ")}
        self.pad_token = 0
        self.eos_token = 0
        self.padding_side = "right"

    def __call__(self, text, return_tensors="pt", padding=False):
        if isinstance(text, str):
            text = [text]
        seqs = [[self.stoi.get(c, 0) for c in t] or [0] for t in text]
        if not padding:
            return SimpleNamespace(input_ids=torch.tensor(seqs, dtype=torch.long))
        maxlen = max(len(s) for s in seqs)
        ids, mask = [], []
        for s in seqs:
            padn = maxlen - len(s)
            if self.padding_side == "left":
                ids.append([self.pad_token] * padn + s)
                mask.append([0] * padn + [1] * len(s))
            else:
                ids.append(s + [self.pad_token] * padn)
                mask.append([1] * len(s) + [0] * padn)
        return SimpleNamespace(
            input_ids=torch.tensor(ids, dtype=torch.long),
            attention_mask=torch.tensor(mask, dtype=torch.long),
        )

    def encode(self, text, add_special_tokens=False):
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        inv = {i: c for c, i in self.stoi.items()}
        return "".join(inv.get(int(i), "?") for i in ids)


def test_collect_prompt_teacher_completions_preserves_leading_space():
    runtime = _make_runtime()
    runtime.mount(_make_cartridge())

    class _LeadSpaceTok:
        def decode(self, ids, skip_special_tokens=True):
            return " x"

    runtime.tokenizer = _LeadSpaceTok()
    runtime.generate_ids = lambda prompt, max_new_tokens=1, entropy_thresh=None: [0]

    completions = collect_prompt_teacher_completions(runtime, ["a"], max_new_tokens=1)

    assert completions == [" x"]


def test_generate_ids_batch_matches_single_for_equal_length_prompts():
    runtime = _make_runtime()
    runtime.tokenizer = _PadCharTokenizer()
    runtime.mode = "off"
    prompts = ["ab", "ba", "cd"]

    batched = runtime.generate_ids_batch(prompts, max_new_tokens=3)
    singles = [runtime.generate_ids(p, max_new_tokens=3) for p in prompts]

    assert batched == singles
    assert all(len(seq) == 3 for seq in batched)


def test_generate_ids_batch_falls_back_without_cache_support():
    runtime = _make_runtime()
    runtime.mode = "off"

    out = runtime.generate_ids_batch(["a b"], max_new_tokens=3, use_cache=True)

    assert len(out) == 1 and len(out[0]) == 3
    assert runtime.last_generate_cached is False


def test_forced_batch_masks_rows_per_sample():
    runtime = _make_runtime()
    cart = _make_cartridge()
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, cart.k_bus), dim=-1)
    runtime.mount(cart)
    runtime.sim_threshold = 2.0
    ids = torch.tensor([[1, 2, 3], [2, 3, 4]])

    runtime.mode = "off"
    off = runtime.model(input_ids=ids).logits.detach()
    runtime.mode = "eval"
    runtime._forced_batch = {cart.module_id: torch.tensor([True, False])}
    runtime._batch_force_from_pos = 1
    try:
        on = runtime.model(input_ids=ids).logits.detach()
    finally:
        runtime._forced_batch, runtime._batch_force_from_pos = None, None

    assert torch.allclose(off[0, 0], on[0, 0])
    assert not torch.allclose(off[0, 1], on[0, 1])
    assert not torch.allclose(off[0, 2], on[0, 2])
    assert torch.allclose(off[1], on[1])


def test_train_cartridge_canonical_codes_single_token():
    from onb.readout import make_codebook

    runtime = _make_runtime()
    codebook = make_codebook(2, runtime.profile.k_bus, seed=0)
    codes = {"a": codebook[0], "b": codebook[1]}
    cart = train_cartridge(
        runtime,
        "org.test.canonical",
        [("ab", "a"), ("ac", "b")],
        rank=2,
        steps=2,
        lr=1e-2,
        canonical_codes=codes,
        host_ce_weight=0.0,
        verbose=False,
    )
    assert cart.manifest["canonical_readout"] is True
    assert cart.manifest["host_ce_weight"] == 0.0
    assert any(module.up.weight.abs().sum() > 0 for module in cart.slot_mlps.values())


def test_train_cartridge_canonical_codes_rejects_multi_token_target():
    from onb.readout import make_codebook

    runtime = _make_runtime()
    codebook = make_codebook(1, runtime.profile.k_bus, seed=0)
    try:
        train_cartridge(
            runtime,
            "org.test.canonical.bad",
            [("ab", "ab")],
            rank=2,
            steps=1,
            lr=1e-2,
            canonical_codes={"ab": codebook[0]},
            host_ce_weight=0.0,
            verbose=False,
        )
    except ValueError as exc:
        assert "single-token" in str(exc)
    else:
        raise AssertionError("expected canonical_codes to reject multi-token targets")
