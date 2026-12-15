from types import SimpleNamespace

import torch

from onb.symbols import read_symbol_logits


class FakeTok:
    def __init__(self, n):
        self.vocab = [f"t{i}" for i in range(n)]

    def __call__(self, prompt, return_tensors="pt"):
        return {"input_ids": torch.zeros((1, 3), dtype=torch.long)}

    def decode(self, ids):
        return self.vocab[int(ids[0])]


class FakeModel(torch.nn.Module):
    def __init__(self, d=4, v=6):
        super().__init__()
        self.head = torch.nn.Linear(d, v, bias=False)
        self.d = d

    def get_output_embeddings(self):
        return self.head

    def forward(self, **kwargs):
        h = torch.zeros(1, 3, self.d)
        h[:, -1, 0] = 1.0
        return SimpleNamespace(hidden_states=[h])


def _rt(gate=1.0):
    model = FakeModel()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.weight[2, 0] = 3.0
        model.head.weight[5, 0] = 1.0
    return SimpleNamespace(
        tokenizer=FakeTok(6), model=model, device="cpu",
        cartridges={"h1": object()}, last_gates={"h1": gate}, mode="eval",
    )


def test_reads_top_atom_and_margin():
    r = read_symbol_logits(_rt(), [2, 5, 4], "p", module_id="h1", use_final_norm=False)
    assert r.token_id == 2 and r.token == "t2"
    assert abs(r.margin - 2.0) < 1e-6 and r.fired


def test_gate_and_margin_guards():
    assert not read_symbol_logits(_rt(gate=0.0), [2, 5], "p", module_id="h1",
                                  use_final_norm=False).fired
    assert not read_symbol_logits(_rt(), [2, 5], "p", module_id="h1",
                                  margin_threshold=5.0, use_final_norm=False).fired
