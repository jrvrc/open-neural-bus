import torch

from onb.trainer import _build_training_variants


class _Tok:
    def __call__(self, text, return_tensors=None):
        class _Out:
            input_ids = torch.tensor([[1, 2, 3]])

        return _Out()

    def encode(self, text, add_special_tokens=False):
        return {" France": [101], "France": [102]}[text]


class _RT:
    tokenizer = _Tok()
    device = "cpu"


def test_training_variants_use_verbatim_in_context_target():
    spaced = _build_training_variants(_RT(), [("The homeland of X is", " France")])
    assert spaced[0].target_ids.tolist() == [101]

    unspaced = _build_training_variants(_RT(), [("The homeland of X is", "France")])
    assert unspaced[0].target_ids.tolist() == [102]