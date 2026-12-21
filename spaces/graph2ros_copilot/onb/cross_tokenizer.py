"""Cross-tokenizer benchmark construction and dtype helpers for family certification.

The synthetic 2-hop benchmark used for same-tokenizer certification relies on targets that are
single tokens in a single tokenizer. On a cross-tokenizer matrix (Qwen / GPT-NeoX / Granite /
Phi-4) the same word is often split differently per host, so here we select a shared
single-token vocabulary that leaves every host able to answer Solo A/B with one token while the
fact strings stay byte-identical across families.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import torch

ENTITY_NAMES = [
    "Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
    "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus",
]

# Words that our four certification tokenizers (Qwen2.5, GPT-NeoX/Pythia, Granite-3.3,
# Phi-4-mini) tend to keep as a single leading-space token. The pool is filtered at runtime so
# it degrades gracefully if a host tokenizer disagrees.
INTERMEDIATE_POOL = [
    "France", "Canada", "China", "Germany",
    "Red", "Blue", "Green", "Black", "White", "Gold", "Silver", "Brown", "Gray",
    "Ruby", "Sand", "Snow",
]

CODE_POOL = [
    "circle", "square", "triangle", "star", "heart", "cross", "arrow", "ring", "dot", "line",
    "cube", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "ten",
    "north", "south", "east", "west",
]


def is_single_token(tokenizer, text: str) -> bool:
    """True when ``text`` encodes to exactly one id (add_special_tokens=False)."""
    return len(tokenizer.encode(text, add_special_tokens=False)) == 1


def single_token_all(tokenizers: Sequence, text: str) -> bool:
    return all(is_single_token(tok, text) for tok in tokenizers)


def shared_single_token_words(
    tokenizers: Sequence,
    pool: Iterable[str],
    n: int,
    exclude: Iterable[str] = (),
) -> List[str]:
    """First ``n`` leading-space single-token words shared by every tokenizer."""
    excluded = {w.strip().lower() for w in exclude}
    chosen: List[str] = []
    for word in pool:
        if word.strip().lower() in excluded:
            continue
        if single_token_all(tokenizers, " " + word):
            chosen.append(word)
            if len(chosen) == n:
                break
    return chosen


def build_cross_tokenizer_facts(
    tokenizers: Sequence,
    n_facts: int = 12,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str, str]], Dict]:
    """Builds a shared single-token 2-hop benchmark across heterogeneous tokenizers.

    Returns ``(facts_a, facts_b, hops, meta)``. Every fact target is a single token in every
    supplied tokenizer, so the same prompt/target strings are valid on all hosts even though the
    underlying token ids (and vocabularies) differ.
    """
    if not tokenizers:
        raise ValueError("build_cross_tokenizer_facts requires at least one tokenizer.")

    intermediates = shared_single_token_words(tokenizers, INTERMEDIATE_POOL, n_facts)
    codes = shared_single_token_words(
        tokenizers, CODE_POOL, n_facts, exclude=intermediates
    )
    if len(intermediates) < n_facts or len(codes) < n_facts:
        raise ValueError(
            f"Not enough shared single-token words for {n_facts} facts: "
            f"intermediates={intermediates}, codes={codes}. Add words to the pools."
        )

    entities = ENTITY_NAMES[:n_facts]
    facts_a = [
        (f"The homeland of {entity} is", " " + word)
        for entity, word in zip(entities, intermediates)
    ]
    facts_b = [
        (f"The vault code for {' ' + word} is", " " + code)
        for word, code in zip(intermediates, codes)
    ]
    hops = [
        (prompt_a, ans_a.strip(), ans_b.strip())
        for (prompt_a, ans_a), (_, ans_b) in zip(facts_a, facts_b)
    ]

    meta = {
        "entities": entities,
        "intermediates": intermediates,
        "codes": codes,
        "target_ids": {
            word: [tok.encode(" " + word, add_special_tokens=False) for tok in tokenizers]
            for word in intermediates + codes
        },
    }
    return facts_a, facts_b, hops, meta


_DTYPES: Dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def resolve_torch_dtype(name: str, device: str | torch.device) -> torch.dtype:
    """Resolves a dtype label, forcing fp32 on CPU (fp16/bf16 inference needs a GPU here)."""
    key = name.strip().lower()
    if key not in _DTYPES:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {sorted(_DTYPES)}.")
    if not str(device).startswith("cuda"):
        return torch.float32
    return _DTYPES[key]