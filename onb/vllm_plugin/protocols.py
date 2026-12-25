"""Typed protocol shims for the out-of-tree vLLM V1 plugin (CPU-safe).

``vllm`` is an optional dependency.  The plugin modules import it lazily and
use the small dataclasses/protocols here for local CPU tests and as a stable
surface across vLLM V1 minor releases.  The shapes mirror vLLM's persistent
batch ``BatchUpdate`` interface:

* ``removed`` — batch indices to drop;
* ``added`` — ``(index, SamplingParams, prompt_token_ids, output_token_ids)``;
* ``moved`` — ``(src, dst, UNIDIRECTIONAL|SWAP)``.

Operations are applied in the order ``removed -> added -> moved``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch


class MoveDirectionality(Enum):
    """Directionality of a persistent-batch move (matches vLLM V1)."""

    UNIDIRECTIONAL = auto()
    SWAP = auto()


# vLLM uses plain tuples for batch update entries; these aliases document the
# exact tuple layouts without preventing duck-typed callers.
AddedRequest = Tuple[int, Any, list[int], list[int]]
MovedRequest = Tuple[int, int, Any]
RemovedRequest = int


@dataclass(frozen=True)
class BatchUpdate:
    """Persistent batch state change info (vLLM V1 ``BatchUpdate`` shape)."""

    batch_size: int
    removed: Sequence[RemovedRequest] = field(default_factory=tuple)
    added: Sequence[AddedRequest] = field(default_factory=tuple)
    moved: Sequence[MovedRequest] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": int(self.batch_size),
            "removed": list(self.removed),
            "added": [
                {
                    "index": int(item[0]) if isinstance(item, (tuple, list)) else int(getattr(item, "index")),
                    "params": item[1] if isinstance(item, (tuple, list)) else getattr(item, "params", None),
                }
                for item in self.added
            ],
            "moved": [
                {
                    "src": int(item[0]) if isinstance(item, (tuple, list)) else int(getattr(item, "src")),
                    "dst": int(item[1]) if isinstance(item, (tuple, list)) else int(getattr(item, "dst")),
                    "direction": (
                        getattr(item[2], "name", str(item[2]))
                        if isinstance(item, (tuple, list)) and len(item) > 2
                        else getattr(getattr(item, "direction", None), "name", None)
                    ),
                }
                for item in self.moved
            ],
        }


@dataclass(frozen=True)
class SimulatedAddedRequest:
    """Object-form added request accepted by ``ONBLogitsProcessor`` as well."""

    index: int
    params: Any
    prompt_token_ids: Sequence[int] = ()
    output_token_ids: Sequence[int] = ()


class BatchUpdateBuilder:
    """Small helper to construct realistic vLLM V1 continuous-batch updates."""

    def __init__(self, batch_size: int = 0) -> None:
        self._batch_size = int(batch_size)
        self._removed: list[int] = []
        self._added: list[AddedRequest] = []
        self._moved: list[MovedRequest] = []

    def add(
        self,
        index: int,
        sampling_params: Any,
        prompt_token_ids: Optional[Sequence[int]] = None,
        output_token_ids: Optional[Sequence[int]] = None,
    ) -> "BatchUpdateBuilder":
        self._added.append(
            (
                int(index),
                sampling_params,
                list(prompt_token_ids or ()),
                list(output_token_ids or ()),
            )
        )
        return self

    def remove(self, index: int) -> "BatchUpdateBuilder":
        self._removed.append(int(index))
        return self

    def move(
        self,
        src: int,
        dst: int,
        *,
        swap: bool = False,
        direction: Any = None,
    ) -> "BatchUpdateBuilder":
        dir_value = direction
        if dir_value is None:
            dir_value = MoveDirectionality.SWAP if swap else MoveDirectionality.UNIDIRECTIONAL
        self._moved.append((int(src), int(dst), dir_value))
        return self

    def build(self, batch_size: Optional[int] = None) -> BatchUpdate:
        return BatchUpdate(
            batch_size=self._batch_size if batch_size is None else int(batch_size),
            removed=tuple(self._removed),
            added=tuple(self._added),
            moved=tuple(self._moved),
        )


@runtime_checkable
class SamplingParamsLike(Protocol):
    """Minimum ``SamplingParams`` surface consumed by the plugin."""

    extra_args: Optional[Mapping[str, Any]]


@runtime_checkable
class LogitsContextLike(Protocol):
    """Subset of newer Model Runner V2 ``LogitsContext`` (optional)."""

    expanded_idx_mapping: Any


@runtime_checkable
class VllmConfigLike(Protocol):
    """Loose shape of ``VllmConfig`` used to discover EOS/tokenizer metadata."""

    model_config: Any


@runtime_checkable
class LoRARequestLike(Protocol):
    """Duck-typed vLLM ``LoRARequest`` returned by :class:`ONBLoRAResolver`."""

    lora_name: str
    lora_int_id: int
    lora_path: str
    base_model_name: Optional[str]


# ---------------------------------------------------------------------------
# Small CPU/test shims for constructor helpers
# ---------------------------------------------------------------------------


@dataclass
class FakeSamplingParams:
    """CPU-test stand-in with the same ``extra_args`` surface as vLLM."""

    extra_args: Optional[Mapping[str, Any]] = None
    temperature: float = 0.0
    max_tokens: int = 16


@dataclass
class FakeTokenizer:
    """Minimal tokenizer/vocab shim for xgrammar/builtin CPU tests."""

    vocab: Mapping[str, int]
    eos_token_id: int = 0
    eos_token: str = "<eos>"
    pad_token_id: int = 0
    chat_template: str = ""

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        inv = {int(v): str(k) for k, v in self.vocab.items()}
        return "".join(inv.get(int(i), "") for i in ids)


@dataclass
class FakeModelConfig:
    eos_token_id: Any = 0
    tokenizer: Any = None
    hf_config: Any = None
    dtype: Any = None


@dataclass
class FakeVllmConfig:
    model_config: Any = field(default_factory=FakeModelConfig)


__all__ = [
    "MoveDirectionality",
    "BatchUpdate",
    "AddedRequest",
    "MovedRequest",
    "RemovedRequest",
    "SimulatedAddedRequest",
    "BatchUpdateBuilder",
    "SamplingParamsLike",
    "LogitsContextLike",
    "VllmConfigLike",
    "LoRARequestLike",
    "FakeSamplingParams",
    "FakeTokenizer",
    "FakeModelConfig",
    "FakeVllmConfig",
]
